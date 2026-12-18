"""Data loading, input validation, outlier detection, feature engineering, and EDA utilities."""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from utils.config import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    DATASET_PATH,
    DEFAULT_DATASET_URL,
    FURNISHING_OPTIONS,
    NUMERIC_BASE_FEATURES,
    RAW_FEATURES,
    TARGET_COL,
    YES_NO_OPTIONS,
    get_logger,
)

logger = get_logger(__name__)

ENGINEERED_FEATURES: list[str] = [
    "log_area",
    "total_rooms",
    "bath_per_bed",
    "area_per_room",
    "area_per_story",
    "amenity_score",
    "parking_per_bedroom",
]
ALL_NUMERIC_FEATURES: list[str] = NUMERIC_BASE_FEATURES + ENGINEERED_FEATURES


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Create leakage-free domain real estate features from raw property attributes."""

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "FeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        for col in NUMERIC_BASE_FEATURES:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        for col in BINARY_FEATURES:
            df[col] = (
                df[col]
                .astype("string")
                .str.strip()
                .str.lower()
                .where(lambda s: s.isin(YES_NO_OPTIONS), other=pd.NA)
            )

        for col in CATEGORICAL_FEATURES:
            df[col] = (
                df[col]
                .astype("string")
                .str.strip()
                .str.lower()
                .where(lambda s: s.isin(FURNISHING_OPTIONS), other=pd.NA)
            )

        area = df["area"].fillna(0).clip(lower=0)
        bedrooms = df["bedrooms"].fillna(1).clip(lower=1)
        bathrooms = df["bathrooms"].fillna(1).clip(lower=1)
        stories = df["stories"].fillna(1).clip(lower=1)
        parking = df["parking"].fillna(0).clip(lower=0)

        total_rooms = bedrooms + bathrooms
        amenity_score = sum(
            (df[col] == "yes").fillna(False).astype(int) for col in BINARY_FEATURES
        )

        df["log_area"] = np.log1p(area)
        df["total_rooms"] = total_rooms
        df["bath_per_bed"] = bathrooms / bedrooms
        df["area_per_room"] = area / np.maximum(total_rooms, 1)
        df["area_per_story"] = area / stories
        df["amenity_score"] = amenity_score
        df["parking_per_bedroom"] = parking / bedrooms
        return df


def build_preprocessor(scale_numeric: bool = True) -> Pipeline:
    """Build a leakage-free preprocessing pipeline with optional scaling for linear models."""
    numeric_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median"))
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    binary_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(
                    categories=[["no", "yes"]] * len(BINARY_FEATURES),
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    categories=[FURNISHING_OPTIONS],
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=numeric_steps), ALL_NUMERIC_FEATURES),
            ("bin", binary_pipeline, BINARY_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            ("feature_engineer", FeatureEngineer()),
            ("column_transformer", column_transformer),
        ]
    )


def ensure_dataset(
    dataset_path: Path = DATASET_PATH,
    download_url: str = DEFAULT_DATASET_URL,
) -> Path:
    """Ensure the housing CSV dataset exists locally, downloading it if missing."""
    if dataset_path.exists() and dataset_path.stat().st_size > 0:
        return dataset_path

    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading housing dataset from %s to %s", download_url, dataset_path)
    try:
        urllib.request.urlretrieve(download_url, dataset_path)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to download dataset from {download_url}. "
            f"Download Housing.csv manually and place it at {dataset_path}."
        ) from exc
    return dataset_path


def clean_raw_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names, string formatting, numeric types, and exact duplicates."""
    cleaned = df.copy()
    cleaned.columns = [str(col).strip().lower() for col in cleaned.columns]

    expected_cols = set(
        RAW_FEATURES + ([TARGET_COL] if TARGET_COL in cleaned.columns else [])
    )
    missing_cols = sorted(expected_cols - set(cleaned.columns))
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    for col in NUMERIC_BASE_FEATURES + (
        [TARGET_COL] if TARGET_COL in cleaned.columns else []
    ):
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    for col in BINARY_FEATURES + CATEGORICAL_FEATURES:
        cleaned[col] = cleaned[col].astype("string").str.strip().str.lower()

    if TARGET_COL in cleaned.columns:
        cleaned = cleaned.dropna(subset=[TARGET_COL])

    before_rows = len(cleaned)
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    dropped = before_rows - len(cleaned)
    if dropped > 0:
        logger.info("Removed %d exact duplicate row(s)", dropped)
    return cleaned


def load_housing_data(dataset_path: Path = DATASET_PATH) -> pd.DataFrame:
    """Load and clean the real housing dataset."""
    resolved_path = ensure_dataset(dataset_path=dataset_path)
    df = pd.read_csv(resolved_path)
    cleaned = clean_raw_dataframe(df)
    logger.info(
        "Loaded housing dataset: %d rows, %d columns", len(cleaned), cleaned.shape[1]
    )
    return cleaned


def validate_property_input(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize a single property's feature dictionary for inference."""
    if not isinstance(payload, dict):
        raise ValueError("Property input must be a dictionary.")

    area = float(payload.get("area", 0))
    bedrooms = int(payload.get("bedrooms", 0))
    bathrooms = int(payload.get("bathrooms", 0))
    stories = int(payload.get("stories", 0))
    parking = int(payload.get("parking", -1))

    if not (300 <= area <= 50000):
        raise ValueError("Property 'area' must be between 300 and 50,000 sq ft.")
    if not (1 <= bedrooms <= 15):
        raise ValueError("'bedrooms' must be between 1 and 15.")
    if not (1 <= bathrooms <= 15):
        raise ValueError("'bathrooms' must be between 1 and 15.")
    if not (1 <= stories <= 10):
        raise ValueError("'stories' must be between 1 and 10.")
    if not (0 <= parking <= 10):
        raise ValueError("'parking' must be between 0 and 10.")

    validated: dict[str, Any] = {
        "area": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "stories": stories,
        "parking": parking,
    }

    for col in BINARY_FEATURES:
        raw_val = payload.get(col, "no")
        if isinstance(raw_val, bool):
            norm_val = "yes" if raw_val else "no"
        else:
            norm_val = str(raw_val).strip().lower()
            if norm_val in {"1", "true", "y"}:
                norm_val = "yes"
            elif norm_val in {"0", "false", "n"}:
                norm_val = "no"
        if norm_val not in YES_NO_OPTIONS:
            raise ValueError(f"'{col}' must be 'yes' or 'no', got '{raw_val}'.")
        validated[col] = norm_val

    furnishing = str(payload.get("furnishingstatus", "semi-furnished")).strip().lower()
    if furnishing not in FURNISHING_OPTIONS:
        raise ValueError(
            f"'furnishingstatus' must be one of {FURNISHING_OPTIONS}, got '{furnishing}'."
        )
    validated["furnishingstatus"] = furnishing
    return validated


def detect_outliers_iqr(
    df: pd.DataFrame,
    columns: Optional[list[str]] = None,
    factor: float = 1.5,
) -> pd.DataFrame:
    """Detect outliers per numeric column using the interquartile range (IQR) rule."""
    target_cols = columns or (
        [TARGET_COL] + NUMERIC_BASE_FEATURES
        if TARGET_COL in df.columns
        else NUMERIC_BASE_FEATURES
    )
    rows = []
    for col in target_cols:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - factor * iqr
        upper = q3 + factor * iqr
        mask = (series < lower) | (series > upper)
        outlier_count = int(mask.sum())
        rows.append(
            {
                "feature": col,
                "q1": round(q1, 2),
                "q3": round(q3, 2),
                "iqr": round(iqr, 2),
                "lower_bound": round(lower, 2),
                "upper_bound": round(upper, 2),
                "outlier_count": outlier_count,
                "outlier_pct": round((outlier_count / max(len(series), 1)) * 100, 2),
            }
        )
    return pd.DataFrame(rows)


def compute_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Pearson correlation matrix across numeric and binary-encoded features."""
    corr_df = df.copy()
    for col in BINARY_FEATURES:
        if col in corr_df.columns:
            corr_df[col] = (corr_df[col].astype("string").str.lower() == "yes").astype(
                int
            )
    if "furnishingstatus" in corr_df.columns:
        furnish_map = {"unfurnished": 0, "semi-furnished": 1, "furnished": 2}
        corr_df["furnishing_ordinal"] = (
            corr_df["furnishingstatus"]
            .astype("string")
            .str.lower()
            .map(furnish_map)
            .fillna(1)
        )
    numeric_cols = [
        c for c in corr_df.columns if pd.api.types.is_numeric_dtype(corr_df[c])
    ]
    return corr_df[numeric_cols].corr().round(3)


def compute_eda_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute structured EDA statistics from the housing dataset."""
    numeric_cols = [c for c in [TARGET_COL] + NUMERIC_BASE_FEATURES if c in df.columns]
    desc = df[numeric_cols].describe().T
    desc["skewness"] = df[numeric_cols].skew().round(3)

    category_stats: dict[str, list[dict[str, Any]]] = {}
    for col in CATEGORICAL_FEATURES + BINARY_FEATURES:
        if col in df.columns and TARGET_COL in df.columns:
            grouped = (
                df.groupby(col, dropna=False)[TARGET_COL]
                .agg(["count", "mean", "median", "min", "max"])
                .reset_index()
            )
            category_stats[col] = grouped.round(2).to_dict(orient="records")

    return {
        "row_count": int(len(df)),
        "column_count": int(df.shape[1]),
        "missing_values": {k: int(v) for k, v in df.isnull().sum().to_dict().items()},
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_summary": desc.round(2).to_dict(orient="index"),
        "outliers_iqr": detect_outliers_iqr(df).to_dict(orient="records"),
        "category_price_breakdown": category_stats,
    }
