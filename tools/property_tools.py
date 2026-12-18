"""Autonomous AI agent tools and Groq tool-calling schemas backed by real ML models and data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Optional

import pandas as pd

from models.train import explain_prediction_shap, load_artifacts, predict_property_price
from utils.config import (
    ARTIFACTS_DIR,
    BINARY_FEATURES,
    DATASET_PATH,
    FURNISHING_OPTIONS,
    TARGET_COL,
    get_logger,
)
from utils.preprocessing import (
    compute_correlation_matrix,
    detect_outliers_iqr,
    load_housing_data,
)

logger = get_logger(__name__)


def _clean_property_dict(raw: dict[str, Any]) -> dict[str, Any]:
    """Fill sensible defaults for omitted optional amenities before strict validation."""
    defaults: dict[str, Any] = {
        "mainroad": "yes",
        "guestroom": "no",
        "basement": "no",
        "hotwaterheating": "no",
        "airconditioning": "no",
        "prefarea": "no",
        "furnishingstatus": "semi-furnished",
    }
    merged = {**defaults, **{k: v for k, v in raw.items() if v is not None}}
    return merged


def predict_property_price_tool(
    area: float,
    bedrooms: int,
    bathrooms: int,
    stories: int,
    parking: int,
    mainroad: Optional[str] = "yes",
    guestroom: Optional[str] = "no",
    basement: Optional[str] = "no",
    hotwaterheating: Optional[str] = "no",
    airconditioning: Optional[str] = "no",
    prefarea: Optional[str] = "no",
    furnishingstatus: Optional[str] = "semi-furnished",
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> dict[str, Any]:
    """Predict property price with calibrated 80% empirical interval and limitations."""
    payload = _clean_property_dict(
        {
            "area": area,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "stories": stories,
            "parking": parking,
            "mainroad": mainroad,
            "guestroom": guestroom,
            "basement": basement,
            "hotwaterheating": hotwaterheating,
            "airconditioning": airconditioning,
            "prefarea": prefarea,
            "furnishingstatus": furnishingstatus,
        }
    )
    return predict_property_price(payload, artifacts_dir=artifacts_dir)


def get_market_statistics_tool(
    bedrooms: Optional[int] = None,
    furnishingstatus: Optional[str] = None,
    airconditioning: Optional[str] = None,
    prefarea: Optional[str] = None,
    mainroad: Optional[str] = None,
    min_area: Optional[float] = None,
    max_area: Optional[float] = None,
    dataset_path: Path = DATASET_PATH,
) -> dict[str, Any]:
    """Return real summary statistics from the housing dataset with optional segment filters."""
    df = load_housing_data(dataset_path=dataset_path)
    filtered = df.copy()
    applied_filters: dict[str, Any] = {}

    if bedrooms is not None:
        filtered = filtered[filtered["bedrooms"] == int(bedrooms)]
        applied_filters["bedrooms"] = int(bedrooms)
    if furnishingstatus:
        norm = furnishingstatus.strip().lower()
        if norm not in FURNISHING_OPTIONS:
            raise ValueError(f"furnishingstatus must be one of {FURNISHING_OPTIONS}")
        filtered = filtered[filtered["furnishingstatus"] == norm]
        applied_filters["furnishingstatus"] = norm
    for col, val in [
        ("airconditioning", airconditioning),
        ("prefarea", prefarea),
        ("mainroad", mainroad),
    ]:
        if val:
            norm = val.strip().lower()
            if norm not in {"yes", "no"}:
                raise ValueError(f"{col} filter must be 'yes' or 'no'")
            filtered = filtered[filtered[col] == norm]
            applied_filters[col] = norm
    if min_area is not None:
        filtered = filtered[filtered["area"] >= float(min_area)]
        applied_filters["min_area"] = float(min_area)
    if max_area is not None:
        filtered = filtered[filtered["area"] <= float(max_area)]
        applied_filters["max_area"] = float(max_area)

    if filtered.empty:
        return {
            "matching_properties": 0,
            "total_dataset_properties": int(len(df)),
            "applied_filters": applied_filters,
            "message": "No properties in the dataset match all specified filters.",
        }

    price_per_sqft = filtered[TARGET_COL] / filtered["area"].clip(lower=1)
    return {
        "matching_properties": int(len(filtered)),
        "total_dataset_properties": int(len(df)),
        "applied_filters": applied_filters,
        "price_stats": {
            "mean": round(float(filtered[TARGET_COL].mean()), 2),
            "median": round(float(filtered[TARGET_COL].median()), 2),
            "min": round(float(filtered[TARGET_COL].min()), 2),
            "max": round(float(filtered[TARGET_COL].max()), 2),
            "std": round(
                float(filtered[TARGET_COL].std(ddof=1)) if len(filtered) > 1 else 0.0, 2
            ),
        },
        "area_stats": {
            "mean_sqft": round(float(filtered["area"].mean()), 2),
            "median_sqft": round(float(filtered["area"].median()), 2),
            "min_sqft": round(float(filtered["area"].min()), 2),
            "max_sqft": round(float(filtered["area"].max()), 2),
        },
        "price_per_sqft": {
            "mean": round(float(price_per_sqft.mean()), 2),
            "median": round(float(price_per_sqft.median()), 2),
        },
        "amenity_shares_pct": {
            col: round(float((filtered[col] == "yes").mean() * 100), 1)
            for col in BINARY_FEATURES
        },
    }


def compare_properties_tool(
    properties: list[dict[str, Any]],
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> dict[str, Any]:
    """Compare 2 to 5 properties side-by-side with predicted prices and top SHAP drivers."""
    if not isinstance(properties, list) or not (2 <= len(properties) <= 5):
        raise ValueError("Provide between 2 and 5 properties to compare.")

    compared = []
    for idx, raw_prop in enumerate(properties, start=1):
        label = str(raw_prop.get("label") or f"Property {idx}")
        clean_input = _clean_property_dict(
            {k: v for k, v in raw_prop.items() if k != "label"}
        )
        pred = predict_property_price(clean_input, artifacts_dir=artifacts_dir)
        shap_exp = explain_prediction_shap(
            clean_input, top_n=4, artifacts_dir=artifacts_dir
        )
        area = pred["validated_input"]["area"]
        compared.append(
            {
                "label": label,
                "inputs": pred["validated_input"],
                "predicted_price": pred["predicted_price"],
                "interval_80_low": pred["interval_80_low"],
                "interval_80_high": pred["interval_80_high"],
                "predicted_price_per_sqft": round(
                    pred["predicted_price"] / max(area, 1.0), 2
                ),
                "top_shap_drivers": shap_exp["top_contributions"],
            }
        )

    sorted_by_price = sorted(compared, key=lambda x: x["predicted_price"])
    lowest = sorted_by_price[0]
    highest = sorted_by_price[-1]
    return {
        "model_used": compared[0]["inputs"]
        and load_artifacts(artifacts_dir)["metrics"]["best_model_name"],
        "comparison": compared,
        "summary": {
            "highest_predicted": {
                "label": highest["label"],
                "price": highest["predicted_price"],
            },
            "lowest_predicted": {
                "label": lowest["label"],
                "price": lowest["predicted_price"],
            },
            "price_spread": round(
                highest["predicted_price"] - lowest["predicted_price"], 2
            ),
            "disclaimer": "Comparisons use statistical ML estimates, not guaranteed market prices.",
        },
    }


def explain_property_shap_tool(
    area: Optional[float] = None,
    bedrooms: Optional[int] = None,
    bathrooms: Optional[int] = None,
    stories: Optional[int] = None,
    parking: Optional[int] = None,
    mainroad: Optional[str] = "yes",
    guestroom: Optional[str] = "no",
    basement: Optional[str] = "no",
    hotwaterheating: Optional[str] = "no",
    airconditioning: Optional[str] = "no",
    prefarea: Optional[str] = "no",
    furnishingstatus: Optional[str] = "semi-furnished",
    top_n: Optional[int] = 8,
    include_global: Optional[bool] = True,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> dict[str, Any]:
    """Explain a property prediction using local SHAP values and/or return global SHAP rankings."""
    resolved_top_n = max(1, int(top_n if top_n is not None else 8))
    resolved_global = True if include_global is None else bool(include_global)
    artifacts = load_artifacts(artifacts_dir=artifacts_dir)
    result: dict[str, Any] = {"model_used": artifacts["metrics"]["best_model_name"]}

    if all(v is not None for v in (area, bedrooms, bathrooms, stories, parking)):
        payload = _clean_property_dict(
            {
                "area": area,
                "bedrooms": bedrooms,
                "bathrooms": bathrooms,
                "stories": stories,
                "parking": parking,
                "mainroad": mainroad,
                "guestroom": guestroom,
                "basement": basement,
                "hotwaterheating": hotwaterheating,
                "airconditioning": airconditioning,
                "prefarea": prefarea,
                "furnishingstatus": furnishingstatus,
            }
        )
        result["local_explanation"] = explain_prediction_shap(
            payload, top_n=resolved_top_n, artifacts_dir=artifacts_dir
        )

    if resolved_global or "local_explanation" not in result:
        result["global_shap_importance"] = artifacts["shap_summary"][
            "global_importance"
        ][:resolved_top_n]
        result["global_base_value"] = artifacts["shap_summary"]["base_value"]
    return result


def analyze_market_data_tool(
    analysis_type: str,
    group_by: Optional[str] = None,
    dataset_path: Path = DATASET_PATH,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> dict[str, Any]:
    """Run grounded data analytics on the housing dataset or trained model metrics."""
    kind = analysis_type.strip().lower()
    df = load_housing_data(dataset_path=dataset_path)

    if kind == "correlation":
        corr = compute_correlation_matrix(df)
        target_corr = (
            corr[TARGET_COL].drop(labels=[TARGET_COL]).sort_values(ascending=False)
        )
        return {
            "analysis_type": "correlation",
            "correlations_with_price": {k: float(v) for k, v in target_corr.items()},
        }

    if kind == "group_by":
        allowed_groups = [
            "bedrooms",
            "bathrooms",
            "stories",
            "parking",
            "furnishingstatus",
            "airconditioning",
            "prefarea",
            "mainroad",
            "guestroom",
            "basement",
            "hotwaterheating",
        ]
        col = (group_by or "furnishingstatus").strip().lower()
        if col not in allowed_groups:
            raise ValueError(f"group_by must be one of {allowed_groups}")
        grouped = (
            df.groupby(col)[TARGET_COL]
            .agg(["count", "mean", "median", "min", "max"])
            .reset_index()
            .sort_values("mean", ascending=False)
        )
        return {
            "analysis_type": "group_by",
            "group_by": col,
            "breakdown": grouped.round(2).to_dict(orient="records"),
        }

    if kind == "outliers":
        return {
            "analysis_type": "outliers",
            "iqr_outliers": detect_outliers_iqr(df).to_dict(orient="records"),
        }

    if kind == "price_segments":
        tiers = pd.qcut(
            df[TARGET_COL],
            q=4,
            labels=["Budget (Q1)", "Mid-Low (Q2)", "Mid-High (Q3)", "Premium (Q4)"],
        )
        seg_df = df.assign(segment=tiers)
        summary = (
            seg_df.groupby("segment", observed=False)
            .agg(
                count=(TARGET_COL, "count"),
                avg_price=(TARGET_COL, "mean"),
                avg_area=("area", "mean"),
                avg_bedrooms=("bedrooms", "mean"),
                ac_share_pct=("airconditioning", lambda s: (s == "yes").mean() * 100),
            )
            .reset_index()
        )
        return {
            "analysis_type": "price_segments",
            "segments": summary.round(2).to_dict(orient="records"),
        }

    if kind == "model_performance":
        artifacts = load_artifacts(artifacts_dir=artifacts_dir)
        return {
            "analysis_type": "model_performance",
            "best_model_name": artifacts["metrics"]["best_model_name"],
            "selection_criterion": artifacts["metrics"]["selection_criterion"],
            "models": artifacts["metrics"]["models"],
        }

    raise ValueError(
        "analysis_type must be one of: 'correlation', 'group_by', 'outliers', 'price_segments', 'model_performance'."
    )


TOOL_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "predict_property_price": predict_property_price_tool,
    "get_market_statistics": get_market_statistics_tool,
    "compare_properties": compare_properties_tool,
    "explain_property_shap": explain_property_shap_tool,
    "analyze_market_data": analyze_market_data_tool,
}


GROQ_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "predict_property_price",
            "description": (
                "Predict property price using the trained ML regression pipeline. "
                "Returns predicted price, 80% empirical confidence interval, model error metrics, and disclaimers."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "area": {
                        "type": "number",
                        "description": "Property area in square feet (300-50000).",
                    },
                    "bedrooms": {
                        "type": "integer",
                        "description": "Number of bedrooms (1-15).",
                    },
                    "bathrooms": {
                        "type": "integer",
                        "description": "Number of bathrooms (1-15).",
                    },
                    "stories": {
                        "type": "integer",
                        "description": "Number of stories/floors (1-10).",
                    },
                    "parking": {
                        "type": "integer",
                        "description": "Number of parking spaces (0-10).",
                    },
                    "mainroad": {"type": "string", "enum": ["yes", "no"]},
                    "guestroom": {"type": "string", "enum": ["yes", "no"]},
                    "basement": {"type": "string", "enum": ["yes", "no"]},
                    "hotwaterheating": {"type": "string", "enum": ["yes", "no"]},
                    "airconditioning": {"type": "string", "enum": ["yes", "no"]},
                    "prefarea": {
                        "type": "string",
                        "enum": ["yes", "no"],
                        "description": "Located in preferred neighborhood.",
                    },
                    "furnishingstatus": {
                        "type": "string",
                        "enum": ["furnished", "semi-furnished", "unfurnished"],
                    },
                },
                "required": ["area", "bedrooms", "bathrooms", "stories", "parking"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_market_statistics",
            "description": (
                "Query real summary statistics from the housing dataset, optionally filtered by bedrooms, "
                "furnishingstatus, airconditioning, prefarea, mainroad, or area bounds."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "bedrooms": {"type": "integer"},
                    "furnishingstatus": {
                        "type": "string",
                        "enum": ["furnished", "semi-furnished", "unfurnished"],
                    },
                    "airconditioning": {"type": "string", "enum": ["yes", "no"]},
                    "prefarea": {"type": "string", "enum": ["yes", "no"]},
                    "mainroad": {"type": "string", "enum": ["yes", "no"]},
                    "min_area": {"type": "number"},
                    "max_area": {"type": "number"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_properties",
            "description": (
                "Compare 2 to 5 properties side by side with predicted prices, 80% intervals, "
                "price per sq ft, and top SHAP drivers."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "properties": {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": 5,
                        "items": {
                            "type": "object",
                            "properties": {
                                "label": {"type": "string"},
                                "area": {"type": "number"},
                                "bedrooms": {"type": "integer"},
                                "bathrooms": {"type": "integer"},
                                "stories": {"type": "integer"},
                                "parking": {"type": "integer"},
                                "mainroad": {"type": "string", "enum": ["yes", "no"]},
                                "guestroom": {"type": "string", "enum": ["yes", "no"]},
                                "basement": {"type": "string", "enum": ["yes", "no"]},
                                "hotwaterheating": {
                                    "type": "string",
                                    "enum": ["yes", "no"],
                                },
                                "airconditioning": {
                                    "type": "string",
                                    "enum": ["yes", "no"],
                                },
                                "prefarea": {"type": "string", "enum": ["yes", "no"]},
                                "furnishingstatus": {
                                    "type": "string",
                                    "enum": [
                                        "furnished",
                                        "semi-furnished",
                                        "unfurnished",
                                    ],
                                },
                            },
                            "required": [
                                "area",
                                "bedrooms",
                                "bathrooms",
                                "stories",
                                "parking",
                            ],
                        },
                    }
                },
                "required": ["properties"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "explain_property_shap",
            "description": (
                "Explain price drivers with SHAP values. Provide property attributes for a local "
                "prediction explanation, or omit them to inspect global SHAP feature importance."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "area": {"type": "number"},
                    "bedrooms": {"type": "integer"},
                    "bathrooms": {"type": "integer"},
                    "stories": {"type": "integer"},
                    "parking": {"type": "integer"},
                    "mainroad": {"type": "string", "enum": ["yes", "no"]},
                    "guestroom": {"type": "string", "enum": ["yes", "no"]},
                    "basement": {"type": "string", "enum": ["yes", "no"]},
                    "hotwaterheating": {"type": "string", "enum": ["yes", "no"]},
                    "airconditioning": {"type": "string", "enum": ["yes", "no"]},
                    "prefarea": {"type": "string", "enum": ["yes", "no"]},
                    "furnishingstatus": {
                        "type": "string",
                        "enum": ["furnished", "semi-furnished", "unfurnished"],
                    },
                    "top_n": {"type": "integer", "default": 8},
                    "include_global": {"type": "boolean", "default": True},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_market_data",
            "description": (
                "Perform analytical queries on the real housing dataset or trained ML benchmarks. "
                "Supported analysis_type: correlation, group_by, outliers, price_segments, model_performance."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "analysis_type": {
                        "type": "string",
                        "enum": [
                            "correlation",
                            "group_by",
                            "outliers",
                            "price_segments",
                            "model_performance",
                        ],
                    },
                    "group_by": {
                        "type": "string",
                        "description": "Column to group by when analysis_type is 'group_by'.",
                    },
                },
                "required": ["analysis_type"],
            },
        },
    },
]


def execute_tool(tool_name: str, arguments: dict[str, Any]) -> str:
    """Execute a registered tool safely and return serialized JSON for the LLM."""
    fn = TOOL_REGISTRY.get(tool_name)
    if fn is None:
        return json.dumps({"error": f"Unknown tool '{tool_name}'."})

    try:
        result = fn(**(arguments or {}))
        return json.dumps(result, default=str)
    except Exception as exc:
        logger.warning("Tool '%s' failed: %s", tool_name, exc)
        return json.dumps({"error": str(exc)})
