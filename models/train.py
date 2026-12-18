"""Leakage-free ML training (nested CV), evaluation, persistence, and SHAP explainability."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from scipy import sparse
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from utils.config import (
    ARTIFACTS_DIR,
    BEST_MODEL_PATH,
    DATASET_PATH,
    EVAL_DATA_PATH,
    METRICS_PATH,
    NUMERIC_BASE_FEATURES,
    RAW_FEATURES,
    SHAP_SUMMARY_PATH,
    TARGET_COL,
    get_logger,
)
from utils.preprocessing import (
    build_preprocessor,
    load_housing_data,
    validate_property_input,
)

logger = get_logger(__name__)

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
N_JOBS = 1  # raise (e.g. -1) if your environment allows multiprocessing
OUTER_SPLITS = 5  # outer folds: unbiased performance estimate used for model selection
INNER_SPLITS = 3  # inner folds: hyperparameter search only
BACKGROUND_SIZE = 100  # rows of training data kept as SHAP background
SHAP_SAMPLE_SIZE = 120  # rows of per-sample SHAP values saved for plots
INTERVAL_QUANTILES = (10, 90)  # 80% prediction interval

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "Linear Regression": {
        "estimator": LinearRegression(),
        "param_grid": {},
        "scale_numeric": True,
    },
    "Ridge Regression": {
        "estimator": Ridge(random_state=42),
        "param_grid": {"model__alpha": [0.5, 1.0, 5.0, 10.0, 25.0, 50.0, 100.0]},
        "scale_numeric": True,
    },
    "Lasso Regression": {
        "estimator": Lasso(max_iter=20000, random_state=42),
        "param_grid": {
            "model__alpha": [100.0, 500.0, 1000.0, 5000.0, 10000.0, 25000.0]
        },
        "scale_numeric": True,
    },
    "Random Forest": {
        "estimator": RandomForestRegressor(random_state=42, n_jobs=N_JOBS),
        "param_grid": {
            "model__n_estimators": [150, 300],
            "model__max_depth": [6, 10, None],
            "model__min_samples_leaf": [1, 2, 4],
        },
        "scale_numeric": False,
    },
    "XGBoost": {
        "estimator": XGBRegressor(
            random_state=42,
            objective="reg:squarederror",
            n_jobs=N_JOBS,
            verbosity=0,
        ),
        "param_grid": {
            "model__n_estimators": [150, 250],
            "model__max_depth": [3, 4, 6],
            "model__learning_rate": [0.03, 0.06, 0.1],
            "model__subsample": [0.8, 1.0],
        },
        "scale_numeric": False,
    },
}


# ----------------------------------------------------------------------------
# Metrics and small helpers
# ----------------------------------------------------------------------------
def compute_regression_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, float]:
    """Compute standard regression evaluation metrics."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "mae": mae,
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def _to_dense(matrix: Any) -> np.ndarray:
    """Return a dense float array (handles sparse output from one-hot encoders)."""
    if sparse.issparse(matrix):
        matrix = matrix.toarray()
    return np.asarray(matrix, dtype=float)


def _feature_names(preprocessor: Any) -> list[str]:
    """Readable feature names from the fitted preprocessor."""
    names = None
    if hasattr(preprocessor, "get_feature_names_out"):
        try:
            names = preprocessor.get_feature_names_out()
        except Exception:  # noqa: BLE001 - fall back to the inner transformer
            names = None
    if names is None:
        names = preprocessor.named_steps["column_transformer"].get_feature_names_out()
    return [str(name).split("__")[-1] for name in names]


# ----------------------------------------------------------------------------
# Prediction intervals (relative / heteroscedastic-aware)
# ----------------------------------------------------------------------------
def _interval_from_calibration(
    pred: np.ndarray, calib: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Scale the calibrated relative-residual quantiles by the predicted price."""
    pred = np.asarray(pred, dtype=float)
    if (
        "price_floor" in calib
        and "rel_residual_q10" in calib
        and "rel_residual_q90" in calib
    ):
        scale = np.maximum(pred, calib["price_floor"])
        lower = np.maximum(0.0, pred + scale * calib["rel_residual_q10"])
        upper = np.maximum(lower, pred + scale * calib["rel_residual_q90"])
        return lower, upper
    # Fallback for legacy fixed-residual calibration artifacts
    lower = np.maximum(0.0, pred + float(calib.get("residual_q10", 0.0)))
    upper = np.maximum(lower, pred + float(calib.get("residual_q90", 0.0)))
    return lower, upper


def _compute_oof_calibration(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: KFold,
) -> dict[str, Any]:
    """Out-of-fold residual statistics, including *relative* residual quantiles.

    Relative residuals make the interval width grow with the predicted price,
    which fits house prices far better than a constant +/- band.
    """
    oof_preds = cross_val_predict(
        clone(pipeline), X_train, y_train, cv=cv, n_jobs=N_JOBS
    )
    y_arr = y_train.to_numpy(dtype=float)

    price_floor = float(0.1 * np.median(y_arr))  # avoids blow-up for tiny predictions
    scale = np.maximum(oof_preds, price_floor)
    rel_residuals = (y_arr - oof_preds) / scale
    q_lo, q_hi = np.percentile(rel_residuals, INTERVAL_QUANTILES)

    return {
        "oof_mae": round(float(mean_absolute_error(y_arr, oof_preds)), 2),
        "oof_rmse": round(float(np.sqrt(mean_squared_error(y_arr, oof_preds))), 2),
        "rel_residual_q10": float(q_lo),
        "rel_residual_q90": float(q_hi),
        "rel_residual_std": float(np.std(rel_residuals)),
        "price_floor": price_floor,
    }


# ----------------------------------------------------------------------------
# SHAP
# ----------------------------------------------------------------------------
def _build_shap_explainer(
    pipeline: Pipeline, background_raw: pd.DataFrame
) -> tuple[Any, list[str]]:
    """Build the right SHAP explainer for the winning estimator."""
    preprocessor = pipeline.named_steps["preprocessor"]
    estimator = pipeline.named_steps["model"]
    background = _to_dense(preprocessor.transform(background_raw))
    feature_names = _feature_names(preprocessor)

    if isinstance(estimator, (RandomForestRegressor, XGBRegressor)):
        explainer = shap.TreeExplainer(estimator)
    elif isinstance(estimator, (LinearRegression, Ridge, Lasso)):
        explainer = shap.LinearExplainer(estimator, background)
    else:
        explainer = shap.Explainer(estimator.predict, background)
    return explainer, feature_names


def _shap_values_and_base(
    explainer: Any, X_trans: np.ndarray
) -> tuple[np.ndarray, float]:
    """Return (n_samples x n_features SHAP matrix, scalar base value) for any explainer type."""
    if hasattr(explainer, "shap_values") and hasattr(explainer, "expected_value"):
        values = explainer.shap_values(X_trans)
        if isinstance(values, list):
            values = values[0]
        base = float(np.asarray(explainer.expected_value, dtype=float).ravel()[0])
    else:
        explanation = explainer(X_trans)
        values = explanation.values
        base = float(np.mean(np.asarray(explanation.base_values, dtype=float)))
    return np.asarray(values, dtype=float), base


def _compute_global_shap_summary(
    pipeline: Pipeline,
    X_background: pd.DataFrame,
    X_eval: pd.DataFrame,
) -> dict[str, Any]:
    """Global SHAP importance plus per-sample explanations on evaluation data."""
    explainer, feature_names = _build_shap_explainer(pipeline, X_background)
    X_eval_trans = _to_dense(pipeline.named_steps["preprocessor"].transform(X_eval))
    shap_values, base_value = _shap_values_and_base(explainer, X_eval_trans)

    mean_abs = np.mean(np.abs(shap_values), axis=0)
    ranking = sorted(
        (
            {"feature": name, "mean_abs_shap": round(float(val), 2)}
            for name, val in zip(feature_names, mean_abs)
        ),
        key=lambda item: item["mean_abs_shap"],
        reverse=True,
    )
    n = min(len(shap_values), SHAP_SAMPLE_SIZE)
    return {
        "base_value": round(base_value, 2),
        "feature_names": feature_names,
        "global_importance": ranking,
        "sample_shap_values": shap_values[:n].tolist(),
        "sample_feature_values": X_eval_trans[:n].tolist(),
    }


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def train_and_evaluate(
    dataset_path: Path = DATASET_PATH,
    artifacts_dir: Path = ARTIFACTS_DIR,
    random_state: int = 42,
) -> dict[str, Any]:
    """Nested-CV training, model selection, held-out evaluation, and artifact saving.

    Model selection uses nested cross-validation: hyperparameters are tuned in an
    inner loop, and the outer loop scores the *whole tuning procedure* on folds it
    never tuned on. This keeps heavily tuned models (RF, XGBoost) from being
    favoured over untuned ones by optimistic validation scores.
    """
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    df = load_housing_data(dataset_path=dataset_path)

    X = df[RAW_FEATURES].copy()
    y = df[TARGET_COL].astype(float).copy()

    # Stratify by price quintiles so train and test cover the same price distribution
    price_bins = pd.qcut(y, q=5, labels=False, duplicates="drop")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=price_bins
    )

    outer_cv = KFold(n_splits=OUTER_SPLITS, shuffle=True, random_state=random_state)
    inner_cv = KFold(n_splits=INNER_SPLITS, shuffle=True, random_state=random_state)
    scoring = {
        "neg_mae": "neg_mean_absolute_error",
        "neg_mse": "neg_mean_squared_error",
        "neg_rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }

    trained_pipelines: dict[str, Pipeline] = {}
    comparison_rows: list[dict[str, Any]] = []
    predictions_by_model: dict[str, dict[str, Any]] = {}

    for model_name, spec in MODEL_SPECS.items():
        logger.info("Training and nested-cross-validating %s...", model_name)
        pipeline = Pipeline(
            steps=[
                (
                    "preprocessor",
                    build_preprocessor(scale_numeric=spec["scale_numeric"]),
                ),
                (
                    "model",
                    clone(spec["estimator"]),
                ),  # never mutate the module-level spec
            ]
        )

        if spec["param_grid"]:
            learner: Any = GridSearchCV(
                estimator=pipeline,
                param_grid=spec["param_grid"],
                cv=inner_cv,
                scoring="neg_root_mean_squared_error",
                refit=True,
                n_jobs=N_JOBS,
            )
        else:
            learner = pipeline

        # Unbiased estimate: the grid search is re-run inside every outer fold
        cv_res = cross_validate(
            learner, X_train, y_train, cv=outer_cv, scoring=scoring, n_jobs=1
        )

        # Final fit on the full training split (tuned with the inner CV)
        learner.fit(X_train, y_train)
        if isinstance(learner, GridSearchCV):
            best_estimator = learner.best_estimator_
            best_params = learner.best_params_
        else:
            best_estimator = learner
            best_params = {}

        cv_mae = float(-np.mean(cv_res["test_neg_mae"]))
        cv_mse = float(-np.mean(cv_res["test_neg_mse"]))
        cv_rmse = float(-np.mean(cv_res["test_neg_rmse"]))
        cv_r2 = float(np.mean(cv_res["test_r2"]))

        y_test_pred = np.asarray(best_estimator.predict(X_test), dtype=float)
        test_metrics = compute_regression_metrics(y_test.to_numpy(), y_test_pred)

        trained_pipelines[model_name] = best_estimator
        comparison_rows.append(
            {
                "model": model_name,
                "cv_mae": round(cv_mae, 2),
                "cv_mse": round(cv_mse, 2),
                "cv_rmse": round(cv_rmse, 2),
                "cv_r2": round(cv_r2, 4),
                "test_mae": round(test_metrics["mae"], 2),
                "test_mse": round(test_metrics["mse"], 2),
                "test_rmse": round(test_metrics["rmse"], 2),
                "test_r2": round(test_metrics["r2"], 4),
                "best_params": best_params,
            }
        )
        predictions_by_model[model_name] = {
            "y_test": y_test.to_numpy().tolist(),
            "y_pred": y_test_pred.tolist(),
            "residuals": (y_test.to_numpy() - y_test_pred).tolist(),
        }
        logger.info(
            "%s | Nested CV RMSE: %.2f | Nested CV R2: %.4f | Test RMSE: %.2f | Test R2: %.4f",
            model_name,
            cv_rmse,
            cv_r2,
            test_metrics["rmse"],
            test_metrics["r2"],
        )

    # Select strictly on nested-CV RMSE (train split only) so the test set stays untouched
    comparison_rows.sort(key=lambda row: row["cv_rmse"])
    best_row = comparison_rows[0]
    best_model_name = best_row["model"]
    best_pipeline = trained_pipelines[best_model_name]
    logger.info("Selected best model via nested CV RMSE: %s", best_model_name)

    # Calibrated, price-proportional prediction interval
    calibration = _compute_oof_calibration(best_pipeline, X_train, y_train, outer_cv)
    test_pred = best_pipeline.predict(X_test)
    low, high = _interval_from_calibration(test_pred, calibration)
    y_test_arr = y_test.to_numpy()
    calibration["test_interval_coverage"] = round(
        float(np.mean((y_test_arr >= low) & (y_test_arr <= high))), 4
    )
    logger.info(
        "80%% interval empirical coverage on test split: %.1f%%",
        100 * calibration["test_interval_coverage"],
    )

    # Small SHAP background sample (full X_train is unnecessary and bloats the bundle)
    background = X_train.sample(
        n=min(BACKGROUND_SIZE, len(X_train)), random_state=random_state
    )
    shap_summary = _compute_global_shap_summary(best_pipeline, background, X_test)

    training_ranges = {
        col: {"min": float(X_train[col].min()), "max": float(X_train[col].max())}
        for col in NUMERIC_BASE_FEATURES
    }

    metadata = {
        "best_model_name": best_model_name,
        "selection_criterion": f"{OUTER_SPLITS}-fold nested CV RMSE (train split only)",
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "models": comparison_rows,
        "confidence_calibration": calibration,
        "training_numeric_ranges": training_ranges,
        "target_stats": {
            "min": float(y.min()),
            "max": float(y.max()),
            "mean": float(y.mean()),
            "median": float(y.median()),
        },
    }

    best_bundle = {
        "model_name": best_model_name,
        "pipeline": best_pipeline,
        "X_train_background": background,
        "metadata": metadata,
    }
    joblib.dump(best_bundle, artifacts_dir / BEST_MODEL_PATH.name)
    joblib.dump(
        {
            "predictions_by_model": predictions_by_model,
            "X_test": X_test.reset_index(drop=True),
            "y_test": y_test.reset_index(drop=True),
        },
        artifacts_dir / EVAL_DATA_PATH.name,
    )
    (artifacts_dir / METRICS_PATH.name).write_text(json.dumps(metadata, indent=2))
    (artifacts_dir / SHAP_SUMMARY_PATH.name).write_text(
        json.dumps(shap_summary, indent=2)
    )

    clear_caches()  # make sure later loads see the freshly trained artifacts
    logger.info("Saved all model artifacts to %s", artifacts_dir)
    return {"metadata": metadata, "shap_summary": shap_summary}


# ----------------------------------------------------------------------------
# Loading (cached)
# ----------------------------------------------------------------------------
def clear_caches() -> None:
    """Drop cached artifacts/explainers (call after retraining or replacing files)."""
    _load_artifacts_cached.cache_clear()
    _get_explainer.cache_clear()


@lru_cache(maxsize=4)
def _load_artifacts_cached(artifacts_dir: Path) -> dict[str, Any]:
    paths = {
        "best": artifacts_dir / BEST_MODEL_PATH.name,
        "metrics": artifacts_dir / METRICS_PATH.name,
        "eval": artifacts_dir / EVAL_DATA_PATH.name,
        "shap": artifacts_dir / SHAP_SUMMARY_PATH.name,
    }
    if not all(p.exists() for p in paths.values()):
        logger.info(
            "Model artifacts incomplete in %s; running training pipeline...",
            artifacts_dir,
        )
        train_and_evaluate(artifacts_dir=artifacts_dir)

    return {
        "best_bundle": joblib.load(paths["best"]),
        "metrics": json.loads(paths["metrics"].read_text()),
        "eval_data": joblib.load(paths["eval"]),
        "shap_summary": json.loads(paths["shap"].read_text()),
    }


def load_artifacts(artifacts_dir: Path = ARTIFACTS_DIR) -> dict[str, Any]:
    """Load (and cache) the model bundle, metrics JSON, evaluation results, and SHAP summary.

    Trains automatically if any artifact file is missing.
    """
    return _load_artifacts_cached(Path(artifacts_dir))


@lru_cache(maxsize=4)
def _get_explainer(artifacts_dir: Path) -> tuple[Any, list[str]]:
    bundle = load_artifacts(artifacts_dir)["best_bundle"]
    return _build_shap_explainer(bundle["pipeline"], bundle["X_train_background"])


# ----------------------------------------------------------------------------
# Inference
# ----------------------------------------------------------------------------
def predict_property_price(
    property_input: dict[str, Any],
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> dict[str, Any]:
    """Validate property attributes, predict price, and attach a calibrated 80% interval."""
    validated = validate_property_input(property_input)
    artifacts = load_artifacts(artifacts_dir=artifacts_dir)
    bundle = artifacts["best_bundle"]
    metadata = artifacts["metrics"]
    pipeline: Pipeline = bundle["pipeline"]

    input_df = pd.DataFrame([validated])[RAW_FEATURES]
    predicted_price = float(max(0.0, pipeline.predict(input_df)[0]))

    calib = metadata["confidence_calibration"]
    best_row = next(
        m for m in metadata["models"] if m["model"] == metadata["best_model_name"]
    )
    low_arr, high_arr = _interval_from_calibration(np.array([predicted_price]), calib)
    lower_bound, upper_bound = float(low_arr[0]), float(high_arr[0])

    out_of_range = []
    for col, bounds in metadata["training_numeric_ranges"].items():
        val = float(validated[col])
        if val < bounds["min"] or val > bounds["max"]:
            out_of_range.append(
                f"{col}={val} (training range {bounds['min']:.0f}–{bounds['max']:.0f})"
            )

    coverage = calib.get("test_interval_coverage")
    coverage_note = (
        f" (empirical coverage on held-out test data: {coverage:.0%})"
        if coverage is not None
        else ""
    )
    limitations = [
        "Estimated 80% prediction interval from out-of-fold relative residuals "
        f"(width scales with the predicted price){coverage_note}: {lower_bound:,.0f} to {upper_bound:,.0f}.",
        f"Model generalization error on held-out test split: RMSE {best_row['test_rmse']:,.0f}, "
        f"MAE {best_row['test_mae']:,.0f}, R² {best_row['test_r2']:.4f}.",
        "Regression estimates are statistical approximations derived from historical tabular features "
        "(missing micro-location, property condition, macroeconomic shifts) and are NOT guaranteed "
        "selling prices or formal appraisals.",
    ]
    if out_of_range:
        limitations.append(
            "Extrapolation warning — inputs outside training range: "
            + "; ".join(out_of_range)
            + "."
        )

    return {
        "validated_input": validated,
        "model_used": metadata["best_model_name"],
        "predicted_price": round(predicted_price, 2),
        "interval_80_low": round(lower_bound, 2),
        "interval_80_high": round(upper_bound, 2),
        "test_rmse": best_row["test_rmse"],
        "test_mae": best_row["test_mae"],
        "test_r2": best_row["test_r2"],
        "out_of_range_features": out_of_range,
        "disclaimer": "Statistical ML estimate only — not a guaranteed market selling price or certified valuation.",
        "limitations": limitations,
    }


def explain_prediction_shap(
    property_input: dict[str, Any],
    top_n: int = 8,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> dict[str, Any]:
    """Local SHAP feature contributions for a single property price prediction."""
    validated = validate_property_input(property_input)
    bundle = load_artifacts(artifacts_dir=artifacts_dir)["best_bundle"]
    pipeline: Pipeline = bundle["pipeline"]

    explainer, feature_names = _get_explainer(
        Path(artifacts_dir)
    )  # built once, then cached
    input_df = pd.DataFrame([validated])[RAW_FEATURES]
    X_trans = _to_dense(pipeline.named_steps["preprocessor"].transform(input_df))

    shap_matrix, base_value = _shap_values_and_base(explainer, X_trans)
    row_shap = shap_matrix.ravel()

    raw_prediction = float(
        pipeline.predict(input_df)[0]
    )  # equals base_value + sum(SHAP)
    contributions = [
        {
            "feature": name,
            "feature_value": round(float(fval), 3),
            "shap_impact": round(float(sval), 2),
            "direction": "increases price" if sval >= 0 else "decreases price",
        }
        for name, fval, sval in zip(feature_names, X_trans.ravel(), row_shap)
    ]
    contributions.sort(key=lambda item: abs(item["shap_impact"]), reverse=True)

    return {
        "model_used": bundle["model_name"],
        "base_value": round(base_value, 2),
        "model_output": round(raw_prediction, 2),  # unclipped; matches the SHAP sum
        "predicted_price": round(
            max(0.0, raw_prediction), 2
        ),  # clipped at 0 for display
        "top_contributions": contributions[:top_n],
        "all_contributions": contributions,
    }


if __name__ == "__main__":
    results = train_and_evaluate()
    print(json.dumps(results["metadata"]["models"], indent=2))
    print(
        "Interval coverage on test:",
        results["metadata"]["confidence_calibration"]["test_interval_coverage"],
    )
