"""Versioned refund-risk inference: shared features, saved segments, no fitting."""

from collections.abc import Mapping
from datetime import date
from functools import lru_cache
from numbers import Real
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data import PROJECT_ROOT, read_orders, require_columns
from src.features import build_features
from src.segments import attach_segments
from src.train import (
    MODEL_FEATURES,
    binary_classification_metrics,
    load_fixed_split,
    positive_class_probabilities,
    select_model_features,
    select_tuning_models,
)

# B6 test-cost minimum; this prescribed test-set choice can be optimistic.
RISK_THRESHOLD = 0.2
ACTIVE_VERSION = "v2"
TEXT_FIELDS = (
    "order_id",
    "customer_id",
    "order_date",
    "city",
    "city_tier",
    "cuisine_category",
    "membership_level",
    "payment_mode",
    "weather",
)
NUMERIC_FIELDS = (
    "order_hour",
    "items_count",
    "order_value_inr",
    "delivery_distance_km",
    "promised_eta_min",
    "actual_delivery_min",
    "restaurant_rating",
    "customer_age",
    "customer_tenure_days",
    "orders_last_90d",
    "avg_order_value_inr",
)
CLEANED_FIELDS = (*TEXT_FIELDS, *NUMERIC_FIELDS, "is_high_value_order")
INTEGER_FIELDS = (
    "order_hour",
    "items_count",
    "promised_eta_min",
    "actual_delivery_min",
    "customer_age",
    "customer_tenure_days",
    "orders_last_90d",
)


def _path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


@lru_cache(maxsize=2)
def _model_bundle(version: str) -> dict:
    if version not in ("v1", "v2"):
        raise ValueError("Model version must be 'v1' or 'v2'")
    path = PROJECT_ROOT / f"models/model_{version}.pkl"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path.name}; run B9 model export first")
    # Only load trusted local project artifacts; joblib is not a safe upload format.
    bundle = joblib.load(path)
    if (
        not isinstance(bundle, dict)
        or bundle.get("version") != version
        or tuple(bundle.get("features", ())) != MODEL_FEATURES
        or bundle.get("risk_threshold") != RISK_THRESHOLD
        or "pipeline" not in bundle
    ):
        raise ValueError(f"Invalid {version} artifact or incompatible feature schema")
    pipeline = bundle["pipeline"]
    names = getattr(pipeline, "feature_names_in_", None)
    if names is None:
        names = getattr(pipeline.named_steps["model"], "feature_names_in_", ())
    if tuple(names) != MODEL_FEATURES:
        raise ValueError("Saved pipeline feature order does not match inference")
    return bundle


def load_model(version: str):
    """Load/cache the fitted pipeline for v1 or v2; never train or modify it."""
    if not isinstance(version, str) or version not in ("v1", "v2"):
        raise ValueError("Model version must be 'v1' or 'v2'")
    return _model_bundle(version)["pipeline"]


@lru_cache(maxsize=1)
def _segment_mapping() -> pd.DataFrame:
    return read_orders(_path("data/processed/customer_segments.csv"))


def clear_prediction_cache() -> None:
    """Explicitly refresh caches after replacing trusted artifacts between runs."""
    _model_bundle.cache_clear()
    _segment_mapping.cache_clear()


def _cleaned_inputs(orders: pd.DataFrame) -> pd.DataFrame:
    require_columns(orders, CLEANED_FIELDS)
    if orders.empty:
        raise ValueError("At least one cleaned order is required")
    # Ignore target and all supplied derived fields: recompute from cleaned inputs.
    result = orders.loc[:, list(CLEANED_FIELDS)].copy()
    for name in TEXT_FIELDS:
        if not result[name].map(lambda v: isinstance(v, str) and bool(v.strip())).all():
            raise ValueError(f"{name} must contain nonempty strings")
    for name in NUMERIC_FIELDS:
        if (
            not result[name]
            .map(lambda v: isinstance(v, Real) and not isinstance(v, (bool, np.bool_)))
            .all()
        ):
            raise ValueError(f"{name} must contain numbers, not strings or booleans")
        values = result[name].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"{name} must contain finite nonnegative numbers")
        if name in INTEGER_FIELDS and (values != np.floor(values)).any():
            raise ValueError(f"{name} must contain whole numbers")
    if result.order_hour.gt(23).any() or result.restaurant_rating.gt(5).any():
        raise ValueError("order_hour must be 0–23 and restaurant_rating 0–5")
    if not result.is_high_value_order.map(
        lambda v: isinstance(v, (bool, np.bool_))
    ).all():
        raise ValueError("is_high_value_order must contain booleans")
    return result


def _inference_features(orders: pd.DataFrame) -> pd.DataFrame:
    cleaned = _cleaned_inputs(orders)
    return select_model_features(
        attach_segments(build_features(cleaned), _segment_mapping())
    )


def predict_one(order_dict: Mapping) -> float:
    """Return v2 positive-class probability for a complete cleaned-order record.

    Requires CLEANED_FIELDS, accepts an optional ignored target. Unknown customers
    are rejected. Dates use explicit YYYY-MM-DD or DD-MM-YYYY. No cleaning,
    clustering or modelling statistics are fitted at inference.
    """
    if not isinstance(order_dict, Mapping):
        raise ValueError("A cleaned order must be a mapping of field names to values")
    features = _inference_features(pd.DataFrame([dict(order_dict)]))
    return float(positive_class_probabilities(load_model(ACTIVE_VERSION), features)[0])


def predict_batch(input_csv: str | Path, output_csv: str | Path) -> pd.DataFrame:
    """Score cleaned CSV rows in order; return order_id, risk_probability and flag.

    Return values are in-memory float64 probabilities before CSV round-tripping.
    CSV booleans must be True/False. Target/extra derived columns are ignored.
    Flags use probability >= RISK_THRESHOLD and require human review. Refuses
    overwrites, including input/output aliasing, to protect canonical artifacts.
    """
    source, destination = _path(input_csv), _path(output_csv)
    if source.resolve() == destination.resolve() or destination.exists():
        raise FileExistsError(
            "Output already exists or aliases input; choose a new file"
        )
    orders = read_orders(source)
    features = _inference_features(orders)
    probabilities = positive_class_probabilities(load_model(ACTIVE_VERSION), features)
    result = pd.DataFrame(
        {
            "order_id": orders.order_id.to_numpy(),
            "risk_probability": probabilities,
            "flag": probabilities >= RISK_THRESHOLD,
        }
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8", newline="") as output:
        result.to_csv(output, index=False, float_format="%.17g")
    return result


def save_model_versions(root: str | Path = PROJECT_ROOT) -> pd.DataFrame:
    """Export existing fitted CV-selected pipelines and measured registry; no fits.

    Refuses to replace either version or registry. Registry F1 uses 0.5 for both
    versions to match B3/B5 comparisons; serving uses the B6 threshold 0.2.
    """
    root = _path(root)
    paths = [root / f"models/model_{v}.pkl" for v in ("v1", "v2")]
    registry = root / "models/model_registry.md"
    if any(p.exists() for p in (*paths, registry)):
        raise FileExistsError(
            "Model versions/registry exist; inspect rather than overwrite"
        )
    baseline = joblib.load(root / "models/baseline_comparison.pkl")
    tuning = joblib.load(root / "models/tuning_results.pkl")
    selection = select_tuning_models(tuning["baseline_cv"], tuning["searches"])
    if selection != tuning["selection"]:
        raise ValueError("Saved model selection disagrees with training CV evidence")
    for artifact in (baseline, tuning):
        if tuple(artifact["features"]) != MODEL_FEATURES:
            raise ValueError("Source model feature schema does not match inference")
    orders = pd.read_csv(root / "data/processed/orders_model.csv")
    _, test = load_fixed_split(orders, root=root)
    features = select_model_features(test)
    rows, bundles = [], []
    for version, name, pipeline in (
        (
            "v1",
            selection["best_untuned"],
            baseline["models"][selection["best_untuned"]],
        ),
        (
            "v2",
            selection["tuned_champion"],
            tuning["searches"][selection["tuned_champion"]].best_estimator_,
        ),
    ):
        metrics = binary_classification_metrics(
            test.refund_requested,
            positive_class_probabilities(pipeline, features),
            threshold=0.5,
        )
        estimator = pipeline.named_steps["model"]
        params = estimator.get_params()
        keys = (
            ("C", "l1_ratio", "solver", "max_iter")
            if name == "logistic_regression"
            else (
                "n_estimators",
                "max_depth",
                "learning_rate",
                "subsample",
                "colsample_bytree",
                "reg_lambda",
                "min_child_weight",
            )
        )
        hyperparameters = ", ".join(
            f"{key}={params[key]}" for key in keys if key in params
        )
        row = {
            "version": version,
            "file": f"model_{version}.pkl",
            "training_data": "data/processed/orders_model.csv (fixed 3200 training IDs)",
            "model": name,
            "key_hyperparameters": hyperparameters,
            "roc_auc": metrics["roc_auc"],
            "f1": metrics["f1"],
            "evaluation_threshold": 0.5,
            "date": date.today().isoformat(),
        }
        rows.append(row)
        bundles.append(
            {
                "version": version,
                "pipeline": pipeline,
                "features": list(MODEL_FEATURES),
                "risk_threshold": RISK_THRESHOLD,
                "registry": row,
                "selection": selection,
                "test_metrics": metrics,
            }
        )
    from scripts.part_a import markdown_table

    table = pd.DataFrame(rows)
    content = (
        "# Refund-risk model registry\n\n"
        + markdown_table(table)
        + (
            "\n\nSelected by five-fold training ROC AUC only: v1 best untuned baseline, "
            "v2 tuned champion. F1 above is measured at 0.5, matching B3/B5; serving "
            "flags use the B6 test-cost threshold 0.2 (>=). Test threshold selection "
            "is a prescribed exception and may be optimistic.\n\n"
            "Each trusted joblib bundle stores the fitted pipeline, exact 36-column "
            "schema and threshold. Feature engineering and known-customer segment "
            "lookup use src/predict.py and data/processed/customer_segments.csv. "
            "Unknown customers are rejected. No training occurs during export or "
            "inference. Synthetic data, global cleaning/segmentation, repeated "
            "customers across the order split and post-delivery features limit "
            "generalization. Flags require human review.\n"
        )
    )
    paths[0].parent.mkdir(parents=True, exist_ok=True)
    for path, bundle in zip(paths, bundles):
        with path.open("xb") as output:
            joblib.dump(bundle, output)
    with registry.open("x", encoding="utf-8") as output:
        output.write(content)
    clear_prediction_cache()
    return table
