"""Part B split and model input contracts; importing this module fits nothing."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import PROJECT_ROOT, require_columns
from src.features import NOMINAL_CATEGORIES

TARGET = "refund_requested"
RANDOM_STATE = 42
TEST_SIZE = 0.2
# Labels belong to the reviewed B1 K=3 mapping; they have no ordinal meaning.
SEGMENT_VALUES = (0, 1, 2)
NUMERIC_FEATURES = (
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
    "is_high_value_order",
    "order_month",
    "order_dayofweek",
    "is_weekend",
    "delay_min",
    "delay_ratio",
    "value_per_item",
    "membership_level_code",
)
NOMINAL_FEATURES = tuple(
    f"{name}_{category}"
    for name, categories in NOMINAL_CATEGORIES.items()
    for category in categories
)
SEGMENT_FEATURES = tuple(f"segment_{label}" for label in SEGMENT_VALUES)
MODEL_FEATURES = (*NUMERIC_FEATURES, *NOMINAL_FEATURES, *SEGMENT_FEATURES)


def select_model_features(orders: pd.DataFrame) -> pd.DataFrame:
    """Return the fixed numeric schema with stateless segment one-hot encoding.

    Accept target-free inference tables. Raw categories and distance_band are
    excluded: A's encodings and continuous distance already represent them.
    No scaler, encoder, statistic or feature selection is fitted here.
    """
    require_columns(orders, (*NUMERIC_FEATURES, *NOMINAL_FEATURES, "segment"))
    if orders.empty:
        raise ValueError("Model input must not be empty")
    if not orders["segment"].isin(SEGMENT_VALUES).all():
        raise ValueError("segment must be a known B1 label: 0, 1 or 2")
    matrix = orders[[*NUMERIC_FEATURES, *NOMINAL_FEATURES]].apply(
        pd.to_numeric, errors="raise"
    )
    if not np.isfinite(matrix.to_numpy(dtype=float)).all():
        raise ValueError("Model features must contain only finite numeric values")
    for name, categories in NOMINAL_CATEGORIES.items():
        columns = [f"{name}_{category}" for category in categories]
        indicators = matrix[columns]
        if (
            not indicators.isin((0, 1)).all().all()
            or not indicators.sum(axis=1).eq(1).all()
        ):
            raise ValueError(f"{name} must have exactly one active one-hot column")
    for label in SEGMENT_VALUES:
        matrix[f"segment_{label}"] = orders["segment"].eq(label).astype(int)
    return matrix.loc[:, list(MODEL_FEATURES)].astype(float)


def _validate_split_input(orders: pd.DataFrame) -> None:
    require_columns(orders, ("order_id", "customer_id", "city_tier", TARGET))
    if orders.empty or orders["order_id"].isna().any():
        raise ValueError("Split requires nonempty orders with order_id values")
    if not orders["order_id"].is_unique:
        raise ValueError("order_id must be unique before splitting")
    if not orders[TARGET].isin((0, 1)).all() or orders[TARGET].nunique() != 2:
        raise ValueError("Split target must contain both binary classes 0 and 1")
    if orders[TARGET].value_counts().min() < 2:
        raise ValueError("Each target class needs at least two orders")


def split_orders(orders: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the prescribed fixed split, keeping IDs/group fields for audits.

    Pass orders_model.csv in its saved row order. All future B experiments
    must reuse these same memberships; this is an order-level split, so some
    customers can occur in both sets. No model or preprocessing is fitted.
    """
    _validate_split_input(orders)
    positions = np.arange(len(orders))
    train_positions, test_positions = train_test_split(
        positions,
        test_size=TEST_SIZE,
        stratify=orders[TARGET].to_numpy(),
        random_state=RANDOM_STATE,
    )
    return orders.iloc[train_positions].copy(), orders.iloc[test_positions].copy()


def split_summary(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Report actual class counts/rates for the supplied fixed split."""
    rows = []
    for name, frame in (("train", train), ("test", test)):
        require_columns(frame, (TARGET,))
        if frame.empty or not frame[TARGET].isin((0, 1)).all():
            raise ValueError("Summary requires nonempty binary target values")
        positives = int(frame[TARGET].sum())
        rows.append(
            {
                "split": name,
                "orders": len(frame),
                "no_refund": len(frame) - positives,
                "refund": positives,
                "refund_rate": positives / len(frame),
            }
        )
    return pd.DataFrame(rows)


def build_model_pipeline(estimator: BaseEstimator, *, scale: bool = True) -> Pipeline:
    """Construct an UNFITTED pipeline for a later student-run experiment.

    Call fit only on training inputs, or hand the entire pipeline to CV/search.
    Scaling then learns within each training fold. Trees can use scale=False.
    The input must be select_model_features output in MODEL_FEATURES order.
    """
    return Pipeline(
        [("scaler", StandardScaler() if scale else "passthrough"), ("model", estimator)]
    )


def save_split_contract(
    orders: pd.DataFrame,
    root: str | Path = PROJECT_ROOT,
) -> tuple[Path, Path]:
    """Explicitly persist split membership and ordered schema; never fit models.

    Refuse overwrites. A row-order-aware SHA-256 of the serialized input table plus
    the saved IDs makes later membership changes inspectable.
    """
    train, test = split_orders(orders)
    select_model_features(orders)
    manifest = pd.concat(
        [
            train[["order_id"]].assign(split="train"),
            test[["order_id"]].assign(split="test"),
        ],
        ignore_index=True,
    )
    source_digest = hashlib.sha256(
        orders.to_csv(index=False, lineterminator="\n").encode("utf-8")
    ).hexdigest()
    contract = {
        "source": "data/processed/orders_model.csv",
        "source_table_sha256": source_digest,
        "source_hash_format": "pandas CSV, index=False, LF, UTF-8; parsed-table hash",
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "stratify": TARGET,
        "segment_values": list(SEGMENT_VALUES),
        "features": list(MODEL_FEATURES),
        "dtype": "float64",
        "excluded": [
            "order_id",
            "customer_id",
            TARGET,
            "order_date",
            "city",
            *NOMINAL_CATEGORIES,
            "membership_level",
            "distance_band",
            "segment",
        ],
        "preprocessing": "Stateless fixed one-hot schema; scaler fitted only inside training/CV pipeline",
        "split_summary": split_summary(train, test).to_dict(orient="records"),
    }
    root = Path(root)
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    paths = (
        root / "data/processed/order_split.csv",
        root / "data/processed/model_feature_schema.json",
    )
    if any(path.exists() for path in paths):
        raise FileExistsError("B2 split/schema already exist; inspect before replacing")
    paths[0].parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(paths[0], index=False, encoding="utf-8")
    paths[1].write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")
    return paths


def load_fixed_split(
    orders: pd.DataFrame, root: str | Path = PROJECT_ROOT
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load B2 memberships and reject changed source, schema or split settings.

    The deterministic split is recomputed only to validate the saved manifest;
    returned rows follow the saved membership order. No estimator is fitted.
    """
    root = Path(root)
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    directory = root / "data/processed"
    contract = json.loads(
        (directory / "model_feature_schema.json").read_text(encoding="utf-8")
    )
    digest = hashlib.sha256(
        orders.to_csv(index=False, lineterminator="\n").encode("utf-8")
    ).hexdigest()
    if contract.get("source_table_sha256") != digest:
        raise ValueError("Order table differs from the saved B2 split source")
    if (
        contract.get("features") != list(MODEL_FEATURES)
        or contract.get("random_state") != RANDOM_STATE
        or contract.get("test_size") != TEST_SIZE
        or contract.get("stratify") != TARGET
    ):
        raise ValueError("Saved B2 feature schema or split settings disagree")
    manifest = pd.read_csv(directory / "order_split.csv", encoding="utf-8")
    require_columns(manifest, ("order_id", "split"))
    if (
        not manifest["order_id"].is_unique
        or len(manifest) != len(orders)
        or set(manifest["order_id"]) != set(orders["order_id"])
        or not manifest["split"].isin(("train", "test")).all()
    ):
        raise ValueError("Saved B2 manifest must cover each order exactly once")
    expected = split_orders(orders)
    for name, frame in zip(("train", "test"), expected):
        ids = manifest.loc[manifest["split"].eq(name), "order_id"].tolist()
        if ids != frame["order_id"].tolist():
            raise ValueError("Saved B2 membership differs from the prescribed split")
    return expected


def make_logistic_baseline() -> Pipeline:
    """Create an UNFITTED scaled L2 logistic baseline with fixed settings.

    scikit-learn 1.9 expresses pure L2 through l1_ratio=0.0; the deprecated
    penalty argument is intentionally omitted. No test-dependent tuning occurs.
    """
    estimator = LogisticRegression(
        C=1.0, l1_ratio=0.0, solver="lbfgs", max_iter=2000, random_state=RANDOM_STATE
    )
    return build_model_pipeline(estimator)


def _binary_target(values: pd.Series | np.ndarray) -> np.ndarray:
    target = np.asarray(values)
    if target.ndim != 1 or len(target) == 0 or not np.isin(target, (0, 1)).all():
        raise ValueError("Target must be a nonempty one-dimensional binary array")
    return target.astype(int)


def _validate_model_matrix(features: pd.DataFrame) -> None:
    if features.columns.tolist() != list(MODEL_FEATURES):
        raise ValueError("Model features must match the ordered B2 schema")
    if features.empty or not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError("Model features must be nonempty and finite")


def fit_logistic_baseline(features: pd.DataFrame, target: pd.Series) -> Pipeline:
    """TRAINING: student explicitly fits scaler and logistic model on train only.

    Pass only X_train/y_train obtained from the fixed B2 membership. Importing
    or constructing the pipeline never invokes this training function.
    """
    _validate_model_matrix(features)
    labels = _binary_target(target)
    if len(labels) != len(features) or set(labels) != {0, 1}:
        raise ValueError("Training inputs need matching lengths and both classes")
    if isinstance(target, pd.Series) and not features.index.equals(target.index):
        raise ValueError("Training feature and target row indexes must agree")
    model = make_logistic_baseline()
    model.fit(features, labels)
    return model


def binary_classification_metrics(
    target: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float | int]:
    """Measure binary predictions; ROC AUC always uses positive-class scores.

    Flags use probability >= threshold. Undefined precision/recall/F1 use zero.
    Both true classes are required because ROC AUC is otherwise undefined.
    """
    labels = _binary_target(target)
    scores = np.asarray(probabilities, dtype=float)
    if (
        scores.ndim != 1
        or len(scores) != len(labels)
        or not np.isfinite(scores).all()
        or ((scores < 0) | (scores > 1)).any()
    ):
        raise ValueError(
            "Probabilities must be finite values in [0, 1] matching target"
        )
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be finite and in [0, 1]")
    if set(labels) != {0, 1}:
        raise ValueError("ROC AUC requires both true target classes")
    predicted = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "accuracy": float(accuracy_score(labels, predicted)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, scores)),
    }


def positive_class_probabilities(model: Pipeline, features: pd.DataFrame) -> np.ndarray:
    """Score an already fitted pipeline, selecting class 1 by its actual label."""
    _validate_model_matrix(features)
    classes = list(model.classes_)
    if set(classes) != {0, 1}:
        raise ValueError("Expected a fitted binary classifier with classes 0 and 1")
    return model.predict_proba(features)[:, classes.index(1)]


def save_logistic_baseline(
    model: Pipeline,
    test_features: pd.DataFrame,
    test_target: pd.Series,
    root: str | Path = PROJECT_ROOT,
) -> Path:
    """Explicitly save the student's fitted intermediate baseline, without fitting.

    This is not model_v1/v2: those are selected by CV in later B tasks.
    Metrics are recomputed from this pipeline's predictions before saving.
    """
    probabilities = positive_class_probabilities(model, test_features)
    metrics = binary_classification_metrics(test_target, probabilities)
    root = Path(root)
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    path = root / "models/logistic_baseline.pkl"
    if path.exists():
        raise FileExistsError(
            "Intermediate logistic baseline already exists; inspect before replacing"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"pipeline": model, "features": list(MODEL_FEATURES), "test_metrics": metrics},
        path,
    )
    return path
