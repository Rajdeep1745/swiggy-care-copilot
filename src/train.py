"""Part B split and model input contracts; importing this module fits nothing."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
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
