"""Customer segmentation helpers. Fitting occurs only on explicit calls."""

from numbers import Integral
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import PROJECT_ROOT, require_columns

CUSTOMER_FEATURES = (
    "orders_last_90d",
    "avg_order_value_inr",
    "customer_tenure_days",
)
K_VALUES = (2, 3, 4, 5, 6)
RANDOM_STATE = 42
N_INIT = 10


def build_customer_table(orders: pd.DataFrame) -> pd.DataFrame:
    """Validate historical attributes, then retain one row per customer.

    Do not average inconsistent histories: that would hide an input error.
    Sorting IDs gives repeated runs the same customer order.
    """
    require_columns(orders, ("customer_id", *CUSTOMER_FEATURES))
    if orders.empty:
        raise ValueError("Customer input must not be empty")
    ids = orders["customer_id"]
    if not ids.map(lambda value: isinstance(value, str) and bool(value.strip())).all():
        raise ValueError("customer_id must contain nonempty strings")
    result = orders[["customer_id", *CUSTOMER_FEATURES]].copy()
    for column in CUSTOMER_FEATURES:
        values = pd.to_numeric(result[column], errors="raise")
        if not np.isfinite(values.to_numpy(dtype=float)).all() or values.lt(0).any():
            raise ValueError(f"{column} must contain finite nonnegative values")
        result[column] = values
    counts = result.groupby("customer_id")[list(CUSTOMER_FEATURES)].nunique()
    if counts.gt(1).any().any():
        raise ValueError("Historical attributes must be consistent per customer_id")
    return (
        result.drop_duplicates("customer_id")
        .sort_values("customer_id")
        .reset_index(drop=True)
    )


def _customer_matrix(customers: pd.DataFrame) -> pd.DataFrame:
    validated = build_customer_table(customers)
    if len(validated) != len(customers):
        raise ValueError("Expected exactly one row per customer_id")
    # Keep caller order so labels align with the supplied customer table.
    return customers[list(CUSTOMER_FEATURES)].astype(float)


def evaluate_k_values(customers: pd.DataFrame) -> pd.DataFrame:
    """TRAINING: fit a scaler and five K-Means candidates; return real scores.

    Full-customer fitting is prescribed by the brief. The refund target and
    identifiers never enter the matrix. No K is selected automatically.
    """
    matrix = _customer_matrix(customers)
    if len(matrix) <= max(K_VALUES):
        raise ValueError("K=2..6 silhouette evaluation requires at least 7 customers")
    scaled = StandardScaler().fit_transform(matrix)
    if np.unique(scaled, axis=0).shape[0] < max(K_VALUES):
        raise ValueError("K=2..6 requires at least 6 distinct customer profiles")
    rows = []
    for k in K_VALUES:
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=N_INIT)
        labels = model.fit_predict(scaled)
        rows.append(
            {
                "k": k,
                "inertia": float(model.inertia_),
                "silhouette": float(silhouette_score(scaled, labels)),
            }
        )
    return pd.DataFrame(rows)


def fit_segmenter(customers: pd.DataFrame, k: int) -> tuple[Pipeline, pd.DataFrame]:
    """TRAINING: fit the final scaler/K-Means and return pipeline and mapping."""
    if isinstance(k, bool) or not isinstance(k, Integral) or k not in K_VALUES:
        raise ValueError("k must be an integer from 2 to 6")
    matrix = _customer_matrix(customers)
    if len(matrix) <= k or len(matrix.drop_duplicates()) < k:
        raise ValueError("Not enough distinct customer profiles for the chosen k")
    segmenter = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("kmeans", KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=N_INIT)),
        ]
    )
    labels = segmenter.fit_predict(matrix)
    mapping = customers[["customer_id"]].copy()
    mapping["segment"] = labels.astype(int)
    return segmenter, mapping.reset_index(drop=True)


def _validate_mapping(mapping: pd.DataFrame) -> None:
    require_columns(mapping, ("customer_id", "segment"))
    if mapping.empty or mapping[["customer_id", "segment"]].isna().any().any():
        raise ValueError("Segment mapping must be nonempty with no missing values")
    if mapping["customer_id"].duplicated().any():
        raise ValueError("Segment mapping must have unique customer_id values")
    if (
        not mapping["customer_id"]
        .map(lambda value: isinstance(value, str) and bool(value.strip()))
        .all()
    ):
        raise ValueError("Mapping customer_id must contain nonempty strings")
    if (
        not mapping["segment"]
        .map(
            lambda value: isinstance(value, Integral)
            and not isinstance(value, bool)
            and value >= 0
        )
        .all()
    ):
        raise ValueError("segment must contain nonnegative integer labels")


def attach_segments(orders: pd.DataFrame, mapping: pd.DataFrame) -> pd.DataFrame:
    """Return orders joined many-to-one, preserving row order and index.

    Known IDs use the saved mapping; unknown customers raise a controlled
    error. This function never predicts or fits a cluster for an unseen ID.
    """
    require_columns(orders, ("customer_id",))
    _validate_mapping(mapping)
    if "segment" in orders.columns:
        raise ValueError("Orders already contain a segment column")
    if orders["customer_id"].isna().any():
        raise ValueError("Order customer_id must not be missing")
    unknown = ~orders["customer_id"].isin(mapping["customer_id"])
    if unknown.any():
        raise ValueError("Unknown customer_id: no saved segment mapping")
    joined = orders.merge(
        mapping[["customer_id", "segment"]],
        on="customer_id",
        how="left",
        sort=False,
        validate="many_to_one",
    )
    joined.index = orders.index.copy()
    return joined


def segment_profiles(orders: pd.DataFrame, mapping: pd.DataFrame) -> pd.DataFrame:
    """Return customer-weighted means and separately order-weighted refunds."""
    _validate_mapping(mapping)
    require_columns(orders, ("refund_requested",))
    if not orders["refund_requested"].isin((0, 1)).all():
        raise ValueError("refund_requested must contain only 0 or 1")
    customers = build_customer_table(orders)
    if set(customers.customer_id) != set(mapping.customer_id):
        raise ValueError("Profile mapping must cover exactly the observed customers")
    customer_segments = attach_segments(customers, mapping)
    order_segments = attach_segments(orders, mapping)
    grouped = customer_segments.groupby("segment", sort=True)
    means = grouped[list(CUSTOMER_FEATURES)].mean()
    means.insert(0, "customer_count", grouped.size())
    rates = order_segments.groupby("segment")["refund_requested"].agg(
        order_count="size", refund_rate="mean"
    )
    return means.join(rates).reset_index()


def save_segmentation(
    orders: pd.DataFrame,
    mapping: pd.DataFrame,
    segmenter: Pipeline,
    root: str | Path = PROJECT_ROOT,
) -> tuple[Path, Path, Path]:
    """Explicitly export three new B1 artifacts; refuse existing destinations.

    No fitting occurs here. Only save a pipeline fitted by the student.
    """
    _validate_mapping(mapping)
    customers = build_customer_table(orders)
    if set(customers.customer_id) != set(mapping.customer_id):
        raise ValueError("Export mapping must cover exactly the observed customers")
    joined = attach_segments(orders, mapping)
    predicted = segmenter.predict(_customer_matrix(customers))
    expected = attach_segments(customers, mapping)["segment"].to_numpy()
    if not np.array_equal(predicted, expected):
        raise ValueError("Fitted pipeline and segment mapping disagree")
    root = Path(root)
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    paths = (
        root / "data/processed/orders_model.csv",
        root / "data/processed/customer_segments.csv",
        root / "models/segmenter.pkl",
    )
    if any(path.exists() for path in paths):
        raise FileExistsError(
            "B1 artifacts already exist; inspect them before replacing"
        )
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
    joined.to_csv(paths[0], index=False, encoding="utf-8")
    mapping[["customer_id", "segment"]].to_csv(paths[1], index=False, encoding="utf-8")
    joblib.dump(segmenter, paths[2])
    return paths
