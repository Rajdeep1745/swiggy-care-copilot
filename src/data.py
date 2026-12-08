"""Load, audit and clean synthetic orders without modifying source data."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMPUTATION_COLUMNS = ("restaurant_rating", "customer_age")


def _read_csv(path: str | Path) -> pd.DataFrame:
    source = Path(path)
    if not source.is_absolute():
        source = PROJECT_ROOT / source
    return pd.read_csv(source, encoding="utf-8")


def read_orders(path: str | Path) -> pd.DataFrame:
    """Read orders; relative paths are resolved from the repository root."""
    return _read_csv(path)


def read_tickets(path: str | Path) -> pd.DataFrame:
    """Read tickets without preprocessing their text or changing the file."""
    return _read_csv(path)


def require_columns(df: pd.DataFrame, columns: tuple[str, ...]) -> None:
    """Raise a controlled error when a required input column is absent."""
    missing = sorted(set(columns) - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")


def audit_orders(df: pd.DataFrame) -> dict[str, Any]:
    """Return shape, dtype/missing maps, duplicate count and numeric describe."""
    numeric = df.select_dtypes(include="number")
    return {
        "shape": tuple(df.shape),
        "dtypes": {name: str(dtype) for name, dtype in df.dtypes.items()},
        "missing_counts": {name: int(count) for name, count in df.isna().sum().items()},
        "duplicate_count": int(df.duplicated().sum()),
        "numeric_describe": numeric.describe(),
    }


def cleaning_statistics(df: pd.DataFrame) -> dict[str, Any]:
    """Fit prescribed all-row cleaning statistics after exact deduplication.

    Persist this dictionary for later use; inference must not refit these
    statistics on a single order or on incoming requests.
    """
    require_columns(df, (*IMPUTATION_COLUMNS, "order_value_inr"))
    unique = df.drop_duplicates(keep="first")
    if unique.empty:
        raise ValueError("Cannot fit cleaning statistics on empty orders")

    medians = {}
    for column in IMPUTATION_COLUMNS:
        values = pd.to_numeric(unique[column], errors="raise")
        if not np.isfinite(values.dropna().to_numpy(dtype=float)).all():
            raise ValueError(f"{column} must contain finite numeric values")
        if values.notna().sum() == 0:
            raise ValueError(f"Cannot impute {column}: no observed values")
        medians[column] = float(values.median())

    values = pd.to_numeric(unique["order_value_inr"], errors="raise")
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError("order_value_inr must contain finite numeric values")
    q1, q3 = values.quantile([0.25, 0.75])
    iqr = float(q3 - q1)
    return {
        "fit_scope": "all exact-deduplicated orders (assignment simplification)",
        "rows": len(unique),
        "date_input_format": "%d-%m-%Y",
        "date_csv_format": "%Y-%m-%d",
        "imputation_medians": medians,
        "order_value_iqr": {
            "q1": float(q1),
            "q3": float(q3),
            "iqr": iqr,
            "lower_fence": float(q1 - 1.5 * iqr),
            "upper_fence": float(q3 + 1.5 * iqr),
            "rule": "strictly below lower_fence or above upper_fence",
        },
    }


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Deduplicate, parse DD-MM-YYYY, median-impute and flag IQR outliers.

    This is the prescribed offline cleaning step. It fits statistics across
    all unique orders; it is not a per-request inference transformation.
    """
    require_columns(
        df, ("order_id", "order_date", *IMPUTATION_COLUMNS, "order_value_inr")
    )
    result = df.drop_duplicates(keep="first").copy(deep=True)
    if result["order_id"].isna().any() or result["order_id"].duplicated().any():
        raise ValueError("Orders must have nonmissing, unique order_id values")

    statistics = cleaning_statistics(df)
    result["order_date"] = pd.to_datetime(
        result["order_date"], format="%d-%m-%Y", errors="raise"
    )
    for column, median in statistics["imputation_medians"].items():
        result[column] = pd.to_numeric(result[column], errors="raise").fillna(median)

    values = pd.to_numeric(result["order_value_inr"], errors="raise")
    fences = statistics["order_value_iqr"]
    result["is_high_value_order"] = (values < fences["lower_fence"]) | (
        values > fences["upper_fence"]
    )
    if result.isna().any().any():
        raise ValueError("Missing values remain outside the approved imputation fields")
    return result.reset_index(drop=True)
