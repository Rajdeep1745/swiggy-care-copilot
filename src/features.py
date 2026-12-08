"""Shared deterministic, unscaled feature engineering for orders."""

import numpy as np
import pandas as pd

from src.data import require_columns

MEMBERSHIP_CODES = {"Basic": 0, "Silver": 1, "Gold": 2}
DISTANCE_EDGES = (0.0, 2.0, 5.0, 8.0, np.inf)
DISTANCE_LABELS = ("0-2", "2-5", "5-8", "8+")
NOMINAL_CATEGORIES = {
    "city_tier": ("Metro", "Tier-2"),
    "cuisine_category": (
        "North Indian",
        "South Indian",
        "Biryani",
        "Fast Food",
        "Desserts",
        "Chinese",
    ),
    "payment_mode": ("UPI", "Card", "Cash on Delivery", "Wallet"),
    "weather": ("Clear", "Rain"),
}


def _parse_dates(values: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(values):
        dates = values.copy()
    else:
        strings = values.astype("string")
        if strings.str.fullmatch(r"\d{2}-\d{2}-\d{4}").all():
            date_format = "%d-%m-%Y"
        elif strings.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
            date_format = "%Y-%m-%d"
        else:
            raise ValueError(
                "order_date must use DD-MM-YYYY or YYYY-MM-DD consistently"
            )
        dates = pd.to_datetime(strings, format=date_format, errors="raise")
    if dates.isna().any():
        raise ValueError("order_date must not be missing")
    return dates


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a new feature table with fixed one-hot columns and no fitting.

    IDs, raw categories, and an optional target are retained for joins/audits.
    Modelling must explicitly select numeric features and exclude IDs/target.
    Dates may be datetimes or explicit raw/clean CSV date strings.
    """
    require_columns(
        df,
        (
            "order_date",
            "promised_eta_min",
            "actual_delivery_min",
            "items_count",
            "order_value_inr",
            "delivery_distance_km",
            "membership_level",
            *NOMINAL_CATEGORIES,
        ),
    )
    result = df.copy(deep=True)
    dates = _parse_dates(result["order_date"])
    result["order_date"] = dates

    for column in (
        "promised_eta_min",
        "actual_delivery_min",
        "items_count",
        "order_value_inr",
        "delivery_distance_km",
    ):
        values = pd.to_numeric(result[column], errors="raise")
        if not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(f"{column} must contain finite numeric values")
        minimum_is_positive = column in ("promised_eta_min", "items_count")
        invalid = values.le(0) if minimum_is_positive else values.lt(0)
        if invalid.any():
            bound = "positive" if minimum_is_positive else "nonnegative"
            raise ValueError(f"{column} must be {bound}")
        result[column] = values

    for column, categories in {
        "membership_level": tuple(MEMBERSHIP_CODES),
        **NOMINAL_CATEGORIES,
    }.items():
        if not result[column].isin(categories).all():
            raise ValueError(f"{column} contains missing or unsupported categories")

    result["order_month"] = dates.dt.month
    result["order_dayofweek"] = dates.dt.day_of_week
    result["is_weekend"] = dates.dt.day_of_week.ge(5)
    result["delay_min"] = result["actual_delivery_min"] - result["promised_eta_min"]
    result["delay_ratio"] = result["delay_min"] / result["promised_eta_min"]
    result["value_per_item"] = result["order_value_inr"] / result["items_count"]
    result["distance_band"] = pd.cut(
        result["delivery_distance_km"],
        bins=DISTANCE_EDGES,
        labels=DISTANCE_LABELS,
        right=True,
        include_lowest=True,
    )
    result["membership_level_code"] = (
        result["membership_level"].map(MEMBERSHIP_CODES).astype("int8")
    )

    categories = result[list(NOMINAL_CATEGORIES)].astype(
        {
            name: pd.CategoricalDtype(values)
            for name, values in NOMINAL_CATEGORIES.items()
        }
    )
    encoded = pd.get_dummies(categories, dtype=np.int8)
    return pd.concat([result, encoded], axis=1)
