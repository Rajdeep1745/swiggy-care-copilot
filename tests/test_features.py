"""Feature arithmetic, category schema, boundaries and invalid inputs."""

import numpy as np
import pandas as pd
import pytest

from src.data import clean_orders, read_orders
from src.features import NOMINAL_CATEGORIES, build_features


@pytest.fixture
def cleaned_orders():
    return clean_orders(read_orders("data/raw/orders.csv"))


def test_all_required_features_and_no_source_mutation(cleaned_orders):
    original = cleaned_orders.copy(deep=True)
    features = build_features(cleaned_orders)
    assert features.shape == (4000, 44)
    assert features.isna().sum().sum() == 0
    assert np.isfinite(features.select_dtypes(include="number").to_numpy()).all()
    assert features.order_id.tolist() == cleaned_orders.order_id.tolist()
    assert features.customer_id.tolist() == cleaned_orders.customer_id.tolist()
    assert (
        features.refund_requested.tolist() == cleaned_orders.refund_requested.tolist()
    )
    assert features.delay_min.lt(0).any()
    pd.testing.assert_frame_equal(cleaned_orders, original)
    for column, categories in NOMINAL_CATEGORIES.items():
        names = [f"{column}_{category}" for category in categories]
        assert features[names].sum(axis=1).eq(1).all()


def test_feature_arithmetic_and_calendar_have_hand_calculated_values(cleaned_orders):
    sample = cleaned_orders.head(3).copy()
    sample["order_date"] = ["2026-01-03", "2026-01-04", "2026-01-05"]
    sample["promised_eta_min"] = [30, 40, 25]
    sample["actual_delivery_min"] = [24, 70, 25]
    sample["items_count"] = [2, 3, 4]
    sample["order_value_inr"] = [100, 300, 500]
    result = build_features(sample)
    assert result.order_month.tolist() == [1, 1, 1]
    assert result.order_dayofweek.tolist() == [5, 6, 0]
    assert result.is_weekend.tolist() == [True, True, False]
    assert result.delay_min.tolist() == [-6, 30, 0]
    assert result.delay_ratio.tolist() == [-0.2, 0.75, 0.0]
    assert result.value_per_item.tolist() == [50.0, 100.0, 125.0]


def test_distance_bins_cover_boundaries_and_unseen_large_distances(cleaned_orders):
    sample = cleaned_orders.head(9).copy()
    sample["delivery_distance_km"] = [0, 2, 2.001, 5, 5.001, 8, 8.001, 14, 100]
    assert build_features(sample).distance_band.tolist() == [
        "0-2",
        "0-2",
        "2-5",
        "2-5",
        "5-8",
        "5-8",
        "8+",
        "8+",
        "8+",
    ]


def test_membership_order_is_semantic(cleaned_orders):
    sample = cleaned_orders.head(3).copy()
    sample["membership_level"] = ["Basic", "Silver", "Gold"]
    assert build_features(sample).membership_level_code.tolist() == [0, 1, 2]


def test_single_row_and_target_free_features_match_batch(cleaned_orders):
    sample = cleaned_orders.head(20)
    batch = build_features(sample)
    single_rows = pd.concat(
        [build_features(sample.iloc[[i]]) for i in range(len(sample))]
    )
    pd.testing.assert_frame_equal(batch, single_rows)
    without_target = build_features(sample.drop(columns="refund_requested"))
    pd.testing.assert_frame_equal(
        batch.drop(columns="refund_requested"), without_target
    )


def test_explicit_raw_and_clean_csv_dates_match_datetimes(cleaned_orders):
    sample = cleaned_orders.head(10)
    expected = build_features(sample)
    for date_format in ("%d-%m-%Y", "%Y-%m-%d"):
        serialized = sample.copy()
        serialized["order_date"] = serialized.order_date.dt.strftime(date_format)
        pd.testing.assert_frame_equal(build_features(serialized), expected)


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("promised_eta_min", 0),
        ("promised_eta_min", -1),
        ("items_count", 0),
        ("items_count", -2),
        ("delivery_distance_km", -0.1),
        ("delivery_distance_km", np.inf),
        ("actual_delivery_min", -1),
        ("order_value_inr", np.nan),
        ("order_value_inr", -1),
        ("membership_level", "Platinum"),
        ("city_tier", "Unknown"),
        ("cuisine_category", None),
        ("payment_mode", "Crypto"),
        ("weather", "Snow"),
        ("order_date", "01/02/2026"),
        ("order_date", None),
    ],
)
def test_invalid_feature_inputs_fail_clearly(cleaned_orders, column, value):
    sample = cleaned_orders.head(1).copy()
    sample[column] = value
    with pytest.raises(ValueError):
        build_features(sample)


def test_missing_feature_input_is_rejected(cleaned_orders):
    with pytest.raises(ValueError, match="Missing required columns"):
        build_features(cleaned_orders.drop(columns="items_count"))
