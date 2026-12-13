"""B2 fixed holdout, feature schema and unfitted pipeline contracts."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from src.data import read_orders
from src.train import (
    MODEL_FEATURES,
    TARGET,
    build_model_pipeline,
    save_split_contract,
    select_model_features,
    split_orders,
    split_summary,
)


@pytest.fixture(autouse=True)
def forbid_fitting(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError(
            "Model/preprocessor fitting is disabled in verification tests"
        )

    monkeypatch.setattr(StandardScaler, "fit", forbidden)
    monkeypatch.setattr(KMeans, "fit", forbidden)


@pytest.fixture
def orders():
    return read_orders("data/processed/orders_model.csv")


def test_split_membership_matches_prescribed_sklearn_split(orders):
    from sklearn.model_selection import train_test_split

    original = orders.copy(deep=True)
    train, test = split_orders(orders)
    expected_train, expected_test = train_test_split(
        orders, test_size=0.2, random_state=42, stratify=orders[TARGET]
    )
    pd.testing.assert_frame_equal(train, expected_train)
    pd.testing.assert_frame_equal(test, expected_test)
    pd.testing.assert_frame_equal(orders, original)
    assert set(train.order_id).isdisjoint(test.order_id)
    assert set(train.order_id) | set(test.order_id) == set(orders.order_id)
    assert (len(train), len(test)) == (3200, 800)
    pd.testing.assert_frame_equal(split_orders(orders)[0], train)
    assert "city_tier" in test and "customer_id" in test


def test_actual_class_counts_and_rates(orders):
    summary = split_summary(*split_orders(orders))
    assert summary.no_refund.tolist() == [2858, 715]
    assert summary.refund.tolist() == [342, 85]
    np.testing.assert_allclose(summary.refund_rate, [342 / 3200, 85 / 800])


def test_target_free_single_row_and_batch_have_identical_feature_schema(orders):
    original = orders.copy(deep=True)
    batch = select_model_features(orders)
    assert batch.shape == (4000, 36)
    assert batch.columns.tolist() == list(MODEL_FEATURES)
    assert np.isfinite(batch.to_numpy()).all()
    assert all(dtype == np.dtype("float64") for dtype in batch.dtypes)
    assert not {
        "order_id",
        "customer_id",
        TARGET,
        "order_date",
        "distance_band",
        "segment",
    } & set(batch.columns)
    for position in (0, 42, 2000):
        single = select_model_features(orders.iloc[[position]].drop(columns=TARGET))
        pd.testing.assert_frame_equal(single, batch.iloc[[position]])
    pd.testing.assert_frame_equal(orders, original)
    assert batch[["segment_0", "segment_1", "segment_2"]].sum(axis=1).eq(1).all()


@pytest.mark.parametrize("label", [np.nan, -1, 3, "new"])
def test_unknown_segment_rejected(orders, label):
    sample = orders.head(1).copy()
    sample["segment"] = label
    with pytest.raises(ValueError, match="segment"):
        select_model_features(sample)


def test_missing_nonfinite_and_invalid_one_hot_inputs_rejected(orders):
    with pytest.raises(ValueError, match="Missing"):
        select_model_features(orders.drop(columns="delay_ratio"))
    with pytest.raises(ValueError, match="finite"):
        select_model_features(orders.assign(delay_ratio=np.inf))
    with pytest.raises(ValueError, match="one-hot"):
        select_model_features(
            orders.assign(city_tier_Metro=0, **{"city_tier_Tier-2": 0})
        )


def test_duplicate_and_nonbinary_split_inputs_rejected(orders):
    for invalid in (
        orders.iloc[:0],
        pd.concat([orders, orders.iloc[:1]]),
        orders.assign(refund_requested=0),
        orders.assign(refund_requested=2),
    ):
        with pytest.raises(ValueError):
            split_orders(invalid)


def test_unfitted_pipeline_factory():
    estimator = BaseEstimator()
    pipeline = build_model_pipeline(estimator)
    assert pipeline.named_steps["model"] is estimator
    assert isinstance(pipeline.named_steps["scaler"], StandardScaler)
    assert not hasattr(pipeline.named_steps["scaler"], "mean_")
    assert (
        build_model_pipeline(estimator, scale=False).named_steps["scaler"]
        == "passthrough"
    )


def test_export_manifest_schema_and_overwrite_guard(orders, tmp_path):
    manifest_path, schema_path = save_split_contract(orders, tmp_path)
    manifest = pd.read_csv(manifest_path)
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    train, test = split_orders(orders)
    assert manifest.order_id.is_unique
    assert (
        manifest.loc[manifest.split.eq("train"), "order_id"].tolist()
        == train.order_id.tolist()
    )
    assert (
        manifest.loc[manifest.split.eq("test"), "order_id"].tolist()
        == test.order_id.tolist()
    )
    assert schema["features"] == list(MODEL_FEATURES)
    assert schema["stratify"] == TARGET
    assert schema["random_state"] == 42
    assert schema["test_size"] == 0.2
    with pytest.raises(FileExistsError):
        save_split_contract(orders, tmp_path)
