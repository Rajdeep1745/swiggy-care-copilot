"""B1 data contracts and orchestration without performing model training."""

import numpy as np
import pandas as pd
import pytest

from src import segments
from src.data import read_orders


@pytest.fixture(autouse=True)
def forbid_model_training(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Training is reserved for the student's manual run")

    monkeypatch.setattr(segments.StandardScaler, "fit", forbidden)
    monkeypatch.setattr(segments.KMeans, "fit", forbidden)


@pytest.fixture
def orders():
    return pd.DataFrame(
        {
            "customer_id": ["C2", "C1", "C1"],
            "orders_last_90d": [2, 10, 10],
            "avg_order_value_inr": [300, 600, 600],
            "customer_tenure_days": [20, 500, 500],
            "refund_requested": [0, 1, 0],
        },
        index=[9, 4, 4],
    )


@pytest.fixture
def mapping():
    return pd.DataFrame({"customer_id": ["C1", "C2"], "segment": [0, 0]})


def test_customer_table_deduplicates_sorts_and_does_not_mutate(orders):
    original = orders.copy(deep=True)
    customers = segments.build_customer_table(orders)
    assert customers.customer_id.tolist() == ["C1", "C2"]
    assert customers.columns.tolist() == ["customer_id", *segments.CUSTOMER_FEATURES]
    pd.testing.assert_frame_equal(orders, original)


@pytest.mark.parametrize("value", [np.nan, np.inf, -1, "bad"])
def test_invalid_customer_attributes_rejected(orders, value):
    orders["avg_order_value_inr"] = orders.avg_order_value_inr.astype(object)
    orders.iloc[0, orders.columns.get_loc("avg_order_value_inr")] = value
    with pytest.raises((ValueError, TypeError)):
        segments.build_customer_table(orders)


def test_inconsistent_history_rejected(orders):
    orders.iloc[2, orders.columns.get_loc("orders_last_90d")] = 11
    with pytest.raises(ValueError, match="consistent"):
        segments.build_customer_table(orders)


def test_empty_missing_or_invalid_id_rejected(orders):
    for invalid in (orders.iloc[:0], orders.drop(columns="orders_last_90d")):
        with pytest.raises(ValueError):
            segments.build_customer_table(invalid)
    orders.iloc[0, 0] = " "
    with pytest.raises(ValueError, match="nonempty"):
        segments.build_customer_table(orders)


def test_join_preserves_order_index_and_inputs(orders, mapping):
    original = orders.copy(deep=True)
    joined = segments.attach_segments(orders, mapping)
    pd.testing.assert_frame_equal(joined.drop(columns="segment"), original)
    pd.testing.assert_frame_equal(orders, original)
    assert joined.segment.tolist() == [0, 0, 0]


def test_unknown_customer_and_duplicate_mapping_rejected(orders, mapping):
    with pytest.raises(ValueError, match="Unknown"):
        segments.attach_segments(orders, mapping.iloc[:1])
    with pytest.raises(ValueError, match="unique"):
        segments.attach_segments(orders, pd.concat([mapping, mapping.iloc[:1]]))
    with pytest.raises(ValueError, match="already"):
        segments.attach_segments(orders.assign(segment=0), mapping)


@pytest.mark.parametrize("label", [None, -1, 0.5, "0", True])
def test_invalid_segment_label_rejected(orders, mapping, label):
    mapping["segment"] = label
    with pytest.raises(ValueError):
        segments.attach_segments(orders, mapping)


def test_profile_uses_customer_means_and_order_refund_rate(orders, mapping):
    row = segments.segment_profiles(orders, mapping).iloc[0]
    assert row.customer_count == 2
    assert row.orders_last_90d == 6
    assert row.avg_order_value_inr == 450
    assert row.customer_tenure_days == 260
    assert row.order_count == 3
    assert row.refund_rate == pytest.approx(1 / 3)


def test_evaluation_settings_without_fitting(monkeypatch):
    customers = pd.DataFrame(
        {
            "customer_id": [f"C{i}" for i in range(7)],
            **{name: np.arange(7) for name in segments.CUSTOMER_FEATURES},
        }
    )
    seen = []

    class ScalerDouble:
        def fit_transform(self, matrix):
            assert matrix.columns.tolist() == list(segments.CUSTOMER_FEATURES)
            return matrix.to_numpy()

    class KMeansDouble:
        def __init__(self, **kwargs):
            seen.append(kwargs)
            self.k = kwargs["n_clusters"]
            self.inertia_ = 1.0

        def fit_predict(self, matrix):
            return np.arange(len(matrix)) % self.k

    monkeypatch.setattr(segments, "StandardScaler", ScalerDouble)
    monkeypatch.setattr(segments, "KMeans", KMeansDouble)
    monkeypatch.setattr(segments, "silhouette_score", lambda matrix, labels: 0.25)
    scores = segments.evaluate_k_values(customers)
    assert scores.k.tolist() == [2, 3, 4, 5, 6]
    assert scores.silhouette.eq(0.25).all()
    assert all(call["random_state"] == 42 and call["n_init"] == 10 for call in seen)


def test_fit_rejects_invalid_k_before_training(orders):
    customers = segments.build_customer_table(orders)
    for k in (True, 1, 7, 3.5, "3"):
        with pytest.raises(ValueError, match="integer"):
            segments.fit_segmenter(customers, k)


def test_export_prediction_parity_and_overwrite_guard(orders, mapping, tmp_path):
    class PredictOnly:
        def predict(self, matrix):
            return np.zeros(len(matrix), dtype=int)

    # Intercept serialization of the local test double; no estimator is fitted.
    from unittest.mock import patch

    with patch.object(segments.joblib, "dump") as dump:
        paths = segments.save_segmentation(orders, mapping, PredictOnly(), tmp_path)
        dump.assert_called_once()
        assert pd.read_csv(paths[0]).segment.tolist() == [0, 0, 0]
        assert pd.read_csv(paths[1]).customer_id.tolist() == ["C1", "C2"]
        with pytest.raises(FileExistsError):
            segments.save_segmentation(orders, mapping, PredictOnly(), tmp_path)


def test_canonical_customer_preparation_without_training():
    orders = read_orders("data/processed/orders_features.csv")
    customers = segments.build_customer_table(orders)
    assert customers.shape == (1048, 4)
    assert len(orders) == 4000
    assert customers.customer_id.is_unique


def test_final_pipeline_configuration_without_fitting(orders, monkeypatch):
    customers = segments.build_customer_table(orders)
    # Add another distinct customer so a two-cluster fit is a valid request.
    customers = pd.concat(
        [customers, customers.iloc[[0]].assign(customer_id="C3", orders_last_90d=20)],
        ignore_index=True,
    )
    seen = []

    def pipeline_double(self, matrix):
        seen.append(matrix.copy())
        return np.array([1, 0, 1])

    monkeypatch.setattr(segments.Pipeline, "fit_predict", pipeline_double)
    pipeline, mapping = segments.fit_segmenter(customers, 2)
    assert isinstance(pipeline.named_steps["scaler"], segments.StandardScaler)
    assert pipeline.named_steps["kmeans"].n_clusters == 2
    assert pipeline.named_steps["kmeans"].random_state == 42
    assert pipeline.named_steps["kmeans"].n_init == 10
    assert mapping.customer_id.tolist() == customers.customer_id.tolist()
    assert mapping.segment.tolist() == [1, 0, 1]
    assert seen[0].columns.tolist() == list(segments.CUSTOMER_FEATURES)
