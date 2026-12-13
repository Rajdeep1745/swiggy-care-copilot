"""B3 metric arithmetic and explicit training boundaries; no estimator fitting."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src import train
from src.data import read_orders


@pytest.fixture(autouse=True)
def forbid_fitting(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError(
            "Real model/scaler fitting is disabled in verification tests"
        )

    monkeypatch.setattr(StandardScaler, "fit", forbidden)
    monkeypatch.setattr(LogisticRegression, "fit", forbidden)


@pytest.fixture
def orders():
    return read_orders("data/processed/orders_model.csv")


def test_load_fixed_manifest_and_preserve_source(orders):
    original = orders.copy(deep=True)
    saved_train, saved_test = train.load_fixed_split(orders)
    expected_train, expected_test = train.split_orders(orders)
    pd.testing.assert_frame_equal(saved_train, expected_train)
    pd.testing.assert_frame_equal(saved_test, expected_test)
    pd.testing.assert_frame_equal(orders, original)


def test_changed_source_schema_and_membership_are_rejected(orders, tmp_path):
    manifest_path, schema_path = train.save_split_contract(orders, tmp_path)
    with pytest.raises(ValueError, match="source"):
        train.load_fixed_split(orders.iloc[::-1], tmp_path)
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    original = schema_path.read_text(encoding="utf-8")
    schema["features"] = schema["features"][::-1]
    schema_path.write_text(json.dumps(schema), encoding="utf-8")
    with pytest.raises(ValueError, match="schema"):
        train.load_fixed_split(orders, tmp_path)
    schema_path.write_text(original, encoding="utf-8")
    manifest = pd.read_csv(manifest_path)
    manifest.loc[0, "split"] = "test"
    manifest.to_csv(manifest_path, index=False)
    with pytest.raises(ValueError, match="membership"):
        train.load_fixed_split(orders, tmp_path)


def test_no_refund_baseline_actual_holdout_accuracy(orders):
    _, test = train.load_fixed_split(orders)
    metrics = train.binary_classification_metrics(
        test[train.TARGET], np.zeros(len(test))
    )
    assert metrics["accuracy"] == pytest.approx(715 / 800)
    assert (metrics["tn"], metrics["fp"], metrics["fn"], metrics["tp"]) == (
        715,
        0,
        85,
        0,
    )
    assert metrics["precision"] == metrics["recall"] == metrics["f1"] == 0
    assert metrics["roc_auc"] == 0.5


def test_metrics_match_hand_calculated_values_and_use_scores_for_auc():
    metrics = train.binary_classification_metrics(
        np.array([0, 1, 0, 1]), np.array([0.1, 0.8, 0.6, 0.2])
    )
    assert (metrics["tn"], metrics["fp"], metrics["fn"], metrics["tp"]) == (1, 1, 1, 1)
    assert metrics["precision"] == metrics["recall"] == metrics["f1"] == 0.5
    assert metrics["accuracy"] == 0.5
    assert metrics["roc_auc"] == 0.75


def test_probability_exactly_at_threshold_is_positive():
    metrics = train.binary_classification_metrics(
        np.array([0, 1]), np.array([0.1, 0.5])
    )
    assert metrics["tp"] == 1 and metrics["fn"] == 0


@pytest.mark.parametrize(
    "labels,scores",
    [
        ([], []),
        ([0, 2], [0.1, 0.2]),
        ([0, 1], [0.1]),
        ([0, 1], [0.1, np.nan]),
        ([0, 1], [0.1, np.inf]),
        ([0, 1], [-0.1, 0.9]),
        ([0, 1], [0.1, 1.1]),
        ([0, 0], [0.1, 0.2]),
        ([0, 1], [[0.1], [0.9]]),
    ],
)
def test_invalid_metric_inputs_rejected(labels, scores):
    with pytest.raises(ValueError):
        train.binary_classification_metrics(np.asarray(labels), np.asarray(scores))


@pytest.mark.parametrize("threshold", [-0.1, 1.1, np.nan, np.inf])
def test_invalid_threshold_rejected(threshold):
    with pytest.raises(ValueError, match="Threshold"):
        train.binary_classification_metrics(
            np.array([0, 1]), np.array([0.1, 0.9]), threshold
        )


def test_logistic_settings_and_unfitted_scaler():
    pipeline = train.make_logistic_baseline()
    scaler = pipeline.named_steps["scaler"]
    estimator = pipeline.named_steps["model"]
    assert not hasattr(scaler, "mean_") and not hasattr(estimator, "coef_")
    assert estimator.C == 1.0 and estimator.l1_ratio == 0.0
    assert estimator.solver == "lbfgs" and estimator.max_iter == 2000
    assert estimator.random_state == 42


def test_training_wrapper_is_explicit_and_rejects_misaligned_labels(
    orders, monkeypatch
):
    training, _ = train.load_fixed_split(orders)
    features = train.select_model_features(training)
    target = training[train.TARGET]
    seen = []

    def fake_pipeline_fit(self, matrix, labels):
        seen.append((matrix, labels))
        return self

    monkeypatch.setattr(train.Pipeline, "fit", fake_pipeline_fit)
    train.fit_logistic_baseline(features, target)
    assert len(seen) == 1 and seen[0][0] is features
    np.testing.assert_array_equal(seen[0][1], target.to_numpy())
    with pytest.raises(ValueError, match="indexes"):
        train.fit_logistic_baseline(features, target.iloc[::-1])
    assert len(seen) == 1


def test_positive_probability_uses_class_label_and_export_does_not_fit(
    orders, tmp_path, monkeypatch
):
    features = train.select_model_features(orders.iloc[:2])
    target = pd.Series([0, 1], index=features.index)

    class PredictOnly:
        classes_ = np.array([1, 0])

        def predict_proba(self, matrix):
            return np.array([[0.2, 0.8], [0.8, 0.2]])

    model = PredictOnly()
    np.testing.assert_array_equal(
        train.positive_class_probabilities(model, features), [0.2, 0.8]
    )
    saved = []

    def fake_dump(bundle, path):
        saved.append(bundle)
        path.write_text("temporary stand-in", encoding="utf-8")

    monkeypatch.setattr(train.joblib, "dump", fake_dump)
    path = train.save_logistic_baseline(model, features, target, tmp_path)
    assert path.name == "logistic_baseline.pkl"
    assert saved[0]["pipeline"] is model
    assert saved[0]["test_metrics"]["f1"] == 1.0
    with pytest.raises(FileExistsError):
        train.save_logistic_baseline(model, features, target, tmp_path)
