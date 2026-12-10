"""B9 tests reuse fitted artifacts in a temporary workspace; all fitting forbidden."""

import shutil

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src import predict
from src.data import PROJECT_ROOT
from src.train import (
    MODEL_FEATURES,
    positive_class_probabilities,
    select_model_features,
)


@pytest.fixture(scope="module", autouse=True)
def forbid_training():
    def forbidden(*args, **kwargs):
        raise AssertionError("B9 tests must never train models")

    with pytest.MonkeyPatch.context() as patch:
        for estimator in (
            KMeans,
            RandomForestClassifier,
            LogisticRegression,
            GridSearchCV,
            RandomizedSearchCV,
            StandardScaler,
            XGBClassifier,
        ):
            patch.setattr(estimator, "fit", forbidden)
        yield


@pytest.fixture(scope="module")
def exported(tmp_path_factory, forbid_training):
    root = tmp_path_factory.mktemp("b9")
    for name in (
        "models/baseline_comparison.pkl",
        "models/tuning_results.pkl",
        "data/processed/orders_model.csv",
        "data/processed/order_split.csv",
        "data/processed/model_feature_schema.json",
        "data/processed/customer_segments.csv",
    ):
        destination = root / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PROJECT_ROOT / name, destination)
    table = predict.save_model_versions(root)
    return root, table


@pytest.fixture
def inference(exported, monkeypatch):
    monkeypatch.setattr(predict, "PROJECT_ROOT", exported[0])
    predict.clear_prediction_cache()
    yield exported
    predict.clear_prediction_cache()


@pytest.fixture
def cleaned():
    return pd.read_csv(PROJECT_ROOT / "data/processed/orders_clean.csv")


def test_export_selection_registry_and_fitted_schema(exported):
    root, table = exported
    assert table.model.tolist() == ["logistic_regression", "xgboost"]
    np.testing.assert_allclose(table.roc_auc, [0.7901110654051831, 0.7927930892636774])
    np.testing.assert_allclose(table.f1, [0.34285714285714286, 0.3619047619047619])
    assert table.evaluation_threshold.eq(0.5).all()
    registry = (root / "models/model_registry.md").read_text()
    for version in ("v1", "v2"):
        bundle = joblib.load(root / f"models/model_{version}.pkl")
        assert tuple(bundle["features"]) == MODEL_FEATURES
        assert bundle["risk_threshold"] == 0.2
        assert f"model_{version}.pkl" in registry
    with pytest.raises(FileExistsError):
        predict.save_model_versions(root)


def test_model_loading_cache_versions_and_missing_files(
    inference, monkeypatch, tmp_path
):
    assert predict.load_model("v1") is predict.load_model("v1")
    assert predict.load_model("v2") is predict.load_model("v2")
    for version in ("v3", "", None, []):
        with pytest.raises(ValueError, match="version"):
            predict.load_model(version)
    predict.clear_prediction_cache()
    monkeypatch.setattr(predict, "PROJECT_ROOT", tmp_path)
    with pytest.raises(FileNotFoundError, match="export"):
        predict.load_model("v2")


def test_single_batch_parity_order_threshold_and_csv(inference, cleaned, tmp_path):
    # Varied, fixed rows spread through the complete cleaned table, both groups.
    rows = cleaned.iloc[np.linspace(0, len(cleaned) - 1, 20, dtype=int)].copy()
    assert rows.city_tier.nunique() == 2
    source, destination = tmp_path / "input.csv", tmp_path / "output.csv"
    rows.to_csv(source, index=False)
    batch = predict.predict_batch(source, destination)
    singles = np.array([predict.predict_one(row) for row in rows.to_dict("records")])
    np.testing.assert_allclose(batch.risk_probability, singles, atol=1e-9, rtol=0)
    np.testing.assert_allclose(
        pd.read_csv(destination).risk_probability, singles, atol=1e-6, rtol=0
    )
    assert batch.order_id.tolist() == rows.order_id.tolist()
    np.testing.assert_array_equal(batch.flag, singles >= predict.RISK_THRESHOLD)
    # Check parity against the exact saved training-feature rows, not only each other.
    original = pd.read_csv(PROJECT_ROOT / "data/processed/orders_model.csv")
    expected_rows = original.set_index("order_id").loc[rows.order_id].reset_index()
    expected = positive_class_probabilities(
        predict.load_model("v2"), select_model_features(expected_rows)
    )
    np.testing.assert_allclose(singles, expected, atol=1e-9, rtol=0)
    with pytest.raises(FileExistsError):
        predict.predict_batch(source, destination)
    with pytest.raises(FileExistsError):
        predict.predict_batch(source, source)


def test_target_and_supplied_derived_fields_cannot_affect_prediction(
    inference, cleaned
):
    row = cleaned.iloc[0].to_dict()
    first = predict.predict_one(row)
    row.update(refund_requested="ignored", delay_min=-999999, segment=99)
    assert predict.predict_one(row) == first
    row.pop("refund_requested")
    assert predict.predict_one(row) == first


@pytest.mark.parametrize(
    "field,value",
    [
        ("customer_id", "unknown"),
        ("city_tier", "Other"),
        ("order_date", "bad"),
        ("order_hour", 24),
        ("items_count", 0),
        ("order_value_inr", np.nan),
        ("restaurant_rating", "4.1"),
        ("order_hour", True),
        ("is_high_value_order", "False"),
        ("customer_age", 31.5),
    ],
)
def test_invalid_fields_rejected(inference, cleaned, field, value):
    row = cleaned.iloc[0].to_dict()
    row[field] = value
    with pytest.raises(ValueError):
        predict.predict_one(row)


def test_missing_fields_and_invalid_record(inference, cleaned):
    row = cleaned.iloc[0].to_dict()
    del row["customer_id"]
    with pytest.raises(ValueError, match="Missing required"):
        predict.predict_one(row)
    with pytest.raises(ValueError, match="mapping"):
        predict.predict_one([])


def test_empty_csv_and_invalid_schema(inference, cleaned, tmp_path):
    source = tmp_path / "empty.csv"
    cleaned.iloc[:0].to_csv(source, index=False)
    with pytest.raises(ValueError, match="At least one"):
        predict.predict_batch(source, tmp_path / "out.csv")
    root = inference[0]
    path = root / "models/model_v2.pkl"
    original = path.read_bytes()
    bundle = joblib.load(path)
    bundle["features"] = list(reversed(MODEL_FEATURES))
    try:
        joblib.dump(bundle, path)
        predict.clear_prediction_cache()
        with pytest.raises(ValueError, match="schema"):
            predict.load_model("v2")
    finally:
        path.write_bytes(original)
        predict.clear_prediction_cache()
