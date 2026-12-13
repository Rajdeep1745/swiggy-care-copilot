"""B4 ensemble/CV contracts using test doubles; no real model fitting."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src import train
from src.data import read_orders


@pytest.fixture(autouse=True)
def forbid_fitting(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Model/scaler fitting is disabled in verification tests")

    for estimator in (
        StandardScaler,
        LogisticRegression,
        train.RandomForestClassifier,
        XGBClassifier,
    ):
        monkeypatch.setattr(estimator, "fit", forbidden)


@pytest.fixture
def training_data():
    orders, _ = train.load_fixed_split(read_orders("data/processed/orders_model.csv"))
    return train.select_model_features(orders), orders[train.TARGET]


def test_factories_have_reproducible_cpu_settings_and_no_fitted_state():
    models = train.make_baseline_models()
    assert tuple(models) == train.BASELINE_NAMES
    assert not hasattr(models["logistic_regression"].named_steps["scaler"], "mean_")
    forest = models["random_forest"].named_steps["model"]
    boosted = models["xgboost"].named_steps["model"]
    assert forest.oob_score and forest.bootstrap
    assert (
        forest.n_estimators == 200 and forest.n_jobs == 1 and forest.random_state == 42
    )
    assert not hasattr(forest, "estimators_")
    settings = boosted.get_params()
    assert settings["device"] == "cpu" and settings["tree_method"] == "hist"
    assert settings["n_jobs"] == 1 and settings["random_state"] == 42
    assert settings["objective"] == "binary:logistic"
    assert settings["n_estimators"] == 200 and settings["max_depth"] == 3
    assert all(
        models[name].named_steps["scaler"] == "passthrough"
        for name in train.BASELINE_NAMES[1:]
    )


def test_cv_folds_are_stratified_disjoint_and_repeatable(training_data):
    features, target = training_data
    first = list(train.make_stratified_cv().split(features, target))
    second = list(train.make_stratified_cv().split(features, target))
    seen = []
    assert len(first) == 5
    for (fitting, validation), (fitting_again, validation_again) in zip(first, second):
        np.testing.assert_array_equal(fitting, fitting_again)
        np.testing.assert_array_equal(validation, validation_again)
        assert set(fitting).isdisjoint(validation)
        assert len(fitting) == 2560 and len(validation) == 640
        assert target.iloc[validation].sum() in (68, 69)
        seen.extend(validation)
    assert sorted(seen) == list(range(3200))


def test_cv_passes_full_pipelines_training_rows_and_auc_to_scorer(
    training_data, monkeypatch
):
    features, target = training_data
    seen = []
    scores = np.array([0.7, 0.75, 0.8, 0.85, 0.9])

    def fake_cv(model, matrix, labels, **kwargs):
        seen.append((model, matrix, labels, kwargs))
        return scores.copy()

    monkeypatch.setattr(train, "cross_val_score", fake_cv)
    table = train.cross_validate_baselines(features, target)
    assert table.model.tolist() == list(train.BASELINE_NAMES)
    assert len(seen) == 3
    for model, matrix, labels, settings in seen:
        assert isinstance(model, train.Pipeline) and matrix is features
        np.testing.assert_array_equal(labels, target.to_numpy())
        assert settings["scoring"] == "roc_auc" and settings["n_jobs"] == 1
        assert settings["error_score"] == "raise"
        assert settings["cv"].n_splits == 5 and settings["cv"].random_state == 42
    np.testing.assert_allclose(table.cv_roc_auc_mean, scores.mean())
    np.testing.assert_allclose(table.cv_roc_auc_std, scores.std(ddof=0))
    np.testing.assert_allclose(
        table[[f"fold_{i}" for i in range(1, 6)]], np.tile(scores, (3, 1))
    )


def test_ensemble_fit_wrapper_only_calls_two_explicit_fits(training_data, monkeypatch):
    features, target = training_data
    seen = []

    def fake_fit(self, matrix, labels):
        seen.append((self.named_steps["model"], matrix))
        np.testing.assert_array_equal(labels, target.to_numpy())
        return self

    monkeypatch.setattr(train.Pipeline, "fit", fake_fit)
    models = train.fit_ensemble_baselines(features, target)
    assert tuple(models) == train.BASELINE_NAMES[1:]
    assert len(seen) == 2 and all(matrix is features for model, matrix in seen)
    assert isinstance(seen[0][0], train.RandomForestClassifier)
    assert isinstance(seen[1][0], XGBClassifier)


def test_cv_rejects_insufficient_positive_rows_without_fitting(training_data):
    features, target = training_data
    subset = features.iloc[:8]
    labels = pd.Series([0, 0, 0, 0, 0, 1, 1, 1], index=subset.index)
    with pytest.raises(ValueError, match="five rows"):
        train.cross_validate_baselines(subset, labels)


def test_comparison_metrics_and_train_cv_gap_without_fitting(training_data):
    matrix, _ = training_data
    fitting = matrix.iloc[:4].copy()
    holdout = matrix.iloc[4:8].copy()
    labels = np.array([0, 1, 0, 1])

    class PredictOnly:
        classes_ = np.array([0, 1])

        def predict_proba(self, features):
            scores = (
                np.array([0.1, 0.9, 0.6, 0.8])
                if features is fitting
                else np.array([0.1, 0.6, 0.8, 0.9])
            )
            return np.column_stack([1 - scores, scores])

    fitted = {name: PredictOnly() for name in train.BASELINE_NAMES}
    cv = pd.DataFrame(
        {
            "model": train.BASELINE_NAMES,
            "cv_roc_auc_mean": [0.8] * 3,
            "cv_roc_auc_std": [0.02] * 3,
        }
    )
    table = train.compare_baselines(fitted, cv, fitting, labels, holdout, labels)
    assert table.model.tolist() == list(train.BASELINE_NAMES)
    np.testing.assert_allclose(table.train_roc_auc, 1.0)
    np.testing.assert_allclose(table.test_roc_auc, 0.75)
    np.testing.assert_allclose(table.train_minus_cv_auc, 0.2)
    np.testing.assert_allclose(table.test_precision, 2 / 3)
    np.testing.assert_allclose(table.test_recall, 1.0)
    with pytest.raises(ValueError, match="all three"):
        train.compare_baselines({}, cv, fitting, labels, holdout, labels)


def test_export_tables_and_overwrite_guard(tmp_path, monkeypatch):
    fitted = dict.fromkeys(train.BASELINE_NAMES, "unfitted test stand-in")
    table = pd.DataFrame({"model": train.BASELINE_NAMES})
    bundles = []

    def fake_dump(bundle, path):
        bundles.append(bundle)
        path.write_text("test stand-in", encoding="utf-8")

    monkeypatch.setattr(train.joblib, "dump", fake_dump)
    path = train.save_baseline_comparison(fitted, table, table, tmp_path)
    assert path.name == "baseline_comparison.pkl"
    assert bundles[0]["features"] == list(train.MODEL_FEATURES)
    assert bundles[0]["models"] is fitted
    with pytest.raises(FileExistsError):
        train.save_baseline_comparison(fitted, table, table, tmp_path)
