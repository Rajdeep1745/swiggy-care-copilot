"""B7 regularization/importance contracts with stand-ins, never real fitting."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src import train


@pytest.fixture(autouse=True)
def forbid_experiments(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError(
            "Model fits and permutation runs are disabled in verification tests"
        )

    for estimator in (
        StandardScaler,
        LogisticRegression,
        train.RandomForestClassifier,
        XGBClassifier,
        train.GridSearchCV,
        train.RandomizedSearchCV,
    ):
        monkeypatch.setattr(estimator, "fit", forbidden)
    monkeypatch.setattr(train, "permutation_importance", forbidden)


@pytest.fixture
def paired_models():
    models = {}
    for penalty, ratio in (("L1", 1.0), ("L2", 0.0)):
        coefficients = np.ones(len(train.MODEL_FEATURES))
        if penalty == "L1":
            coefficients[:] = 0.0
            coefficients[1] = 1e-12
            coefficients[2] = 1.0
        estimator = SimpleNamespace(
            C=1.0,
            solver="liblinear",
            l1_ratio=ratio,
            coef_=coefficients.reshape(1, -1),
            intercept_=np.array([0.0]),
        )
        models[penalty] = SimpleNamespace(
            named_steps={"model": estimator},
            feature_names_in_=np.array(train.MODEL_FEATURES),
            classes_=np.array([0, 1]),
        )
    return models


@pytest.fixture
def forest():
    values = np.arange(len(train.MODEL_FEATURES), dtype=float)
    values /= values.sum()
    estimator = SimpleNamespace(
        feature_names_in_=np.array(train.MODEL_FEATURES),
        feature_importances_=values,
    )
    return SimpleNamespace(named_steps={"model": estimator})


def test_factories_keep_penalty_comparison_and_unfitted_scalers():
    models = train.make_regularization_models()
    assert list(models) == ["L1", "L2"]
    for name, ratio in (("L1", 1.0), ("L2", 0.0)):
        estimator = models[name].named_steps["model"]
        assert estimator.solver == "liblinear" and estimator.C == 1.0
        assert estimator.l1_ratio == ratio and estimator.random_state == 42
        assert estimator.max_iter == 2000
        assert not hasattr(models[name].named_steps["scaler"], "mean_")
        assert not hasattr(estimator, "coef_")


def test_wrapper_fits_exactly_two_pipelines_with_same_rows(monkeypatch):
    features = pd.DataFrame(
        np.zeros((4, len(train.MODEL_FEATURES))), columns=train.MODEL_FEATURES
    )
    labels = pd.Series([0, 1, 0, 1])
    calls = []

    def fake_fit(self, matrix, target):
        calls.append((matrix, target.copy()))
        return self

    monkeypatch.setattr(train.Pipeline, "fit", fake_fit)
    models = train.fit_regularization_models(features, labels)
    assert list(models) == ["L1", "L2"] and len(calls) == 2
    assert calls[0][0] is features and calls[1][0] is features
    np.testing.assert_array_equal(calls[0][1], labels)
    np.testing.assert_array_equal(calls[1][1], labels)


def test_exact_zero_counts_names_and_intercept_exclusion(paired_models):
    summary, coefficients = train.regularization_report(paired_models)
    assert summary.exact_zero_count.tolist() == [34, 0]
    assert summary.nonzero_count.tolist() == [2, 36]
    assert coefficients.feature.tolist() == list(train.MODEL_FEATURES)
    assert coefficients.loc[1, "L1_coefficient"] == 1e-12
    assert not coefficients.loc[1, "L1_removed"]
    assert coefficients.loc[0, "L1_removed"]


def test_mismatched_strength_and_feature_mapping_rejected(paired_models):
    paired_models["L2"].named_steps["model"].C = 2.0
    with pytest.raises(ValueError, match="same regularization"):
        train.regularization_report(paired_models)
    paired_models["L2"].named_steps["model"].C = 1.0
    paired_models["L1"].feature_names_in_ = np.array(train.MODEL_FEATURES[::-1])
    with pytest.raises(ValueError, match="schema"):
        train.regularization_report(paired_models)


def test_impurity_top_ten_preserve_actual_feature_names(forest):
    top = train.forest_top_features(forest)
    assert len(top) == 10
    assert top.feature.tolist() == list(train.MODEL_FEATURES[::-1][:10])
    assert top.impurity_importance.is_monotonic_decreasing


def test_permutation_settings_same_top_ten_and_negative_values(forest, monkeypatch):
    features = pd.DataFrame(
        np.zeros((4, len(train.MODEL_FEATURES))), columns=train.MODEL_FEATURES
    )
    labels = pd.Series([0, 1, 0, 1])
    means = np.full(len(train.MODEL_FEATURES), 0.02)
    means[-1], means[-2], means[-3] = 0.0, -0.001, 0.001
    stds = np.full(len(train.MODEL_FEATURES), 0.003)
    calls = []

    def fake_permutation(estimator, matrix, target, **settings):
        calls.append(settings)
        assert estimator is forest and matrix is features
        np.testing.assert_array_equal(target, labels)
        return SimpleNamespace(importances_mean=means, importances_std=stds)

    monkeypatch.setattr(train, "permutation_importance", fake_permutation)
    report = train.forest_permutation_report(forest, features, labels)
    assert report.feature.tolist() == train.forest_top_features(forest).feature.tolist()
    assert calls == [
        {"scoring": "roc_auc", "n_repeats": 10, "random_state": 42, "n_jobs": 1}
    ]
    assert report.permutation_auc_mean.tolist()[:3] == [0.0, -0.001, 0.001]
    assert report.no_clear_positive_signal.tolist()[:4] == [True, True, True, False]


def test_bad_forest_schema_rejected_before_permutation(forest):
    forest.named_steps["model"].feature_names_in_ = np.array(train.MODEL_FEATURES[::-1])
    with pytest.raises(ValueError, match="schema"):
        train.forest_top_features(forest)


def test_evidence_export_and_overwrite_guard(
    paired_models, forest, tmp_path, monkeypatch
):
    importance = train.forest_top_features(forest).assign(
        permutation_auc_mean=0.01,
        permutation_auc_std=0.002,
        no_clear_positive_signal=False,
    )
    captured = []

    def fake_dump(bundle, path):
        captured.append(bundle)
        path.write_text("temporary test stand-in", encoding="utf-8")

    monkeypatch.setattr(train.joblib, "dump", fake_dump)
    path = train.save_interpretation_results(paired_models, importance, 0.9, tmp_path)
    assert path.name == "interpretation_results.pkl"
    assert captured[0]["permutation_settings"]["scoring"] == "roc_auc"
    assert captured[0]["regularization_summary"].exact_zero_count.tolist() == [34, 0]
    with pytest.raises(FileExistsError):
        train.save_interpretation_results(paired_models, importance, 0.9, tmp_path)
