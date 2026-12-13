"""B5 search/selection/report contracts using stand-ins; no searches are fitted."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src import train


@pytest.fixture(autouse=True)
def forbid_fitting(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError(
            "Search, model and scaler fits are disabled in verification tests"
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


@pytest.fixture
def baseline_cv():
    return pd.DataFrame(
        {
            "model": train.BASELINE_NAMES,
            "cv_roc_auc_mean": [0.82, 0.74, 0.78],
            "test_roc_auc": [0.1, 0.99, 1.0],
        }
    )


def search_standins():
    class PredictOnly:
        classes_ = np.array([0, 1])

        def predict_proba(self, features):
            values = np.array([0.1, 0.8, 0.6, 0.2])
            return np.column_stack([1 - values, values])

    return {
        name: SimpleNamespace(
            best_score_=score,
            best_estimator_=PredictOnly(),
            best_params_={"model__max_depth": 3},
            best_index_=0,
            n_splits_=5,
            cv_results_={
                "params": [{} for _ in range(count)],
                "std_test_score": np.full(count, 0.02),
            },
        )
        for name, score, count in (("random_forest", 0.79, 9), ("xgboost", 0.81, 12))
    }


def test_search_spaces_counts_and_training_only_configuration():
    searches = train.make_tuning_searches()
    forest, boosted = searches["random_forest"], searches["xgboost"]
    assert isinstance(forest, train.GridSearchCV)
    assert isinstance(boosted, train.RandomizedSearchCV)
    assert len(forest.param_grid) >= 2
    assert all(len(values) >= 3 for values in forest.param_grid.values())
    assert len(ParameterGrid(forest.param_grid)) == 9
    assert len(ParameterGrid(boosted.param_distributions)) == 2187
    assert boosted.n_iter == 12 and boosted.random_state == 42
    for search in searches.values():
        assert search.scoring == "roc_auc" and search.refit is True
        assert search.n_jobs == 1 and search.pre_dispatch == 1
        assert search.error_score == "raise"
        assert (
            search.cv.n_splits == 5
            and search.cv.shuffle
            and search.cv.random_state == 42
        )
        assert search.estimator.named_steps["model"].n_jobs == 1
        assert not hasattr(search, "best_score_")
    assert forest.estimator.named_steps["model"].oob_score
    assert boosted.estimator.named_steps["model"].get_params()["device"] == "cpu"


def test_cv_selection_ignores_test_scores_and_keeps_tuned_champion(baseline_cv):
    selection = train.select_tuning_models(baseline_cv, search_standins())
    assert selection["best_untuned"] == "logistic_regression"
    assert selection["tuned_champion"] == "xgboost"
    assert selection["untuned_exceeds_tuned"] is True
    assert selection["best_untuned_cv_auc"] == 0.82
    assert selection["tuned_champion_cv_auc"] == 0.81


def test_exact_tie_rule_is_model_name_not_test_score(baseline_cv):
    searches = search_standins()
    searches["random_forest"].best_score_ = 0.81
    baseline_cv["cv_roc_auc_mean"] = 0.82
    selection = train.select_tuning_models(baseline_cv, searches)
    assert selection["best_untuned"] == "logistic_regression"
    assert selection["tuned_champion"] == "random_forest"


def test_unfitted_searches_and_invalid_baseline_table_rejected(baseline_cv):
    with pytest.raises(ValueError, match="manually"):
        train.select_tuning_models(baseline_cv, train.make_tuning_searches())
    with pytest.raises(ValueError, match="three untuned"):
        train.select_tuning_models(baseline_cv.iloc[:2], search_standins())
    with pytest.raises(ValueError, match="both"):
        train.select_tuning_models(baseline_cv, {})


@pytest.mark.parametrize("score", [np.nan, np.inf, 1.1])
def test_invalid_best_cv_score_rejected(baseline_cv, score):
    searches = search_standins()
    searches["xgboost"].best_score_ = score
    with pytest.raises(ValueError, match="CV ROC AUC"):
        train.select_tuning_models(baseline_cv, searches)


def test_best_estimator_reporting_counts_and_probability_metrics():
    features = pd.DataFrame(
        np.zeros((4, len(train.MODEL_FEATURES))), columns=train.MODEL_FEATURES
    )
    labels = pd.Series([0, 1, 0, 1])
    summary = train.summarize_tuning(search_standins(), features, labels)
    assert summary.candidates.tolist() == [9, 12]
    assert summary.cv_fits.tolist() == [45, 60]
    assert summary.final_refits.tolist() == [1, 1]
    assert summary.test_tn.tolist() == [1, 1]
    assert summary.test_fp.tolist() == [1, 1]
    np.testing.assert_allclose(summary.test_precision, 0.5)
    np.testing.assert_allclose(summary.test_recall, 0.5)
    np.testing.assert_allclose(summary.test_f1, 0.5)
    np.testing.assert_allclose(summary.test_roc_auc, 0.75)
    assert summary.best_params.tolist() == ['{"model__max_depth": 3}'] * 2


def test_export_includes_cv_selection_and_refuses_overwrite(
    baseline_cv, tmp_path, monkeypatch
):
    captured = []

    def fake_dump(bundle, path):
        captured.append(bundle)
        path.write_text("temporary stand-in", encoding="utf-8")

    monkeypatch.setattr(train.joblib, "dump", fake_dump)
    table = pd.DataFrame({"model": train.BASELINE_NAMES[1:]})
    path = train.save_tuning_results(search_standins(), baseline_cv, table, tmp_path)
    assert path.name == "tuning_results.pkl"
    assert captured[0]["selection"]["tuned_champion"] == "xgboost"
    assert captured[0]["features"] == list(train.MODEL_FEATURES)
    with pytest.raises(FileExistsError):
        train.save_tuning_results(search_standins(), baseline_cv, table, tmp_path)
