"""B6 threshold arithmetic, equality, tie handling and measured configuration."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src import train
from src.data import PROJECT_ROOT, read_orders
from src.predict import RISK_THRESHOLD


@pytest.fixture(autouse=True)
def forbid_fitting(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Threshold analysis must not fit models")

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
def boundary_table():
    return train.threshold_cost_table(
        np.array([0, 0, 1, 1]), np.array([0.2, 0.3, 0.4, 0.5])
    )


def test_prescribed_thresholds_equality_and_hand_calculated_costs(boundary_table):
    assert boundary_table.threshold.tolist() == [0.2, 0.3, 0.4, 0.5]
    assert boundary_table.fp.tolist() == [2, 1, 0, 0]
    assert boundary_table.fn.tolist() == [0, 0, 0, 1]
    assert boundary_table.tp.tolist() == [2, 2, 2, 1]
    assert boundary_table.total_cost_inr.tolist() == [30, 15, 0, 120]
    np.testing.assert_allclose(boundary_table.precision, [0.5, 2 / 3, 1.0, 1.0])
    np.testing.assert_allclose(boundary_table.recall, [1.0, 1.0, 1.0, 0.5])
    assert train.select_risk_threshold(boundary_table)["selected_threshold"] == 0.4


def test_exact_cost_tie_chooses_lower_threshold():
    table = train.threshold_cost_table(np.array([0, 1]), np.array([0.1, 0.9]))
    decision = train.select_risk_threshold(table.iloc[::-1])
    assert decision["selected_threshold"] == 0.2
    assert decision["tied_thresholds"] == [0.2, 0.3, 0.4, 0.5]
    assert decision["total_cost_inr"] == 0


def test_changed_cost_and_wrong_threshold_grid_rejected(boundary_table):
    invalid = boundary_table.copy()
    invalid.loc[0, "total_cost_inr"] += 1
    with pytest.raises(ValueError, match="15\\*FP"):
        train.select_risk_threshold(invalid)
    with pytest.raises(ValueError, match="exactly thresholds"):
        train.select_risk_threshold(boundary_table.iloc[:3])


@pytest.mark.parametrize("count", [-1, 0.5, np.nan, np.inf])
def test_invalid_confusion_counts_rejected(boundary_table, count):
    invalid = boundary_table.astype({"fp": float})
    invalid.loc[0, "fp"] = count
    with pytest.raises(ValueError, match="nonnegative integers"):
        train.select_risk_threshold(invalid)


def test_config_matches_actual_saved_champion_cost_minimum():
    bundle = joblib.load(PROJECT_ROOT / "models/tuning_results.pkl")
    selection = train.select_tuning_models(bundle["baseline_cv"], bundle["searches"])
    _, test = train.load_fixed_split(read_orders("data/processed/orders_model.csv"))
    champion = bundle["searches"][selection["tuned_champion"]].best_estimator_
    scores = train.positive_class_probabilities(
        champion, train.select_model_features(test)
    )
    table = train.threshold_cost_table(test[train.TARGET], scores)
    decision = train.select_risk_threshold(table)
    assert RISK_THRESHOLD == decision["selected_threshold"]
    assert table[["tn", "fp", "fn", "tp"]].sum(axis=1).eq(len(test)).all()
    np.testing.assert_array_equal(table.total_cost_inr, 15 * table.fp + 120 * table.fn)


def test_explicit_evidence_export_round_trip_and_overwrite_guard(
    boundary_table, tmp_path
):
    path = train.save_threshold_selection(boundary_table, "xgboost", tmp_path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["selected_threshold"] == 0.4
    assert saved["champion"] == "xgboost"
    assert saved["false_positive_cost_inr"] == 15
    assert saved["false_negative_cost_inr"] == 120
    assert saved["cost_table"] == boundary_table.to_dict(orient="records")
    with pytest.raises(FileExistsError):
        train.save_threshold_selection(boundary_table, "xgboost", tmp_path)
