"""B8 subgroup denominators, gaps and explicit missing-data behavior; no fits."""

import json

import numpy as np
import pandas as pd
import pytest

from src import train


@pytest.fixture
def measured_groups():
    return train.city_tier_fairness(
        np.array([1, 0, 1, 0, 1, 0, 1, 0]),
        np.array([0.9, 0.8, 0.7, 0.1, 0.8, 0.2, 0.1, 0.05]),
        np.array(["Metro"] * 4 + ["Tier-2"] * 4),
        0.5,
    )


def test_group_counts_and_hand_calculated_rates(measured_groups):
    assert measured_groups.sample_size.tolist() == [4, 4]
    assert measured_groups.actual_positives.tolist() == [2, 2]
    assert measured_groups.flagged_count.tolist() == [3, 1]
    np.testing.assert_allclose(measured_groups.predicted_risky_share, [0.75, 0.25])
    np.testing.assert_allclose(measured_groups.recall, [1, 0.5])
    np.testing.assert_allclose(measured_groups.precision, [2 / 3, 1])
    np.testing.assert_allclose(measured_groups.false_positive_rate, [0.5, 0])


def test_gap_arithmetic_and_review_rule(measured_groups):
    gaps = train.fairness_gap_table(measured_groups)
    np.testing.assert_allclose(gaps.absolute_gap, [0.5, 0.5, 1 / 3, 0.5])
    np.testing.assert_allclose(gaps.gap_percentage_points, gaps.absolute_gap * 100)
    assert gaps.assessment.eq("unacceptable under review rule").all()
    assert (
        train.fairness_gap_table(measured_groups, tolerance=0.5)
        .assessment.eq("acceptable under review rule")
        .all()
    )


def test_undefined_metrics_remain_undefined_not_zero():
    groups = train.city_tier_fairness(
        np.array([0, 0, 1, 0]),
        np.zeros(4),
        np.array(["Metro", "Metro", "Tier-2", "Tier-2"]),
        0.2,
    )
    assert np.isnan(groups.loc[0, "recall"])
    assert groups.precision.isna().all()
    gaps = train.fairness_gap_table(groups).set_index("measure")
    assert gaps.loc["recall", "assessment"] == "not evaluable"
    assert gaps.loc["precision", "assessment"] == "not evaluable"
    assert np.isnan(gaps.loc["precision", "absolute_gap"])


def test_missing_group_and_bad_lengths_rejected():
    with pytest.raises(ValueError, match="both Metro"):
        train.city_tier_fairness(
            np.array([0, 1]), np.array([0.1, 0.9]), np.array(["Metro", "Metro"]), 0.2
        )
    with pytest.raises(ValueError, match="matching lengths"):
        train.city_tier_fairness(
            np.array([0, 1]), np.array([0.1]), np.array(["Metro", "Tier-2"]), 0.2
        )


def test_threshold_equality_and_row_alignment():
    groups = train.city_tier_fairness(
        np.array([0, 1]),
        np.array([0.2, 0.2]),
        np.array(["Metro", "Tier-2"]),
        0.2,
    )
    assert groups.flagged_count.tolist() == [1, 1]
    with pytest.raises(ValueError, match="indexes"):
        train.city_tier_fairness(
            pd.Series([0, 1], index=[0, 1]),
            np.array([0.1, 0.9]),
            pd.Series(["Metro", "Tier-2"], index=[1, 0]),
            0.2,
        )


def test_invalid_probability_and_review_tolerance(measured_groups):
    with pytest.raises(ValueError, match="probabilities"):
        train.city_tier_fairness(
            np.array([0, 1]),
            np.array([np.nan, 0.9]),
            np.array(["Metro", "Tier-2"]),
            0.2,
        )
    with pytest.raises(ValueError, match="tolerance"):
        train.fairness_gap_table(measured_groups, tolerance=-0.1)


def test_evidence_export_strict_json_and_overwrite_protection(tmp_path):
    groups = train.city_tier_fairness(
        np.array([0, 0, 1, 0]),
        np.zeros(4),
        np.array(["Metro", "Metro", "Tier-2", "Tier-2"]),
        0.2,
    )
    path = train.save_fairness_report(groups, 0.2, "xgboost", root=tmp_path)
    text = path.read_text(encoding="utf-8")
    assert "NaN" not in text
    evidence = json.loads(text)
    assert evidence["groups"][0]["recall"] is None
    assert evidence["threshold"] == 0.2
    with pytest.raises(FileExistsError):
        train.save_fairness_report(groups, 0.2, "xgboost", root=tmp_path)
