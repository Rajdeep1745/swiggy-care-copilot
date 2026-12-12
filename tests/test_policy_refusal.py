"""D6 tests force score overlap and check the public saved-threshold route."""

import json

import numpy as np
import pytest

from src import llm, rag, rag_refusal as refusal
from src.policy_chunks import read_handbook, section_chunks
from src.rag_evaluation import QUESTIONS


@pytest.fixture
def scenario(monkeypatch):
    monkeypatch.setattr(
        rag, "embed_chunks", lambda chunks, **kwargs: np.eye(len(chunks), 384)
    )
    store = rag.build_store(
        section_chunks(read_handbook()), read_handbook(), revision="stand-in"
    )

    def retrieval(query, k=3, store=None):
        expected = dict(QUESTIONS).get(query, "P01")
        score = (
            0.4
            if query in refusal.OUT_OF_SCOPE
            else (0.4 if query == QUESTIONS[0][0] else 0.8)
        )
        return [{"id": expected, "text": "Grounded policy fact.", "score": score}]

    monkeypatch.setattr(refusal, "retrieve", retrieval)
    monkeypatch.setattr(llm, "retrieve", retrieval)
    return store


def test_single_threshold_rejects_equal_score_and_reports_false_refusal(scenario):
    calibration = refusal.calibrate_refusal(scenario)
    assert calibration["min_score"] > 0.4
    assert calibration["min_score"] == np.nextafter(np.float64(0.4), np.inf)
    result = refusal.evaluate_answers(scenario, calibration)
    assert len(result["rows"]) == 15
    assert result["correct_refusal_count"] == 3
    assert result["false_refusal_count"] == 1
    assert result["correct_policy_count"] == 11
    assert result["wrong_policy_count"] == 0
    assert {row["min_score"] for row in result["rows"]} == {calibration["min_score"]}


def test_export_reload_public_answer_and_stale_store(scenario, tmp_path, monkeypatch):
    calibration = refusal.calibrate_refusal(scenario)
    path = tmp_path / "threshold.json"
    refusal.save_calibration(calibration, path)
    assert json.loads(path.read_text(encoding="utf-8")) == calibration
    assert llm.load_min_score(scenario, path) == calibration["min_score"]
    original_load = llm.load_min_score
    monkeypatch.setattr(llm, "load_store", lambda *args: scenario)
    monkeypatch.setattr(llm, "load_min_score", lambda store: original_load(store, path))
    assert llm.answer(refusal.OUT_OF_SCOPE[0]) == llm.REFUSAL
    assert llm.answer(QUESTIONS[1][0]) == "Grounded policy fact. [P02]"
    with pytest.raises(FileExistsError):
        refusal.save_calibration(calibration, path)
    scenario["revision"] = "different"
    with pytest.raises(ValueError):
        original_load(scenario, path)


def test_missing_threshold_never_silently_chooses_a_default(scenario, tmp_path):
    with pytest.raises(FileNotFoundError, match="D6"):
        llm.load_min_score(scenario, tmp_path / "missing.json")
