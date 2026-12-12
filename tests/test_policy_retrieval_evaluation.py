"""D4 keyword behavior and hit arithmetic with deterministic non-trained vectors."""

import numpy as np

from src import rag, rag_evaluation as evaluation
from src.policy_chunks import fixed_chunks, read_handbook, section_chunks


def test_keyword_counts_unique_nonstopword_tokens_and_id_ties():
    chunks = [
        {"id": "P02", "text": "refund refund"},
        {"id": "P01", "text": "refund wallet"},
    ]
    assert evaluation.keyword_tokens("The REFUND, refund and 48 hours") == {
        "refund",
        "48",
        "hours",
    }
    result = evaluation.keyword_retrieve("refund refund the", chunks)
    assert [(row["id"], row["score"]) for row in result] == [("P01", 1), ("P02", 1)]
    assert evaluation.keyword_retrieve("wallet refund", chunks)[0]["score"] == 2


def test_full_evaluation_uses_exact_questions_and_overlap(monkeypatch):
    source = read_handbook()
    sections = section_chunks(source)
    fixed = fixed_chunks(source)

    def embeddings(chunks, **kwargs):
        return np.eye(len(chunks), 384)

    monkeypatch.setattr(rag, "embed_chunks", embeddings)
    section_store = rag.build_store(sections, source, revision="stand-in")
    fixed_store = rag.build_store(fixed, source, revision="stand-in")
    # Each query matches its corresponding section axis. Fixed chunk associations
    # deliberately differ; expected hits are recomputed from source intervals.
    captured = []

    def encode(texts, **kwargs):
        captured.extend(texts)
        return np.eye(12, 384)

    monkeypatch.setattr(evaluation, "encode_texts", encode)
    result = evaluation.evaluate_retrieval(section_store, fixed_store)
    assert captured == [question for question, _ in evaluation.QUESTIONS]
    assert len(result["questions"]) == 12
    assert result["summary"][0]["hit1_count"] == 12
    assert result["summary"][0]["hit3_percent"] == 100
    for summary in result["summary"]:
        method = summary["method"]
        for rank in (1, 3):
            count = sum(row[f"{method}_hit{rank}"] for row in result["questions"])
            assert summary[f"hit{rank}_count"] == count
            assert summary[f"hit{rank}_percent"] == 100 * count / 12
    for row in result["questions"]:
        top = fixed[int(row["semantic_fixed_top1"][1:]) - 1]
        expected_section = sections[int(row["expected"][1:]) - 1]
        overlap = (
            top["start"] < expected_section["end"]
            and expected_section["start"] < top["end"]
        )
        assert row["semantic_fixed_hit1"] == overlap
