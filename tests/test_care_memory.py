"""E4 invariants using synthetic vectors; no encoder fitting or downloads."""

import numpy as np
import pytest

from src import memory


@pytest.fixture
def encoder(monkeypatch):
    vectors = {}

    def encode(texts, **kwargs):
        result = []
        for text in texts:
            if text not in vectors:
                vector = np.zeros(384)
                vector[len(vectors)] = 1
                vectors[text] = vector
            result.append(vectors[text])
        return np.array(result)

    monkeypatch.setattr(memory, "encode_texts", encode)
    return vectors


def test_facts_persist_without_cross_session_leaks():
    session = memory.Memory()
    session.update_facts("Hi, I am Leela from Kochi.")
    session.update_facts("Check ORD000266.")
    session.update_facts("ORD00026 is wrong.")
    assert session.key_facts == {
        "name": "Leela",
        "city": "Kochi",
        "order_id": "ORD000266",
    }
    assert memory.Memory().key_facts.get("name", "absent") == "absent"


def test_budget_exact_boundary_and_oversized():
    session = memory.Memory()
    session.buffer = [
        {"role": "user", "text": "old"},
        {"role": "AI", "text": "word " * 150},
    ]
    assert len(session.history_for_prompt()) == 1
    assert len(session.buffer) == 2
    session.buffer.append({"role": "user", "text": "word " * 151})
    assert session.history_for_prompt() == []
    assert len(session.buffer) == 3


def test_recall_original_turns_excludes_unstored_current_and_retains_vectors(encoder):
    session = memory.Memory()
    session.record("first", "answer " * 160)
    session.record("second", "short")
    assert session.recall("first")[0] == {"turn": 1, "text": "first", "score": 1.0}
    recalled = session.recall("current")
    assert [row["turn"] for row in recalled] == [1, 2]
    assert all(row["text"] != "current" for row in recalled)
    assert len(session.vector_memory) == 2
    assert len(session.history_for_prompt()) < len(session.buffer)
    session.record("   ", "Please enter text.")
    assert session.turn_count == 3 and len(session.vector_memory) == 2
    with pytest.raises(ValueError):
        session.recall("first", k=0)
