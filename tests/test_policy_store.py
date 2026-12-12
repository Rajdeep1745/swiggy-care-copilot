"""D3 round trip, exhaustive scoring, deterministic ties and corrupt stores."""

from copy import deepcopy

import numpy as np
import pytest

from src import rag
from src.policy_chunks import read_handbook, section_chunks


@pytest.fixture
def store(monkeypatch):
    monkeypatch.setattr(
        rag, "embed_chunks", lambda chunks, **kwargs: np.eye(len(chunks), 384)
    )
    return rag.build_store(
        section_chunks(read_handbook()), read_handbook(), revision="test-revision"
    )


def test_store_roundtrip_and_exclusive_export(store, tmp_path):
    path = tmp_path / "sections.json"
    rag.save_store(store, path)
    assert rag.load_store(path) == store
    with pytest.raises(FileExistsError):
        rag.save_store(store, path)


def test_retrieve_scores_all_and_preserves_text(store, monkeypatch):
    query = np.zeros(384)
    query[4], query[2], query[8] = 3, 2, 1
    calls = []

    def encode(texts, **kwargs):
        calls.append((texts, kwargs))
        return np.array([query])

    monkeypatch.setattr(rag, "encode_texts", encode)
    results = rag.retrieve("unmodified Query!", store=store)
    assert [result["id"] for result in results] == ["P05", "P03", "P09"]
    assert results[0]["text"] == store["chunks"][4]["text"]
    assert all(a["score"] >= b["score"] for a, b in zip(results, results[1:]))
    assert calls == [(["unmodified Query!"], {"revision": "test-revision"})]
    assert len(rag.rank_vector(query, store, 99)) == 12
    assert [row["id"] for row in rag.rank_vector(np.zeros(384), store)] == [
        "P01",
        "P02",
        "P03",
    ]


@pytest.mark.parametrize(
    "query,k", [("", 3), ("  ", 3), (None, 3), ("hello", 0), ("hello", True)]
)
def test_invalid_query_k_rejected_before_encoding(store, query, k):
    with pytest.raises(ValueError):
        rag.retrieve(query, k=k, store=store)


@pytest.mark.parametrize(
    "mutation", ["duplicate", "nan", "dimension", "source", "offset"]
)
def test_corrupt_store_rejected(store, mutation):
    bad = deepcopy(store)
    if mutation == "duplicate":
        bad["chunks"][1]["id"] = "P01"
    elif mutation == "nan":
        bad["chunks"][0]["vector"][0] = float("nan")
    elif mutation == "dimension":
        bad["dimension"] = 3
    elif mutation == "source":
        bad["source_sha256"] = "0" * 64
    else:
        bad["chunks"][0]["start"] += 1
    with pytest.raises(ValueError):
        rag.validate_store(bad, source=read_handbook())
