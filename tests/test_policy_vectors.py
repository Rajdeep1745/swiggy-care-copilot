"""D2 arithmetic/encoder contracts; no real fitting or model downloads."""

import numpy as np
import pytest
from sklearn.metrics.pairwise import cosine_similarity

from src import policy_vectors as vectors


def test_manual_cosine_on_30_deterministic_pairs_and_extremes():
    values = np.random.default_rng(42).normal(size=(60, 384))
    for left, right in zip(values[::2], values[1::2], strict=True):
        expected = cosine_similarity([left], [right])[0, 0]
        assert abs(vectors.cosine_sim(left, right) - expected) <= 1e-6
    assert vectors.cosine_sim([0, 0], [1, 2]) == 0
    assert vectors.cosine_sim([1, 2], [0, 0]) == 0
    assert vectors.cosine_sim([1, 0], [-1, 0]) == -1
    assert vectors.cosine_sim([1e300, 1e300], [1e300, 1e300]) == pytest.approx(1)


@pytest.mark.parametrize(
    "left,right",
    [([], []), ([1], [1, 2]), ([[1]], [[1]]), ([np.nan], [1]), ([1], [np.inf])],
)
def test_invalid_vectors(left, right):
    with pytest.raises(ValueError):
        vectors.cosine_sim(left, right)


def test_embedding_uses_original_text_and_recorded_revision(monkeypatch):
    calls = []

    def encode(texts, **kwargs):
        calls.append((texts, kwargs))
        return np.ones((len(texts), 384), dtype=np.float32)

    monkeypatch.setattr(vectors, "encode_texts", encode)
    result = vectors.embed_chunks(
        [{"text": "## P01\nOriginal policy."}], revision="cached-revision"
    )
    assert result.shape == (1, 384)
    assert calls == [(["## P01\nOriginal policy."], {"revision": "cached-revision"})]


def test_verify_cosine_counts_unique_pairs():
    matrix = np.random.default_rng(42).normal(size=(12, 384))
    result = vectors.verify_cosine(matrix)
    assert result["pair_count"] == 24
    assert result["max_absolute_difference"] <= 1e-6
    assert len({(row["left"], row["right"]) for row in result["pairs"]}) == 24
    with pytest.raises(ValueError):
        vectors.verify_cosine(matrix[:2])
