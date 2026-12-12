"""D2: shared offline MiniLM policy embeddings and manual cosine similarity."""

import json
from typing import Any

import numpy as np

from src.data import PROJECT_ROOT
from src.embeddings import EMBEDDING_DIMENSION, encode_texts


def policy_revision() -> str:
    """Reuse the actual revision recorded with Part C, without loading its model."""
    path = PROJECT_ROOT / "models/ticket_mlp_v1.json"
    revision = json.loads(path.read_text(encoding="utf-8"))["embedding"][
        "resolved_revision"
    ]
    if not isinstance(revision, str) or not revision:
        raise ValueError("Part C must record a resolved MiniLM revision")
    return revision


def cosine_sim(a: Any, b: Any) -> float:
    """Manual float64 cosine; zero vectors return 0, malformed vectors are rejected."""
    left, right = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if left.ndim != 1 or right.ndim != 1 or left.shape != right.shape or not left.size:
        raise ValueError("Cosine inputs must be nonempty equal-length 1-D vectors")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("Cosine inputs must contain only finite numbers")
    # Scale before dot products to avoid overflow for large finite inputs.
    left_scale, right_scale = np.max(np.abs(left)), np.max(np.abs(right))
    if left_scale == 0 or right_scale == 0:
        return 0.0
    left, right = left / left_scale, right / right_scale
    denominator = np.sqrt(np.dot(left, left)) * np.sqrt(np.dot(right, right))
    return float(np.clip(np.dot(left, right) / denominator, -1.0, 1.0))


def embed_chunks(
    chunks: list[dict[str, Any]], *, revision: str | None = None
) -> np.ndarray:
    """Encode original chunk text with C's cached CPU encoder; never fit/download."""
    vectors = encode_texts(
        [chunk["text"] for chunk in chunks], revision=revision or policy_revision()
    )
    assert vectors.shape == (len(chunks), EMBEDDING_DIMENSION)
    if len(vectors) and np.any(np.linalg.norm(vectors, axis=1) == 0):
        raise ValueError("Policy embeddings must be nonzero")
    return vectors


def verify_cosine(vectors: np.ndarray, pairs: int = 24) -> dict[str, Any]:
    """Compare distinct real chunk pairs with sklearn, without fitting anything."""
    from sklearn.metrics.pairwise import cosine_similarity

    matrix = np.asarray(vectors, dtype=np.float64)
    if isinstance(pairs, bool) or not isinstance(pairs, int) or pairs < 20:
        raise ValueError("At least 20 comparison pairs are required")
    candidates = [
        (i, j) for i in range(len(matrix)) for j in range(i + 1, len(matrix))
    ][:pairs]
    if len(candidates) < pairs:
        raise ValueError("Not enough distinct vector pairs")
    rows = []
    for i, j in candidates:
        manual = cosine_sim(matrix[i], matrix[j])
        library = float(cosine_similarity(matrix[i : i + 1], matrix[j : j + 1])[0, 0])
        rows.append(
            {
                "left": i,
                "right": j,
                "manual": manual,
                "library": library,
                "absolute_difference": abs(manual - library),
            }
        )
    maximum = max(row["absolute_difference"] for row in rows)
    if maximum > 1e-6:
        raise AssertionError(f"Manual cosine difference {maximum} exceeds 1e-6")
    return {"pair_count": len(rows), "max_absolute_difference": maximum, "pairs": rows}
