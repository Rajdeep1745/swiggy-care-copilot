"""D3: plain-file policy store and exhaustive manual-cosine retrieval.

D1 chunking and D2 similarity live in separate modules so each notebook's work
can be reviewed and committed without including later prepared sub-parts.
"""

from collections.abc import Mapping
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.data import PROJECT_ROOT
from src.embeddings import EMBEDDING_DIMENSION, EMBEDDING_MODEL, encode_texts
from src.policy_chunks import fixed_chunks, read_handbook, section_chunks
from src.policy_vectors import cosine_sim, embed_chunks, policy_revision

STORE_PATH = PROJECT_ROOT / "data/processed/policy_store/sections.json"


def source_checksum(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def store_checksum(store: dict[str, Any]) -> str:
    """Fingerprint the complete store for saved answer-threshold validation."""
    serialized = json.dumps(store, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def build_store(
    chunks: list[dict[str, Any]], source: str, *, revision: str | None = None
) -> dict[str, Any]:
    """Build a store in memory from source slices using inference only."""
    revision = revision or policy_revision()
    vectors = embed_chunks(chunks, revision=revision)
    store = {
        "schema_version": 1,
        "model_name": EMBEDDING_MODEL,
        "revision": revision,
        "dimension": EMBEDDING_DIMENSION,
        "source_sha256": source_checksum(source),
        "chunks": [
            {**chunk, "vector": vector.tolist()}
            for chunk, vector in zip(chunks, vectors, strict=True)
        ],
    }
    validate_store(store, source=source)
    return store


def validate_store(store: Mapping[str, Any], *, source: str | None = None) -> None:
    """Reject corrupt metadata, duplicate IDs and nonfinite/zero/wrong-size vectors."""
    if not isinstance(store, Mapping):
        raise ValueError("Policy store must be a mapping")
    if (
        store.get("schema_version") != 1
        or store.get("model_name") != EMBEDDING_MODEL
        or store.get("dimension") != EMBEDDING_DIMENSION
        or not isinstance(store.get("revision"), str)
        or not store["revision"]
        or not re_full_checksum(store.get("source_sha256"))
    ):
        raise ValueError("Unsupported or incomplete policy store metadata")
    chunks = store.get("chunks")
    if not isinstance(chunks, list) or not chunks:
        raise ValueError("Policy store must contain chunks")
    ids = set()
    for chunk in chunks:
        if not isinstance(chunk, dict):
            raise ValueError("Each stored chunk must be a mapping")
        identifier = chunk.get("id")
        start, end = chunk.get("start"), chunk.get("end")
        text = chunk.get("text")
        if (
            not isinstance(identifier, str)
            or not identifier
            or identifier in ids
            or not isinstance(text, str)
            or not text.strip()
            or type(start) is not int
            or type(end) is not int
            or not 0 <= start < end
            or end - start != len(text)
        ):
            raise ValueError("Invalid chunk ID, text or source offsets")
        ids.add(identifier)
        vector = np.asarray(chunk.get("vector"), dtype=np.float64)
        if (
            vector.shape != (EMBEDDING_DIMENSION,)
            or not np.isfinite(vector).all()
            or not np.any(vector)
        ):
            raise ValueError("Stored vectors must be finite nonzero 384-vectors")
        if source is not None and source[start:end] != text:
            raise ValueError("Stored chunk text does not match its source offsets")
    if source is not None and store["source_sha256"] != source_checksum(source):
        raise ValueError("Policy source changed; rebuild the store explicitly")


def re_full_checksum(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def save_store(store: dict[str, Any], path: str | Path = STORE_PATH) -> Path:
    """Export once; never silently overwrite an existing policy store."""
    validate_store(store, source=read_handbook())
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(store, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")
    return path


def load_store(path: str | Path = STORE_PATH) -> dict[str, Any]:
    """Load trusted plain JSON and check it against the current canonical handbook."""
    store = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_store(store, source=read_handbook())
    return store


def rank_vector(
    vector: np.ndarray, store: dict[str, Any], k: int = 3
) -> list[dict[str, Any]]:
    """Score every chunk; exact ties use the ascending chunk ID."""
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    validate_store(store)
    scores = [
        {key: value for key, value in chunk.items() if key != "vector"}
        | {"score": cosine_sim(vector, chunk["vector"])}
        for chunk in store["chunks"]
    ]
    return sorted(scores, key=lambda chunk: (-chunk["score"], chunk["id"]))[:k]


def retrieve(
    query: str, k: int = 3, store: dict[str, Any] | str | Path | None = None
) -> list[dict[str, Any]]:
    """Embed an unmodified query offline, returning up to k results, unfiltered."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a nonempty string")
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    if store is None or isinstance(store, (str, Path)):
        store = load_store(STORE_PATH if store is None else store)
    validate_store(store, source=read_handbook())
    vector = encode_texts([query], revision=store["revision"])[0]
    return rank_vector(vector, store, k)
