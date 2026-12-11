"""Shared CPU MiniLM inference; loading is lazy and downloads require opt-in."""

from collections.abc import Sequence
import os
from pathlib import Path
from threading import RLock
from typing import Any

import numpy as np

from src.data import PROJECT_ROOT

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384
_ENCODERS: dict[str, Any] = {}
_ENCODER_LOCK = RLock()


def _create_embedding_encoder(revision: str | None, allow_download: bool) -> Any:
    # Import only when encoding is explicitly requested; imports never download.
    from sentence_transformers import SentenceTransformer

    cache = Path(os.environ.get("HF_HOME", PROJECT_ROOT / ".cache/huggingface")) / "hub"
    try:
        return SentenceTransformer(
            EMBEDDING_MODEL,
            device="cpu",
            cache_folder=str(cache),
            revision=revision,
            local_files_only=not allow_download,
        )
    except OSError as error:
        if not allow_download:
            raise FileNotFoundError(
                "MiniLM is not cached locally. Run the explicit allow_download=True "
                "notebook step once, then reuse the cache offline."
            ) from error
        raise


def _resolved_revision(encoder: Any) -> str | None:
    first_module = getattr(encoder, "_first_module", None)
    first = first_module() if callable(first_module) else None
    config = getattr(getattr(first, "auto_model", None), "config", None)
    return getattr(config, "_commit_hash", None)


def get_embedding_model(
    *, revision: str | None = None, allow_download: bool = False
) -> Any:
    """Reuse one CPU encoder per revision; default to cached files only.

    Record/alias a resolved Hugging Face revision when exposed by the pinned
    encoder. A first explicit download populates the persistent HF cache; later
    calls, including C/D/E reuse, do not need a network service.
    """
    key = revision or "main"
    with _ENCODER_LOCK:
        if key not in _ENCODERS:
            encoder = _create_embedding_encoder(revision, allow_download)
            if encoder.get_sentence_embedding_dimension() != EMBEDDING_DIMENSION:
                raise ValueError("MiniLM encoder must expose 384 dimensions")
            _ENCODERS[key] = encoder
            resolved = _resolved_revision(encoder)
            if resolved:
                _ENCODERS[resolved] = encoder
        return _ENCODERS[key]


def clear_embedding_cache() -> None:
    """Release in-process encoder references; never delete downloaded files."""
    with _ENCODER_LOCK:
        _ENCODERS.clear()


def embedding_model_info(*, revision: str | None = None) -> dict[str, str | None]:
    """Describe the cached encoder, including its actual resolved revision if known."""
    encoder = get_embedding_model(revision=revision)
    return {
        "model_name": EMBEDDING_MODEL,
        "requested_revision": revision or "main",
        "resolved_revision": _resolved_revision(encoder),
        "device": "cpu",
    }


def encode_texts(
    texts: Sequence[str],
    *,
    revision: str | None = None,
    allow_download: bool = False,
    batch_size: int = 32,
) -> np.ndarray:
    """Encode prepared text without fitting; validate finite N × 384 float32 output.

    No cleaning is applied here so tickets, policy chunks and memory can share
    the loader. Ticket callers supply lightly cleaned, unstemmed text.
    """
    if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
        raise TypeError("Embedding input must be a sequence of text strings")
    if any(not isinstance(value, str) or not value.strip() for value in texts):
        raise ValueError("Embedding texts must be nonempty strings")
    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size < 1
    ):
        raise ValueError("batch_size must be a positive integer")
    if not texts:
        return np.empty((0, EMBEDDING_DIMENSION), dtype=np.float32)
    encoder = get_embedding_model(revision=revision, allow_download=allow_download)
    matrix = np.asarray(
        encoder.encode(
            list(texts),
            batch_size=batch_size,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=False,
            device="cpu",
        ),
        dtype=np.float32,
    )
    if matrix.ndim != 2 or matrix.shape[0] != len(texts):
        raise ValueError("Encoder output must have one row per input text")
    assert (
        matrix.shape[1] == EMBEDDING_DIMENSION
    ), "MiniLM embeddings must have 384 columns"
    if not np.isfinite(matrix).all():
        raise ValueError("Embedding values must be finite")
    return matrix
