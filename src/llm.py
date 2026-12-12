"""D5: context-only deterministic mock and grounded policy-answer entrypoint."""

from collections.abc import Sequence
import json
from pathlib import Path
import re
from typing import Any

from src.data import PROJECT_ROOT
from src.rag import STORE_PATH, load_store, retrieve, store_checksum

PROMPT_PATH = PROJECT_ROOT / "prompts/system_prompt.md"
THRESHOLD_PATH = PROJECT_ROOT / "data/processed/policy_store/refusal_threshold.json"
REFUSAL = "No policy found for this question."
SOURCE_TAG = re.compile(r"P(?:0[1-9]|1[0-2])|MEMORY")


def build_prompt(
    query: str,
    chunks: Sequence[dict[str, Any]],
    history: Any,
    *,
    context_sufficient: bool = True,
) -> str:
    """Frame JSON-escaped data so embedded headers/newlines cannot forge context.

    Chunks use id/text, or source/text for a future MEMORY context. History is
    explicitly non-evidence; Part E must put grounded memory facts in a chunk.
    """
    if not isinstance(query, str):
        raise TypeError("Query must be a string")
    if type(context_sufficient) is not bool:
        raise TypeError("Context sufficiency must be a boolean")
    lines = [f"CONTEXT_SUFFICIENT: {str(context_sufficient and bool(chunks)).lower()}"]
    for chunk in chunks:
        source = chunk.get("source", chunk.get("id"))
        if not isinstance(source, str) or not SOURCE_TAG.fullmatch(source):
            raise ValueError("Context source must be P01–P12 or MEMORY")
        text = chunk.get("text")
        if not isinstance(text, str):
            raise TypeError("Context text must be a string")
        lines.append(f"CHUNK [{source}] {json.dumps(text, ensure_ascii=False)}")
    request = "QUERY_JSON: " + json.dumps(query, ensure_ascii=False)
    request += "\nHISTORY_JSON: " + json.dumps(
        history, ensure_ascii=False, allow_nan=False
    )
    template = PROMPT_PATH.read_text(encoding="utf-8")
    return template.format(request=request, context="\n".join(lines))


def mock_llm(prompt: str) -> str:
    """Parse only framed Context and copy its first chunk; no encoder or network."""
    if not isinstance(prompt, str):
        raise TypeError("Prompt must be a string")
    if prompt.count("\n## Context\n") != 1 or prompt.count("\n## Constraint\n") != 1:
        return REFUSAL
    context = (
        prompt.split("\n## Context\n", 1)[1].split("\n## Constraint\n", 1)[0].strip()
    )
    lines = context.splitlines()
    if not lines or lines[0] != "CONTEXT_SUFFICIENT: true" or len(lines) < 2:
        return REFUSAL
    match = re.fullmatch(r"CHUNK \[(P(?:0[1-9]|1[0-2])|MEMORY)\] (.+)", lines[1])
    if not match:
        return REFUSAL
    try:
        text = json.loads(match.group(2))
    except json.JSONDecodeError:
        return REFUSAL
    if not isinstance(text, str) or not text.strip():
        return REFUSAL
    # Keep all original policy conditions; remove only the Markdown section title.
    text = re.sub(r"\A\s*## P\d{2}[^\n]*(?:\n|$)", "", text).strip()
    text = " ".join(text.split())
    if not text:
        return REFUSAL
    if len(text.split()) > 78:
        # Long future memory/tool chunks are shortened only at sentence boundaries.
        sentences = re.split(r"(?<=[.!?])\s+", text)
        selected = []
        for sentence in sentences:
            if len(" ".join([*selected, sentence]).split()) > 78:
                break
            selected.append(sentence)
        text = " ".join(selected)
        if not text:
            return REFUSAL
    return f"{text} [{match.group(1)}]"


def load_min_score(store: dict[str, Any], path: str | Path = THRESHOLD_PATH) -> float:
    """Require D6's explicit saved calibration bound to this exact section store."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            "Run D6 calibration/export before calling answer(query)"
        )
    calibration = json.loads(path.read_text(encoding="utf-8"))
    minimum = calibration.get("min_score")
    if (
        isinstance(minimum, bool)
        or not isinstance(minimum, (float, int))
        or not -1 <= minimum <= 1
        or calibration.get("store_sha256") != store_checksum(store)
        or calibration.get("comparison") != "top1 >= min_score"
    ):
        raise ValueError("Invalid/stale refusal threshold; rerun D6 explicitly")
    return float(minimum)


def answer_details(
    query: str,
    *,
    store: dict[str, Any] | None = None,
    min_score: float | None = None,
) -> dict[str, Any]:
    """Expose scores and sufficiency for evaluation; the default is saved D6 evidence."""
    store = load_store(STORE_PATH) if store is None else store
    minimum = load_min_score(store) if min_score is None else min_score
    if (
        isinstance(minimum, bool)
        or not isinstance(minimum, (int, float))
        or not -1 <= minimum <= 1
    ):
        raise ValueError("MIN_SCORE must be finite and between -1 and 1")
    chunks = retrieve(query, store=store)
    sufficient = chunks[0]["score"] >= minimum
    prompt = build_prompt(query, chunks, [], context_sufficient=sufficient)
    return {
        "query": query,
        "top1_id": chunks[0]["id"],
        "top1_score": chunks[0]["score"],
        "min_score": minimum,
        "sufficient": sufficient,
        "answer": mock_llm(prompt),
    }


def answer(query: str) -> str:
    """Retrieve, apply one evidence-selected MIN_SCORE, build prompt and call mock."""
    return answer_details(query)["answer"]
