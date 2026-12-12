"""D6: one score threshold, explicit evaluation-set selection and honest refusals."""

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.rag import retrieve, store_checksum, validate_store
from src.rag_evaluation import QUESTIONS

OUT_OF_SCOPE = (
    "What is the capital of Australia?",
    "Recommend a good laptop under 60000 rupees",
    "How do I invest in mutual funds?",
)


def calibrate_refusal(store: dict[str, Any]) -> dict[str, Any]:
    """Reject all three unrelated queries with the smallest representable cutoff.

    This deliberately uses the supplied evaluation questions, not a held-out
    calibration set. It never modifies queries, rankings or scores by identity.
    """
    validate_store(store)
    rows = []
    for query, expected in [*QUESTIONS, *((query, None) for query in OUT_OF_SCOPE)]:
        top = retrieve(query, k=1, store=store)[0]
        rows.append(
            {
                "query": query,
                "expected": expected,
                "top1_id": top["id"],
                "top1_score": top["score"],
            }
        )
    maximum = max(row["top1_score"] for row in rows if row["expected"] is None)
    minimum = float(np.nextafter(np.float64(maximum), np.float64(np.inf)))
    if minimum > 1:
        raise ValueError("A cosine of 1 for an unrelated query leaves no valid cutoff")
    return {
        "schema_version": 1,
        "min_score": minimum,
        "comparison": "top1 >= min_score",
        "max_out_of_scope_score": maximum,
        "store_sha256": store_checksum(store),
        "selection": "next float64 above maximum of the three supplied unrelated scores",
        "limitation": "Selected on the supplied evaluation set; no independent generalization claim.",
        "scores": rows,
    }


def save_calibration(calibration: dict[str, Any], path: str | Path) -> Path:
    """Export once, without replacing prior reviewed evidence."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(calibration, output, indent=2, ensure_ascii=False, allow_nan=False)
        output.write("\n")
    return path


def evaluate_answers(
    store: dict[str, Any], calibration: dict[str, Any]
) -> dict[str, Any]:
    from src.llm import REFUSAL, answer_details

    if calibration["store_sha256"] != store_checksum(store):
        raise ValueError("Threshold was selected for a different section store")
    rows = []
    for query, expected in [*QUESTIONS, *((query, None) for query in OUT_OF_SCOPE)]:
        result = answer_details(query, store=store, min_score=calibration["min_score"])
        result["expected"] = expected
        result["refused"] = result["answer"] == REFUSAL
        result["correct_citation"] = expected is not None and result["answer"].endswith(
            f"[{expected}]"
        )
        rows.append(result)
    return {
        "min_score": calibration["min_score"],
        "rows": rows,
        "correct_policy_count": sum(row["correct_citation"] for row in rows[:12]),
        "false_refusal_count": sum(row["refused"] for row in rows[:12]),
        "correct_refusal_count": sum(row["refused"] for row in rows[12:]),
        "wrong_policy_count": sum(
            not row["correct_citation"] and not row["refused"] for row in rows[:12]
        ),
    }
