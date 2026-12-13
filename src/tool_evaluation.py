"""E1 evidence and report helpers, independent of later agent/memory modules."""

import json
from typing import Any

from src import tools


def tool_evidence() -> dict[str, Any]:
    """Collect actual four-tool outputs and direct malformed/unknown-ID responses."""
    names = ("get_order_details", "check_delay_compensation", "predict_refund_risk")
    return {
        "normal": {name: getattr(tools, name)("ORD000266") for name in names},
        "invalid": {
            str(value): {name: getattr(tools, name)(value) for name in names}
            for value in ("ORD00026", "ORD999999", None)
        },
        "search": tools.search_policy("How long does a card refund take?"),
        "boundaries": [
            {"delay_min": delay, "compensation_inr": tools.compensation_amount(delay)}
            for delay in (-5, 29, 30, 59, 60)
        ],
        "limitations": "Synthetic eligibility only; risk flags require human review. No fitting or payments.",
    }


def markdown_table(rows: list[dict[str, Any]]) -> str:
    """Render a numerical table without an optional tabulate dependency."""
    if not rows:
        return "No records."
    columns = list(rows[0])

    def cell(value: Any) -> str:
        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    lines.extend(
        "| " + " | ".join(cell(row.get(key)) for key in columns) + " |" for row in rows
    )
    return "\n".join(lines)


def report_block(part: str, evidence: Any) -> str:
    """Render one complete E1 paste block while preserving measured values."""
    if part != "E1":
        raise ValueError("This helper renders E1 evidence only")
    body = "Executed inference-only notebook actions. No training, raw-data regeneration or payment action occurred.\n\n"
    body += markdown_table(evidence["boundaries"]) + "\n\n"
    body += "P01 boundary amounts describe synthetic eligibility, independently of model risk.\n\n"
    body += (
        "```json\n"
        + json.dumps(evidence, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n```"
    )
    body += "\n\nReview failed checks or unexpected answers before declaring this sub-part complete. Policy source citations do not establish policy applicability."
    return f"<!-- E1_RESULTS_START -->\n### E1 — Manual notebook results\n\n{body}\n<!-- E1_RESULTS_END -->"
