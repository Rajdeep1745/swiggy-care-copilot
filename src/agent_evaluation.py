"""E2/E3 routing and validation evidence; imports never execute conversations."""

import json
from typing import Any

from src.agent import run_agent
from src.memory import Memory
from src.tool_evaluation import markdown_table


def _turn(message: str, session: Memory) -> dict[str, Any]:
    result = run_agent(message, session)
    return {
        "turn": session.turn_count,
        "message": message,
        "tools_called": [row["action"] for row in result["trace"]],
        **result,
    }


def routing_evidence() -> list[dict[str, Any]]:
    """Exercise representative routing paths in independent sessions."""
    return [
        _turn(message, Memory())
        for message in (
            "ORD000002 was fine, just checking the status",
            "How long does a card refund take?",
            "What is my name?",
            "Hello, my name is Mira from Jaipur.",
            "Explain lunar geology.",
        )
    ]


def validation_evidence() -> list[dict[str, Any]]:
    """Collect refusals, punctuation handling and malformed-ID precedence."""
    results = [
        _turn(message, Memory())
        for message in (
            "Where is ORD00026?",
            "",
            "   ",
            "ORD999999 never reached me",
            "Check (ORD000002).",
            "ORD000002 and ORD00026",
            "ORD0000027",
            "ORDABC123",
            "ord000002",
        )
    ]
    session = Memory()
    _turn("My order ORD000266 was late.", session)
    results.append(_turn("Where is ORD00026?", session))
    return results


def report_block(part: str, evidence: Any) -> str:
    """Render the complete routing/validation evidence block with no phase-gate claim."""
    if part not in {"E2", "E3"}:
        raise ValueError("This helper currently renders E2/E3 evidence only")
    body = "Executed inference-only notebook actions. No training, raw-data regeneration or payment action occurred.\n\n"
    body += (
        markdown_table(
            [
                {
                    "turn": index,
                    "message": row["message"],
                    "tools": ", ".join(row["tools_called"]),
                    "history_words": row["memory"]["history_words"],
                    "older_messages_omitted": row["memory"]["older_messages_omitted"],
                }
                for index, row in enumerate(evidence, 1)
            ]
        )
        + "\n\n"
    )
    body += "History words measure the prior-turn view; omitted messages remain in full memory. Empty traces mean no action tool ran.\n\n"
    body += (
        "```json\n"
        + json.dumps(evidence, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n```"
    )
    body += "\n\nReview failed checks or unexpected answers before declaring this sub-part complete. Policy source citations do not establish policy applicability."
    return f"<!-- {part}_RESULTS_START -->\n### {part} — Manual notebook results\n\n{body}\n<!-- {part}_RESULTS_END -->"
