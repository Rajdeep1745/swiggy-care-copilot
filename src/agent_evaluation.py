"""E2–E5 routing, validation, memory and scripted evidence; imports have no run side effects."""

import json
from typing import Any

from src.agent import run_agent
from src.memory import Memory
from src.tool_evaluation import markdown_table


SCRIPT = [
    "Hi, I am Aarav from Pune.",
    "My order ORD000266 was very late.",
    "Will I get any compensation for it?",
    "Also what is the refund timeline for UPI?",
    "Can I use two promo codes next time?",
    "How do I change my registered mobile number?",
    "Do Gold members get free delivery?",
    "The app freezes on the cart page.",
    "What is the cancellation fee after the restaurant accepts?",
    "Is Cash on Delivery allowed for a 2500 rupee order?",
    "Remind me which order I complained about and what is my name?",
    "What did I ask earlier about changing my number?",
]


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


def memory_evidence() -> dict[str, Any]:
    """Demonstrate retention, bounded views, identity extraction and isolation."""
    session = Memory()
    turns = [
        _turn(message, session)
        for message in (
            "Hi, I am Leela from Kochi.",
            "My order ORD000266 was late.",
            "Will I get compensation?",
            "What is my name and which order was it?",
        )
    ]
    recalled = session.recall("Which order was late?")
    # Stress only the history guard; do not add artificial semantic examples.
    guard = Memory()
    guard.buffer = [{"role": "user", "text": "word " * 151}]
    oversized_words = sum(
        len(row["text"].split()) for row in guard.history_for_prompt()
    )
    guard.buffer.append({"role": "AI", "text": "A recent reply."})
    return {
        "turns": turns,
        "key_facts": dict(session.key_facts),
        "recall_after_four_turns": recalled,
        "full_messages": len(session.buffer),
        "vectors": len(session.vector_memory),
        "oversized_newest_view_words": oversized_words,
        "view_after_short_reply": guard.history_for_prompt(),
        "fresh_session_facts": dict(Memory().key_facts),
        "refusal_storage": "Recorded both sides; whitespace-only turns have no vector. Malformed IDs do not update facts.",
    }


def scripted_evidence() -> dict[str, Any]:
    """Run the exact twelve-turn transcript once in one new session."""
    session = Memory()
    turns = [_turn(message, session) for message in SCRIPT]
    third, eleventh, twelfth = (turns[index] for index in (2, 10, 11))
    checks = {
        "turn_3_remembered_order": all(
            value in third["answer"] for value in ("ORD000266", "104", "100")
        ),
        "turn_11_key_facts": all(
            value in eleventh["answer"] for value in ("ORD000266", "Aarav")
        ),
        "turn_11_older_messages_omitted": eleventh["memory"]["older_messages_omitted"],
        "turn_12_top_recall_is_6": bool(
            twelfth["memory"]["recalled"]
            and twelfth["memory"]["recalled"][0]["turn"] == 6
        ),
        "turn_12_answer": "turn 6" in twelfth["answer"]
        and "registered mobile number" in twelfth["answer"],
        "all_history_within_150": all(
            row["memory"]["history_words"] <= 150 for row in turns
        ),
    }
    return {
        "turns": turns,
        "checks": checks,
        "full_messages": len(session.buffer),
        "vectors": len(session.vector_memory),
        "key_facts": dict(session.key_facts),
        "memory_sources": {
            "turn_3": "key_facts.order_id then fresh order tools",
            "turn_11": "key_facts",
            "turn_12": "manual-cosine vector recall",
        },
    }


def report_block(part: str, evidence: Any) -> str:
    """Render the complete routing/validation evidence block with no phase-gate claim."""
    if part not in {"E2", "E3", "E4", "E5"}:
        raise ValueError("This helper currently renders E2–E5 evidence only")
    body = "Executed inference-only notebook actions. No training, raw-data regeneration or payment action occurred.\n\n"
    if part == "E4":
        body += markdown_table(evidence["recall_after_four_turns"]) + "\n\n"
        body += "Recall scores rank prior user turns; full-message and vector counts describe retention, not prompt-view size.\n\n"
    else:
        turns = evidence["turns"] if part == "E5" else evidence
        body += (
            markdown_table(
                [
                    {
                        "turn": index,
                        "message": row["message"],
                        "tools": ", ".join(row["tools_called"]),
                        "history_words": row["memory"]["history_words"],
                        "older_messages_omitted": row["memory"][
                            "older_messages_omitted"
                        ],
                    }
                    for index, row in enumerate(turns, 1)
                ]
            )
            + "\n\n"
        )
        body += "History words measure the prior-turn view; omitted messages remain in full memory. Empty traces mean no action tool ran.\n\n"
    if part == "E5":
        passed = sum(evidence["checks"].values())
        body += f"Recorded {passed}/{len(evidence['checks'])} scripted checks as passing. Turn 3 uses the remembered ID followed by current tools; turn 11 uses key facts; turn 12 uses scored vector recall. These are separate memory outcomes.\n\n"
    body += (
        "```json\n"
        + json.dumps(evidence, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n```"
    )
    body += "\n\nReview failed checks or unexpected answers before declaring this sub-part complete. Policy source citations do not establish policy applicability."
    return f"<!-- {part}_RESULTS_START -->\n### {part} — Manual notebook results\n\n{body}\n<!-- {part}_RESULTS_END -->"
