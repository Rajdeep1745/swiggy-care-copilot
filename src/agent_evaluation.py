"""Part E care evaluation; imports never execute conversations or train models."""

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


SCENARIOS = [
    ("ORD000266 was delivered so late, what do I get?", 30, 134, 104, 100),
    ("Order ORD000047 arrived late", 41, 99, 58, 50),
    ("ORD000009 reached after a long wait", 37, 67, 30, 50),
    ("ORD000001 was a bit late", 31, 60, 29, 0),
    ("ORD000002 was fine, just checking the status", 29, 37, 8, 0),
    ("ORD999999 never reached me", None, None, None, None),
    ("Where is ORD00026?", None, None, None, None),
    ("How long does a card refund take?", None, None, None, None),
]


RATIONALE = [
    "Used one deterministic orchestrator for four tightly scoped, read-only tools.",
    "Kept validation and tool ordering inspectable in one rule table.",
    "Reused a small editable handbook and the existing trained classifiers.",
    "Kept session facts, recent history and semantic recall within one local memory object.",
    "Independent specialists would be useful for larger workflows with distinct ownership or access controls.",
    "An intake specialist would validate IDs and hand off raw text, classification and confidence.",
    "An order specialist would return validated order details, compensation eligibility and risk probability.",
    "A policy specialist would return ranked source text, citation IDs and sufficiency to a response coordinator.",
    "Handoffs would retain session identity and action traces; high-risk decisions would require human review.",
    "These specialist roles remain hypothetical; no multi-agent architecture or live refund action was implemented.",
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


def scenario_evidence() -> dict[str, Any]:
    """Collect all eight fresh-session scenarios and compare exact requirements."""
    turns, table = [], []
    for number, (message, promised, actual, delay, amount) in enumerate(SCENARIOS, 1):
        result = _turn(message, Memory())
        turns.append(result)
        observations = {row["action"]: row["observation"] for row in result["trace"]}
        details = observations.get("get_order_details", {})
        compensation = observations.get("check_delay_compensation", {})
        actions = result["tools_called"]
        if number <= 5:
            matched = (
                actions[:3]
                == [
                    "get_order_details",
                    "check_delay_compensation",
                    "predict_refund_risk",
                ]
                and details.get("promised_eta_min") == promised
                and details.get("actual_delivery_min") == actual
                and compensation.get("delay_min") == delay
                and compensation.get("compensation_inr") == amount
                and compensation.get("policy_id") == "P01"
                and "[P01]" in result["answer"]
            )
        elif number == 6:
            matched = actions == ["get_order_details"] and "error" in details
        elif number == 7:
            matched = actions == []
        else:
            matched = actions == ["search_policy"] and "[P02]" in result["answer"]
        table.append(
            {
                "scenario": number,
                "message": message,
                "tools": ", ".join(actions),
                "promised": details.get("promised_eta_min"),
                "actual": details.get("actual_delivery_min"),
                "delay_min": compensation.get("delay_min"),
                "compensation_inr": compensation.get("compensation_inr"),
                "policy_id": compensation.get(
                    "policy_id", "P02" if "[P02]" in result["answer"] else None
                ),
                "expected_delay": delay,
                "expected_inr": amount,
                "expected": (
                    "P01 order calculation"
                    if number <= 5
                    else (
                        "lookup only; not found"
                        if number == 6
                        else (
                            "zero tools; malformed"
                            if number == 7
                            else "search only; P02 5–7 business days"
                        )
                    )
                ),
                "match": bool(matched),
            }
        )
    return {
        "table": table,
        "turns": turns,
        "all_matched": all(row["match"] for row in table),
    }


def report_block(part: str, evidence: Any) -> str:
    """Render the complete routing/validation evidence block with no phase-gate claim."""
    if part == "E7":
        body = "\n".join(RATIONALE)
        body += "\n\nPart E gate remains pending independent evidence review."
        return f"<!-- E7_RESULTS_START -->\n### E7 — Manual notebook results\n\n{body}\n<!-- E7_RESULTS_END -->"
    if part not in {"E2", "E3", "E4", "E5", "E6"}:
        raise ValueError("This helper currently renders E2–E6 evidence only")
    body = "Executed inference-only notebook actions. No training, raw-data regeneration or payment action occurred.\n\n"
    if part == "E4":
        body += markdown_table(evidence["recall_after_four_turns"]) + "\n\n"
        body += "Recall scores rank prior user turns; full-message and vector counts describe retention, not prompt-view size.\n\n"
    elif part == "E6":
        body += markdown_table(evidence["table"]) + "\n\n"
        passed = sum(row["match"] for row in evidence["table"])
        body += f"Matched {passed}/8 prescribed scenarios. Order rows compare actual times and P01 amounts; refusal rows check action counts; the card-refund row checks P02 separately.\n\n"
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
