"""E2–E4: deterministic routing with grounded mock responses and local memory."""

import json
import re
from typing import Any

from src import tools
from src.llm import build_prompt, mock_llm
from src.memory import Memory
from src.policy_chunks import read_handbook, section_chunks
from src.text import classify_ticket, lightly_clean_text


def order_candidates(message: str) -> list[str]:
    """Extract valid and malformed ORD tokens before ticket cleaning."""
    return tools.ORDER_CANDIDATE.findall(message)


def _policy_question(text: str, category: str | None) -> bool:
    terms = (
        r"\b(refund|upi|card|promo|code|mobile|number|gold|member|app|cancel|cash|"
        r"delivery|policy|escalat|payment|missing|wrong|cold|stale|spilled|food)"
    )
    question = bool(re.search(r"\?|\b(how|what|can|do|does|is|will|when)\b", text))
    return bool(re.search(terms, text)) and (
        question
        or category
        in {
            "payment_failure",
            "app_or_account",
            "refund_status",
            "food_quality",
            "wrong_or_missing_item",
            "late_delivery",
        }
    )


def run_agent(message: str, session: Memory) -> dict[str, Any]:
    """Perceive, validate, act in order and answer from framed tool/memory context."""
    if not isinstance(message, str) or not isinstance(session, Memory):
        raise TypeError("Provide a string message and a Memory session")
    candidates = order_candidates(message)
    invalid = any(not tools.ORDER_ID.fullmatch(value) for value in candidates)
    history = session.history_for_prompt()
    metadata = {
        "history": history,
        "history_words": sum(len(row["text"].split()) for row in history),
        "older_messages_omitted": len(history) < len(session.buffer),
        "history_measurement": "prior-turn view passed to prompt",
        "recalled": [],
        "prompt_used": False,
    }
    trace = []

    def finish(answer: str) -> dict[str, Any]:
        session.record(message, answer)
        return {
            "answer": answer,
            "trace": trace,
            "memory": metadata,
            "perception": perception,
        }

    perception = {
        "raw_text": message,
        "order_candidates": candidates,
        "category": None,
        "confidence": None,
    }
    if not message.strip() or invalid:
        metadata["history_measurement"] = "available view; no prompt used"
        return finish(
            "Please provide a nonempty message and an order ID in the format ORD followed by six digits."
        )
    if lightly_clean_text(message):
        category, confidence = classify_ticket(message)
        perception.update(category=category, confidence=confidence)
    session.update_facts(message)
    recalled = session.recall(message)
    metadata["recalled"] = recalled
    text = message.lower()
    fact_question = bool(
        re.search(r"my name|which order|remember my|where am i from", text)
    )
    recall_question = bool(
        re.search(r"earlier|previously|what did i ask|what did i say", text)
    )
    followup = bool(re.search(r"late|lateness|compensat|credit|long wait", text))
    policy = _policy_question(text, perception["category"])
    # Identity/recall questions do not perform order actions without an explicit ID.
    order_ids = (
        list(dict.fromkeys(candidates))
        if candidates
        else (
            [session.key_facts.get("order_id")]
            if followup
            and not fact_question
            and not recall_question
            and session.key_facts.get("order_id")
            else []
        )
    )

    def call(name: str, value: str, reason: str) -> dict[str, Any]:
        observation = getattr(tools, name)(value)
        trace.append(
            {
                "thought": reason,
                "action": name,
                "action_input": {
                    "query" if name == "search_policy" else "order_id": value
                },
                "observation": observation,
            }
        )
        return observation

    chunks = []
    sufficient = True
    if order_ids:
        for order_id in order_ids:
            details = call(
                "get_order_details",
                order_id,
                "Validate order existence before other actions.",
            )
            if "error" in details:
                metadata["history_measurement"] = "available view; no prompt used"
                return finish(f"Sorry, {details['error']} Please check the order ID.")
            compensation = call(
                "check_delay_compensation",
                order_id,
                "Apply P01 regardless of ticket category.",
            )
            risk = call(
                "predict_refund_risk",
                order_id,
                "Provide proactive risk review separately from compensation.",
            )
            handbook = {
                row["id"]: row["text"].split("\n", 1)[1].strip()
                for row in section_chunks(read_handbook())
            }
            chunks.append(
                {
                    "id": "P01",
                    "text": (
                        f"Order {order_id} had a delay of {compensation['delay_min']} minutes. "
                        f"Calculated synthetic wallet credit eligibility: INR {compensation['compensation_inr']}. "
                        "This calculation does not issue a payment. " + handbook["P01"]
                    ),
                }
            )
            chunks.append(
                {"id": "MEMORY", "text": json.dumps({"order": details, "risk": risk})}
            )
        if policy:
            found = call(
                "search_policy",
                message,
                "Retrieve policy context for the mixed order/policy request.",
            )
            chunks.extend(found.get("results", []))
    elif fact_question:
        facts = session.key_facts
        chunks = [
            {
                "id": "MEMORY",
                "text": (
                    f"Recorded name: {facts.get('name', 'not supplied')}. "
                    f"Recorded order: {facts.get('order_id', 'not supplied')}. "
                    f"Recorded city: {facts.get('city', 'not supplied')}."
                ),
            }
        ]
    elif recall_question:
        chunks = (
            [
                {
                    "id": "MEMORY",
                    "text": (
                        f"Recalled turn {recalled[0]['turn']}: {recalled[0]['text']}"
                    ),
                }
            ]
            if recalled
            else []
        )
    elif policy:
        found = call(
            "search_policy",
            message,
            "Answer policy questions through D6 retrieval and sufficiency.",
        )
        # Supporting Context must not change the tool's recorded observation.
        chunks = list(found.get("results", []))
        sufficient = found.get("sufficient", False)
    elif re.search(r"\b(hi|hello|i am|my name is)\b", text):
        chunks = [
            {
                "id": "MEMORY",
                "text": (
                    f"Hello. Recorded name: {session.key_facts.get('name', 'not supplied')}. "
                    f"Recorded city: {session.key_facts.get('city', 'not supplied')}."
                ),
            }
        ]
    prompt_history = {
        "key_facts": dict(session.key_facts),
        "buffer": history,
        "recalled": recalled,
    }
    # Include exact observations as supporting Context without changing the first source.
    if trace:
        chunks.append({"id": "MEMORY", "text": json.dumps({"tool_results": trace})})
    prompt = build_prompt(
        message, chunks, prompt_history, context_sufficient=sufficient
    )
    metadata["prompt_used"] = True
    return finish(mock_llm(prompt))
