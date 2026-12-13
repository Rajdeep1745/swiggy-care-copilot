"""E4: session-local facts, bounded prompt history and manual-cosine recall."""

import re
from typing import Any

from src.embeddings import encode_texts
from src.policy_vectors import cosine_sim, policy_revision
from src.tools import ORDER_CANDIDATE, ORDER_ID

MAX_CONTEXT_TOKENS = 150


class Memory:
    """Retain complete turns while exposing a bounded recent-message suffix."""

    def __init__(self) -> None:
        self.buffer: list[dict[str, str]] = []
        self.key_facts: dict[str, str] = {}
        self.vector_memory: list[dict[str, Any]] = []
        self.turn_count = 0

    def update_facts(self, text: str) -> None:
        """Extract supplied identity and exact valid IDs without erasing old facts."""
        name = re.search(
            r"\b(?:I am|My name is)\s+([A-Za-z][A-Za-z' -]*?)(?=\s+from\b|[.!?,]|$)",
            text,
            re.IGNORECASE,
        )
        city = re.search(
            r"\bfrom\s+([A-Za-z][A-Za-z' -]*)(?=[.!?,]|$)", text, re.IGNORECASE
        )
        if name and name[1].strip():
            self.key_facts["name"] = name[1].strip()
        if city and city[1].strip():
            self.key_facts["city"] = city[1].strip()
        for candidate in ORDER_CANDIDATE.findall(text):
            if ORDER_ID.fullmatch(candidate):
                self.key_facts["order_id"] = candidate

    def history_for_prompt(self) -> list[dict[str, str]]:
        """Return the newest contiguous whole-message suffix within 150 words.

        Stop at the first message that would exceed the budget. An oversized
        newest message therefore produces an empty view; full storage survives.
        """
        selected = []
        count = 0
        for message in reversed(self.buffer):
            size = len(message["text"].split())
            if count + size > MAX_CONTEXT_TOKENS:
                break
            selected.append(dict(message))
            count += size
        return list(reversed(selected))

    def recall(self, query: str, k: int = 2) -> list[dict[str, Any]]:
        """Rank previous original user turns by cosine; ties prefer earlier turns."""
        if type(k) is not int or k < 1:
            raise ValueError("k must be a positive integer")
        if not isinstance(query, str) or not query.strip() or not self.vector_memory:
            return []
        vector = encode_texts([query], revision=policy_revision())[0]
        records = [
            {
                "turn": row["turn"],
                "text": row["text"],
                "score": cosine_sim(vector, row["vector"]),
            }
            for row in self.vector_memory
        ]
        return sorted(records, key=lambda row: (-row["score"], row["turn"]))[:k]

    def record(self, message: str, answer: str) -> None:
        """Append both sides after recall; whitespace refusals have no embedding."""
        vector = (
            encode_texts([message], revision=policy_revision())[0]
            if message.strip()
            else None
        )
        self.turn_count += 1
        self.buffer.extend(
            [{"role": "user", "text": message}, {"role": "AI", "text": answer}]
        )
        if vector is not None:
            self.vector_memory.append(
                {"turn": self.turn_count, "text": message, "vector": vector}
            )
