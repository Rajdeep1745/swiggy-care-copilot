"""E2 session interface; semantic vector memory is added and reviewed at E4."""

import re
from typing import Any

from src.tools import ORDER_CANDIDATE, ORDER_ID

MAX_CONTEXT_TOKENS = 150


class Memory:
    """Retain complete turns while exposing a bounded recent-message suffix."""

    def __init__(self) -> None:
        self.buffer: list[dict[str, str]] = []
        self.key_facts: dict[str, str] = {}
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
        """Return no semantic matches until the E4 vector index is implemented.

        This E2 interface supports routing and fact/history context only. It does
        not claim semantic recall; E4 supplies embeddings and manual cosine.
        """
        if type(k) is not int or k < 1:
            raise ValueError("k must be a positive integer")
        return []

    def record(self, message: str, answer: str) -> None:
        """Retain completed user/AI turns without generating semantic vectors yet."""
        self.turn_count += 1
        self.buffer.extend(
            [{"role": "user", "text": message}, {"role": "AI", "text": answer}]
        )
