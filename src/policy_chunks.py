"""D1: lossless handbook chunking with source offsets for overlap evaluation."""

from pathlib import Path
import re
from typing import Any

from src.data import PROJECT_ROOT

POLICY_PATH = PROJECT_ROOT / "data/raw/policies.md"
HEADER = re.compile(r"^## (P\d{2})\b[^\n]*", re.MULTILINE)


def read_handbook(path: str | Path = POLICY_PATH) -> str:
    """Read canonical UTF-8 with universal newlines; offsets refer to this string."""
    return Path(path).read_text(encoding="utf-8")


def section_chunks(text: str) -> list[dict[str, Any]]:
    """Return each complete policy, including heading and trailing whitespace."""
    if not isinstance(text, str):
        raise TypeError("Handbook text must be a string")
    headers = list(HEADER.finditer(text))
    ids = [match.group(1) for match in headers]
    if ids != [f"P{number:02d}" for number in range(1, 13)]:
        raise ValueError("Handbook must contain P01–P12 exactly once, in order")
    chunks = []
    for index, match in enumerate(headers):
        start = match.start()
        end = headers[index + 1].start() if index + 1 < len(headers) else len(text)
        chunks.append(
            {"id": match.group(1), "text": text[start:end], "start": start, "end": end}
        )
    return chunks


def fixed_chunks(text: str, size: int = 200) -> list[dict[str, Any]]:
    """Slice the entire handbook without overlap, stripping or dropped characters."""
    if not isinstance(text, str):
        raise TypeError("Handbook text must be a string")
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise ValueError("Chunk size must be a positive integer")
    return [
        {
            "id": f"F{index + 1:03d}",
            "text": text[start : start + size],
            "start": start,
            "end": min(start + size, len(text)),
        }
        for index, start in enumerate(range(0, len(text), size))
    ]


def overlapping_policies(
    chunk: dict[str, Any], sections: list[dict[str, Any]]
) -> list[str]:
    """Associate a fixed chunk by nonempty intersection of half-open intervals."""
    return [
        section["id"]
        for section in sections
        if chunk["start"] < section["end"] and section["start"] < chunk["end"]
    ]


def boundary_examples(text: str, count: int = 3) -> list[dict[str, Any]]:
    """Find actual mid-word cuts, with neighbouring characters as evidence."""
    examples = []
    for chunk in fixed_chunks(text):
        start, end = chunk["start"], chunk["end"]
        cuts = []
        if start > 0 and text[start - 1].isalnum() and text[start].isalnum():
            cuts.append("begins inside a word")
        if end < len(text) and text[end - 1].isalnum() and text[end].isalnum():
            cuts.append("ends inside a word")
        if cuts:
            examples.append(
                {
                    **chunk,
                    "boundary": "; ".join(cuts),
                    "left_neighbour": text[max(0, start - 15) : start],
                    "right_neighbour": text[end : end + 15],
                }
            )
        if len(examples) == count:
            break
    if len(examples) < count:
        raise ValueError("Not enough mid-word chunks for the requested examples")
    return examples
