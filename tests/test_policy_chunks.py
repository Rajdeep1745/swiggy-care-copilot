"""D1 contracts use the immutable supplied handbook and isolated inputs."""

import math

import pytest

from src.policy_chunks import (
    boundary_examples,
    fixed_chunks,
    overlapping_policies,
    read_handbook,
    section_chunks,
)


def test_sections_are_exact_lossless_source_slices():
    source = read_handbook()
    chunks = section_chunks(source)
    assert [chunk["id"] for chunk in chunks] == [f"P{i:02d}" for i in range(1, 13)]
    assert all(
        chunk["text"] == source[chunk["start"] : chunk["end"]] for chunk in chunks
    )
    assert "".join(chunk["text"] for chunk in chunks) == source[chunks[0]["start"] :]
    assert all(left["end"] == right["start"] for left, right in zip(chunks, chunks[1:]))


def test_fixed_chunks_cover_whole_handbook_and_real_midword_examples():
    source = read_handbook()
    chunks = fixed_chunks(source)
    assert len(chunks) == math.ceil(len(source) / 200)
    assert "".join(chunk["text"] for chunk in chunks) == source
    assert all(len(chunk["text"]) == 200 for chunk in chunks[:-1])
    assert 0 < len(chunks[-1]["text"]) <= 200
    for chunk in boundary_examples(source):
        start, end = chunk["start"], chunk["end"]
        assert chunk["text"] == source[start:end]
        assert (
            start > 0 and source[start - 1].isalnum() and source[start].isalnum()
        ) or (end < len(source) and source[end - 1].isalnum() and source[end].isalnum())


def test_overlap_uses_intervals_and_excludes_touching_boundaries():
    sections = [
        {"id": "P01", "start": 10, "end": 20},
        {"id": "P02", "start": 20, "end": 40},
    ]
    assert overlapping_policies({"start": 0, "end": 10}, sections) == []
    assert overlapping_policies({"start": 19, "end": 21}, sections) == ["P01", "P02"]
    assert overlapping_policies({"start": 20, "end": 40}, sections) == ["P02"]


@pytest.mark.parametrize(
    "text", ["", "## P01 only", read_handbook().replace("## P12", "## P11")]
)
def test_bad_section_ids_rejected(text):
    with pytest.raises(ValueError):
        section_chunks(text)


@pytest.mark.parametrize("size", [0, -1, True, 1.5])
def test_invalid_fixed_size(size):
    with pytest.raises(ValueError):
        fixed_chunks("abc", size)


def test_fixed_tail_and_empty_input():
    assert [chunk["text"] for chunk in fixed_chunks("abcde", 2)] == ["ab", "cd", "e"]
    assert fixed_chunks("") == []
