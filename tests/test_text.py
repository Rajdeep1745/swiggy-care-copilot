"""C1 contracts only: no vectorizer/model fitting or corpus downloads."""

import hashlib
import re

import pytest

from src.data import PROJECT_ROOT, read_tickets
from src.text import clean_text, lightly_clean_text, preprocess


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("LATE order #ORD000123!!! 42", ["late"]),
        ("ORDER #ord000123 ORD000456 order ORD000789 late", ["late"]),
        (
            "refund https://help.example.com/123?q=abc @support #worstservice",
            ["refund"],
        ),
        ("refund www.example.com/123 #late_delivery @care_team", ["refund"]),
        ("incomplete order delivered", ["incomplete", "order", "delivered"]),
        ("A1B...cold-food", ["a", "b", "cold", "food"]),
        ("", []),
        (" \n\t ", []),
        ("123 ! #complaint @help https://example.com", []),
        ("caf\u00e9", ["caf"]),
    ],
)
def test_ordered_cleaning(text, expected):
    assert clean_text(text) == expected


@pytest.mark.parametrize("value", [None, 123, [], {}, float("nan")])
@pytest.mark.parametrize("function", [clean_text, preprocess, lightly_clean_text])
def test_non_strings_are_rejected(value, function):
    with pytest.raises(TypeError, match="must be a string"):
        function(value)


def test_stop_words_then_stemming_and_unstemmed_embedding_text():
    text = "The quality was not good and I was promised a refund"
    assert preprocess(text) == ["qualiti", "not", "good", "promis", "refund"]
    assert (
        lightly_clean_text(text)
        == "the quality was not good and i was promised a refund"
    )
    assert clean_text(text) == lightly_clean_text(text).split()


@pytest.mark.parametrize("text", ["can't", "won't", "isn't", "hasn\u2019t", "don't"])
def test_negative_contractions_keep_not(text):
    assert "not" in clean_text(text)
    assert "not" in preprocess(text)


def test_explicit_negation_survives_stop_word_removal():
    tokens = preprocess("no nor not never cannot neither without")
    assert tokens == ["no", "nor", "not", "never", "cannot", "neither", "without"]


def test_all_900_tickets_preserve_rows_and_raw_bytes():
    source = PROJECT_ROOT / "data/raw/tickets.csv"
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    tickets = read_tickets(source)
    original = tickets.copy(deep=True)
    assert len(tickets) == 900
    assert tickets["ticket_id"].is_unique
    for text in tickets["ticket_text"]:
        cleaned = clean_text(text)
        processed = preprocess(text)
        assert cleaned and processed
        assert all(re.fullmatch(r"[a-z]+", token) for token in cleaned + processed)
        assert not any(
            token in {"http", "https", "www", "ord", "support", "worstservice"}
            for token in cleaned
        )
        assert clean_text(text) == cleaned
        assert preprocess(text) == processed
        assert lightly_clean_text(text) == " ".join(cleaned)
    assert tickets.equals(original)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before
