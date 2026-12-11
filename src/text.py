"""Deterministic ticket cleaning; imports never fit models or download corpora."""

import re

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_URL = re.compile(r"\b(?:https?://|www\.)\S+")
_ORDER_REFERENCE = re.compile(r"\border\s*#?\s*ord\d+\b|\bord\d+\b")
_MENTION = re.compile(r"(?<!\w)@\w+")
_HASHTAG = re.compile(r"(?<!\w)#\w+")
_NON_LETTER = re.compile(r"[^a-z\s]")
_STEMMER = PorterStemmer(mode=PorterStemmer.NLTK_EXTENSIONS)

# Complaint polarity matters; the remaining pinned sklearn list is unchanged.
NEGATION_WORDS = frozenset(
    {"no", "nor", "not", "never", "cannot", "neither", "without"}
)
STOP_WORDS = frozenset(ENGLISH_STOP_WORDS) - NEGATION_WORDS


def clean_text(s: str) -> list[str]:
    """Return lowercase alphabetic tokens, retaining stop words and word forms.

    Remove URLs, complete order references, mentions and whole hashtags before
    punctuation/digits, then explicitly tokenize. Normalize negative contractions
    during punctuation handling so "can't"/"won't" retain their polarity.
    Non-string input raises TypeError; blank or noise-only input returns [].
    English a-z tokenization is intentional for the supplied English corpus.
    """
    if not isinstance(s, str):
        raise TypeError("Ticket text must be a string")

    text = s.lower()
    text = _URL.sub(" ", text)
    text = _ORDER_REFERENCE.sub(" ", text)
    text = _MENTION.sub(" ", text)
    text = _HASHTAG.sub(" ", text)

    # Expand negatives before stripping apostrophes, including curly apostrophes.
    text = text.replace("\u2019", "'")
    text = re.sub(r"\bcan't\b", "can not", text)
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"n\u0027t\b", " not", text)
    return _NON_LETTER.sub(" ", text).split()


def preprocess(s: str) -> list[str]:
    """Remove English stop words, then Porter-stem each retained clean token."""
    return [_STEMMER.stem(token) for token in clean_text(s) if token not in STOP_WORDS]


def lightly_clean_text(s: str) -> str:
    """Return unstemmed clean text with stop words/negation for later embeddings.

    Original messages remain necessary for later order-ID extraction; neither
    this representation nor preprocess output preserves order references.
    """
    return " ".join(clean_text(s))
