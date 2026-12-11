"""Ticket cleaning and descriptive TF-IDF; imports never fit or download corpora."""

from collections import Counter
from collections.abc import Sequence
import math
import re
from typing import Any

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import (
    ENGLISH_STOP_WORDS,
    CountVectorizer,
    TfidfVectorizer,
)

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
TICKET_CATEGORIES = (
    "late_delivery",
    "wrong_or_missing_item",
    "payment_failure",
    "refund_status",
    "food_quality",
    "app_or_account",
)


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


def _preprocessed_tokens(document: Sequence[str]) -> list[str]:
    """Accept an explicit token sequence without changing C1 token boundaries."""
    if isinstance(document, (str, bytes)) or not isinstance(document, Sequence):
        raise TypeError("Each document must be a sequence of preprocessed tokens")
    tokens = list(document)
    if any(
        not isinstance(token, str)
        or not token
        or any(character.isspace() for character in token)
        for token in tokens
    ):
        raise ValueError("Tokens must be nonempty strings without whitespace")
    return tokens


def _token_corpus(corpus: Sequence[Sequence[str]]) -> list[list[str]]:
    if isinstance(corpus, (str, bytes)) or not isinstance(corpus, Sequence):
        raise TypeError("Corpus must be a sequence of token-sequence documents")
    return [_preprocessed_tokens(document) for document in corpus]


def make_text_vectorizers() -> dict[str, CountVectorizer | TfidfVectorizer]:
    """Construct unfitted word-unigram vectorizers for explicit C1 token lists.

    A module-level analyzer preserves single-character tokens and avoids a second
    tokenization/stemming pass. No vocabulary is learned by this factory.
    """
    return {
        "bow": CountVectorizer(analyzer=_preprocessed_tokens, lowercase=False),
        "tfidf": TfidfVectorizer(
            analyzer=_preprocessed_tokens,
            lowercase=False,
            smooth_idf=True,
            sublinear_tf=False,
            norm="l2",
        ),
    }


def fit_descriptive_text_matrices(corpus: Sequence[Sequence[str]]) -> dict[str, Any]:
    """MANUAL FITTING: learn full-corpus BoW/TF-IDF for C2 description only.

    Return each fitted vectorizer and its sparse matrix under bow/tfidf keys.
    Reject an empty corpus or all-empty documents before invoking fitting. This
    function writes nothing; never reuse its full-corpus vocabulary for C4.
    """
    documents = _token_corpus(corpus)
    if not documents or not any(documents):
        raise ValueError("Descriptive vectorizers require at least one token")
    vectorizers = make_text_vectorizers()
    return {
        name: {"vectorizer": vectorizer, "matrix": vectorizer.fit_transform(documents)}
        for name, vectorizer in vectorizers.items()
    }


def sparse_matrix_summary(matrix: Any) -> dict[str, int | float]:
    """Describe a sparse matrix without densifying; empty shapes use 0% zeros.

    Count actual nonzero cells, excluding explicitly stored zeros. The vocabulary
    size equals the column count for the C2 unigram vectorizers.
    """
    shape = getattr(matrix, "shape", None)
    if (
        shape is None
        or len(shape) != 2
        or not callable(getattr(matrix, "count_nonzero", None))
    ):
        raise TypeError("Expected a two-dimensional sparse matrix")
    rows, columns = map(int, shape)
    nonzero = int(matrix.count_nonzero())
    cells = rows * columns
    return {
        "rows": rows,
        "columns": columns,
        "vocabulary_size": columns,
        "nonzero_cells": nonzero,
        "zero_percentage": 100.0 * (1.0 - nonzero / cells) if cells else 0.0,
    }


def _document_index(documents: list[list[str]], doc_index: int) -> None:
    if isinstance(doc_index, bool) or not isinstance(doc_index, int):
        raise TypeError("doc_index must be an integer")
    # Permit index zero for an empty corpus so the specified zero case is usable.
    if doc_index < 0 or doc_index >= max(1, len(documents)):
        raise IndexError("doc_index is outside the corpus")


def _manual_tfidf_details(
    documents: list[list[str]], doc_index: int, term: str
) -> dict[str, int | float]:
    document = documents[doc_index] if documents else []
    count = document.count(term)
    frequency = sum(term in other for other in documents)
    tf = count / len(document) if document else 0.0
    idf = math.log(len(documents) / frequency) if frequency else 0.0
    return {
        "term_count": count,
        "document_length": len(document),
        "total_documents": len(documents),
        "document_frequency": frequency,
        "tf": tf,
        "idf": idf,
        "tfidf": tf * idf,
    }


def manual_tfidf_details(
    corpus: Sequence[Sequence[str]], doc_index: int, term: str
) -> dict[str, int | float]:
    """Expose count/length, document frequency, natural-log IDF and their product.

    Corpus contains already preprocessed token lists, including any empty
    documents in N. Match term exactly (case-sensitive, already stemmed); no
    further cleaning occurs. Empty/absent terms, empty documents and an empty
    corpus at index zero produce score zero. Reject invalid document indices.
    """
    documents = _token_corpus(corpus)
    _document_index(documents, doc_index)
    if not isinstance(term, str):
        raise TypeError("term must be a string")
    if any(character.isspace() for character in term):
        raise ValueError("term must be one preprocessed token")
    return _manual_tfidf_details(documents, doc_index, term)


def tfidf_manual(corpus: Sequence[Sequence[str]], doc_index: int, term: str) -> float:
    """Return (term count / document length) * ln(N / document frequency).

    Use the token-list and zero-case contracts of manual_tfidf_details; apply
    neither smoothing, an added IDF constant, nor vector normalization.
    """
    return float(manual_tfidf_details(corpus, doc_index, term)["tfidf"])


def top_manual_tfidf_terms(
    corpus: Sequence[Sequence[str]], doc_index: int, k: int = 5
) -> list[dict[str, str | int | float]]:
    """Rank unique document terms by descending manual score, then alphabetically."""
    documents = _token_corpus(corpus)
    _document_index(documents, doc_index)
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    terms = set(documents[doc_index]) if documents else set()
    rows = [
        {"term": term, **_manual_tfidf_details(documents, doc_index, term)}
        for term in terms
    ]
    return sorted(rows, key=lambda row: (-row["tfidf"], row["term"]))[:k]


def ticket_class_balance(
    categories: Sequence[str],
) -> list[dict[str, str | int | float]]:
    """Count exact category labels in brief order without fitting or changing rows.

    Accept a list/tuple of category strings, not raw text or a pandas Series.
    Reject missing/blank/unknown labels instead of silently excluding them.
    Retain zero-count categories; an empty input gives six zero-count rows with
    zero percentages. Do not deduplicate tickets or rebalance their labels.
    """
    if isinstance(categories, (str, bytes)) or not isinstance(categories, Sequence):
        raise TypeError("Categories must be a sequence of category strings")
    if any(
        not isinstance(category, str) or not category.strip() for category in categories
    ):
        raise ValueError(
            "Category labels must be nonempty strings without missing values"
        )
    unknown = sorted(set(categories) - set(TICKET_CATEGORIES))
    if unknown:
        raise ValueError(f"Unknown ticket categories: {', '.join(unknown)}")
    counts = Counter(categories)
    total = len(categories)
    return [
        {
            "category": category,
            "count": counts[category],
            "percentage": 100.0 * counts[category] / total if total else 0.0,
        }
        for category in TICKET_CATEGORIES
    ]
