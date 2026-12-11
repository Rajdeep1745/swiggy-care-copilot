"""Ticket preprocessing and classification; imports never fit or download corpora."""

from collections import Counter
from collections.abc import Sequence
import hashlib
import io
import json
import math
from pathlib import Path
import re
from typing import Any

import joblib
from nltk.stem import PorterStemmer
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import (
    ENGLISH_STOP_WORDS,
    CountVectorizer,
    TfidfVectorizer,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data import PROJECT_ROOT, require_columns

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


def _validate_ticket_rows(tickets: pd.DataFrame) -> None:
    require_columns(tickets, ("ticket_id", "ticket_text", "category"))
    if tickets.empty:
        raise ValueError("Ticket table must be nonempty")
    for column in ("ticket_id", "ticket_text"):
        if (
            not tickets[column]
            .map(lambda value: isinstance(value, str) and bool(value.strip()))
            .all()
        ):
            raise ValueError(f"{column} must contain nonempty strings")
    if not tickets["ticket_id"].is_unique:
        raise ValueError("ticket_id values must be unique")
    ticket_class_balance(tickets["category"].tolist())


def split_tickets(tickets: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create the fixed seed-42 stratified 80/20 split without fitting anything.

    Preserve all source columns. Return independent train/test frames in
    sklearn's deterministic split order, based on the saved source row order.
    """
    _validate_ticket_rows(tickets)
    if set(tickets["category"]) != set(TICKET_CATEGORIES):
        raise ValueError("Ticket split requires all six categories")
    train_positions, test_positions = train_test_split(
        np.arange(len(tickets)),
        test_size=0.2,
        random_state=42,
        stratify=tickets["category"],
    )
    return (
        tickets.iloc[train_positions].reset_index(drop=True).copy(),
        tickets.iloc[test_positions].reset_index(drop=True).copy(),
    )


def make_ticket_classifier() -> Pipeline:
    """Construct a fresh, unfitted C4 pipeline; never reuse C2 vocabularies.

    Use the importable C1 tokenizer and word unigrams/bigrams. Learn vocabulary,
    IDF and logistic coefficients only when the complete pipeline is fitted.
    """
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    tokenizer=preprocess,
                    token_pattern=None,
                    lowercase=False,
                    ngram_range=(1, 2),
                    smooth_idf=True,
                    sublinear_tf=False,
                    norm="l2",
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    C=1.0,
                    solver="lbfgs",
                    max_iter=2000,
                    random_state=42,
                ),
            ),
        ]
    )


def _ticket_table_hash(tickets: pd.DataFrame) -> str:
    rows = tickets[["ticket_id", "ticket_text", "category"]].to_dict("records")
    payload = json.dumps(
        rows, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def fit_ticket_classifier(training_tickets: pd.DataFrame) -> Pipeline:
    """MANUAL TRAINING: fit fresh TF-IDF and logistic regression on training rows.

    Pass only the train frame from split_tickets. Record its exact ID order and
    text/label fingerprint for export validation. No files are written here.
    """
    _validate_ticket_rows(training_tickets)
    if set(training_tickets["category"]) != set(TICKET_CATEGORIES):
        raise ValueError("Classifier training requires all six categories")
    model = make_ticket_classifier()
    model.fit(
        training_tickets["ticket_text"].tolist(), training_tickets["category"].tolist()
    )
    model.training_ticket_ids_ = tuple(training_tickets["ticket_id"])
    model.training_table_sha256_ = _ticket_table_hash(training_tickets)
    return model


def ticket_classification_metrics(
    y_true: Sequence[str], y_pred: Sequence[str]
) -> dict[str, Any]:
    """Compute six-class metrics in brief order; undefined precision/F1 use zero."""
    if isinstance(y_true, (str, bytes)) or isinstance(y_pred, (str, bytes)):
        raise TypeError("Metrics require label sequences, not strings")
    actual, predicted = list(y_true), list(y_pred)
    if not actual or len(actual) != len(predicted):
        raise ValueError("Actual/predicted labels must have equal nonzero lengths")
    ticket_class_balance(actual)
    ticket_class_balance(predicted)
    labels = list(TICKET_CATEGORIES)
    precision, recall, f1, support = precision_recall_fscore_support(
        actual, predicted, labels=labels, zero_division=0
    )
    return {
        "per_class": pd.DataFrame(
            {
                "category": labels,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support,
            }
        ),
        "macro_f1": float(np.mean(f1)),
        "confusion": pd.DataFrame(
            confusion_matrix(actual, predicted, labels=labels),
            index=labels,
            columns=labels,
        ),
    }


def evaluate_ticket_classifier(
    model: Pipeline, test_tickets: pd.DataFrame
) -> dict[str, Any]:
    """Predict raw held-out text through fitted preprocessing without updating it."""
    _validate_ticket_rows(test_tickets)
    if set(getattr(model, "training_ticket_ids_", ())).intersection(
        test_tickets["ticket_id"]
    ):
        raise ValueError("Evaluation tickets overlap the fitted training IDs")
    predicted = model.predict(test_tickets["ticket_text"].tolist())
    result = ticket_classification_metrics(test_tickets["category"].tolist(), predicted)
    predictions = test_tickets[["ticket_id", "ticket_text", "category"]].copy()
    predictions["predicted_category"] = predicted
    return {**result, "predictions": predictions}


def _ticket_artifact_paths(root: str | Path) -> dict[str, Path]:
    directory = Path(root)
    if not directory.is_absolute():
        directory = PROJECT_ROOT / directory
    return {
        "model": directory / "models/ticket_tfidf_v1.pkl",
        "split": directory / "data/processed/ticket_split.csv",
        "metadata": directory / "data/processed/ticket_split_metadata.json",
    }


def _validate_ticket_pipeline(model: Pipeline) -> None:
    if not isinstance(model, Pipeline) or list(model.named_steps) != [
        "tfidf",
        "classifier",
    ]:
        raise ValueError("Expected the C4 TF-IDF/classifier pipeline")
    vectorizer, classifier = model.named_steps.values()
    if not getattr(vectorizer, "vocabulary_", None):
        raise ValueError("Ticket vectorizer has not been fitted")
    if set(getattr(classifier, "classes_", [])) != set(TICKET_CATEGORIES):
        raise ValueError("Fitted classifier must contain all six categories")


def _ticket_manifest(tickets: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    train_ids = set(train["ticket_id"])
    return pd.DataFrame(
        {
            "ticket_id": tickets["ticket_id"].tolist(),
            "split": [
                "train" if value in train_ids else "test"
                for value in tickets["ticket_id"]
            ],
        }
    )


def save_ticket_classifier(
    model: Pipeline, tickets: pd.DataFrame, root: str | Path = PROJECT_ROOT
) -> dict[str, Path]:
    """Save a trusted fitted pipeline and exact split contract; refuse overwrites.

    Validate training IDs/content against the fixed split before writing. Store
    the pipeline itself for fresh-process joblib loading; serialize in memory
    before creating destinations. Load only trusted local joblib artifacts.
    """
    train, _ = split_tickets(tickets)
    _validate_ticket_pipeline(model)
    if tuple(getattr(model, "training_ticket_ids_", ())) != tuple(
        train["ticket_id"]
    ) or getattr(model, "training_table_sha256_", None) != _ticket_table_hash(train):
        raise ValueError("Fitted training rows differ from the fixed ticket split")
    paths = _ticket_artifact_paths(root)
    for path in paths.values():
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
    buffer = io.BytesIO()
    joblib.dump(model, buffer)
    manifest = _ticket_manifest(tickets, train).to_csv(index=False, lineterminator="\n")
    metadata = (
        json.dumps(
            {
                "source_table_sha256": _ticket_table_hash(tickets),
                "random_state": 42,
                "test_size": 0.2,
                "stratify": "category",
                "label_order": list(TICKET_CATEGORIES),
            },
            indent=2,
        )
        + "\n"
    )
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    with paths["model"].open("xb") as output:
        output.write(buffer.getvalue())
    with paths["split"].open("x", encoding="utf-8", newline="") as output:
        output.write(manifest)
    with paths["metadata"].open("x", encoding="utf-8") as output:
        output.write(metadata)
    return paths


def load_ticket_split(
    tickets: pd.DataFrame, root: str | Path = PROJECT_ROOT
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate saved membership/settings/source, then return the same C4/C5 rows."""
    train, test = split_tickets(tickets)
    paths = _ticket_artifact_paths(root)
    metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    expected = {
        "source_table_sha256": _ticket_table_hash(tickets),
        "random_state": 42,
        "test_size": 0.2,
        "stratify": "category",
        "label_order": list(TICKET_CATEGORIES),
    }
    if metadata != expected:
        raise ValueError("Saved ticket split metadata or source differs")
    manifest = pd.read_csv(paths["split"], encoding="utf-8", dtype=str)
    if manifest.columns.tolist() != ["ticket_id", "split"] or manifest.to_dict(
        "records"
    ) != _ticket_manifest(tickets, train).to_dict("records"):
        raise ValueError("Saved ticket split membership differs")
    return train, test


def load_ticket_classifier(root: str | Path = PROJECT_ROOT) -> Pipeline:
    """Load only the trusted local C4 artifact; never fit or download anything."""
    model = joblib.load(_ticket_artifact_paths(root)["model"])
    _validate_ticket_pipeline(model)
    return model


def classify_ticket(text: str) -> tuple[str, float]:
    """Return the persisted router's category and uncalibrated class probability."""
    # Lazy import avoids a cycle with shared text preprocessing/model helpers.
    from src.ticket_routing import route_ticket

    return route_ticket(text)
