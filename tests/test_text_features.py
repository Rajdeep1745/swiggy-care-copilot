"""C2 arithmetic and orchestration contracts; real vectorizer fitting is forbidden."""

import copy
import math
import pickle
from types import SimpleNamespace

import pytest

from src import text
from src.data import read_tickets


@pytest.fixture(autouse=True)
def forbid_vectorizer_fitting(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Vectorizer fitting is reserved for manual execution")

    for vectorizer in (text.CountVectorizer, text.TfidfVectorizer):
        monkeypatch.setattr(vectorizer, "fit", forbidden)
        monkeypatch.setattr(vectorizer, "fit_transform", forbidden)


def test_manual_formula_counts_documents_not_repeated_occurrences():
    corpus = [["refund", "refund", "late"], ["late", "food"], []]
    original = copy.deepcopy(corpus)
    details = text.manual_tfidf_details(corpus, 0, "refund")
    assert details == {
        "term_count": 2,
        "document_length": 3,
        "total_documents": 3,
        "document_frequency": 1,
        "tf": 2 / 3,
        "idf": math.log(3),
        "tfidf": (2 / 3) * math.log(3),
    }
    assert text.tfidf_manual(corpus, 0, "refund") == pytest.approx(
        (2 / 3) * math.log(3)
    )
    assert text.tfidf_manual(corpus, 0, "late") == pytest.approx(math.log(3 / 2) / 3)
    assert corpus == original


@pytest.mark.parametrize(
    ("corpus", "index", "term"),
    [
        ([], 0, "refund"),
        ([[]], 0, "refund"),
        ([[], ["refund"]], 0, "refund"),
        ([["late"]], 0, "refund"),
        ([["refund"]], 0, ""),
        ([["refund"], ["refund"]], 0, "refund"),
        ([["refund"], []], 0, "Refund"),
    ],
)
def test_zero_and_exact_matching_cases(corpus, index, term):
    assert text.tfidf_manual(corpus, index, term) == 0.0


@pytest.mark.parametrize(
    "corpus", ["refund", None, ["refund"], [[None]], [[""]], [["two words"]]]
)
def test_malformed_corpus_rejected(corpus):
    with pytest.raises((TypeError, ValueError)):
        text.tfidf_manual(corpus, 0, "refund")


@pytest.mark.parametrize("index", [-1, 1, 42])
def test_out_of_range_indices_rejected(index):
    with pytest.raises(IndexError, match="outside"):
        text.tfidf_manual([["refund"]], index, "refund")


@pytest.mark.parametrize("index", [True, 0.5, "0"])
def test_noninteger_indices_rejected(index):
    with pytest.raises(TypeError, match="integer"):
        text.tfidf_manual([["refund"]], index, "refund")


@pytest.mark.parametrize("term", [None, "two words", "refund\n"])
def test_malformed_term_rejected(term):
    with pytest.raises((TypeError, ValueError)):
        text.tfidf_manual([["refund"]], 0, term)


def test_top_terms_have_stable_ties_and_no_duplicates():
    corpus = [["z", "a", "b", "a"], ["other"]]
    ranked = text.top_manual_tfidf_terms(corpus, 0)
    assert [row["term"] for row in ranked] == ["a", "b", "z"]
    assert ranked[0]["tfidf"] == pytest.approx(0.5 * math.log(2))
    assert len(text.top_manual_tfidf_terms(corpus, 0, 1)) == 1
    assert text.top_manual_tfidf_terms([], 0) == []
    assert text.top_manual_tfidf_terms([[]], 0) == []


@pytest.mark.parametrize("k", [0, -1, True, 1.5])
def test_invalid_top_term_limit_rejected(k):
    with pytest.raises(ValueError, match="positive integer"):
        text.top_manual_tfidf_terms([["refund"]], 0, k)


def test_sparse_summary_uses_actual_nonzero_cells_without_densifying():
    def forbidden():
        raise AssertionError("Sparse matrices must not be densified")

    matrix = SimpleNamespace(
        shape=(2, 4), nnz=4, count_nonzero=lambda: 3, toarray=forbidden
    )
    assert text.sparse_matrix_summary(matrix) == {
        "rows": 2,
        "columns": 4,
        "vocabulary_size": 4,
        "nonzero_cells": 3,
        "zero_percentage": 62.5,
    }


@pytest.mark.parametrize("shape", [(0, 0), (0, 4), (4, 0)])
def test_zero_size_matrix_has_defined_summary(shape):
    result = text.sparse_matrix_summary(
        SimpleNamespace(shape=shape, count_nonzero=lambda: 0)
    )
    assert result["zero_percentage"] == 0.0
    assert result["nonzero_cells"] == 0


@pytest.mark.parametrize(
    "matrix", [None, SimpleNamespace(shape=(4,)), SimpleNamespace(shape=(2, 2))]
)
def test_invalid_sparse_input_rejected(matrix):
    with pytest.raises(TypeError, match="sparse matrix"):
        text.sparse_matrix_summary(matrix)


def test_unfitted_vectorizers_keep_explicit_tokens_and_pickle_analyzer():
    vectorizers = text.make_text_vectorizers()
    for vectorizer in vectorizers.values():
        assert not hasattr(vectorizer, "vocabulary_")
        assert not vectorizer.lowercase
        analyzer = pickle.loads(pickle.dumps(vectorizer.analyzer))
        assert analyzer(["a", "refund", "not"]) == ["a", "refund", "not"]
        with pytest.raises(TypeError, match="preprocessed tokens"):
            analyzer("raw text")
    assert vectorizers["tfidf"].smooth_idf
    assert not vectorizers["tfidf"].sublinear_tf
    assert vectorizers["tfidf"].norm == "l2"


def test_manual_fit_orchestration_only_calls_stand_ins(monkeypatch):
    events = []
    matrices = {"bow": object(), "tfidf": object()}

    class StandIn:
        def __init__(self, name):
            self.name = name

        def fit_transform(self, documents):
            events.append((self.name, copy.deepcopy(documents)))
            return matrices[self.name]

    vectorizers = {name: StandIn(name) for name in matrices}
    monkeypatch.setattr(text, "make_text_vectorizers", lambda: vectorizers)
    corpus = (("refund", "a"), ("late",))
    result = text.fit_descriptive_text_matrices(corpus)
    assert events == [(name, [["refund", "a"], ["late"]]) for name in matrices]
    for name in matrices:
        assert result[name]["matrix"] is matrices[name]
        assert result[name]["vectorizer"] is vectorizers[name]


@pytest.mark.parametrize("corpus", [[], [[]], [[], []]])
def test_empty_vocabulary_rejected_before_fit(corpus):
    with pytest.raises(ValueError, match="at least one token"):
        text.fit_descriptive_text_matrices(corpus)


def test_real_ticket_manual_evidence_without_fitting():
    tickets = read_tickets("data/raw/tickets.csv")
    corpus = tickets["ticket_text"].map(text.preprocess).tolist()
    index = next(
        i for i, row in enumerate(corpus) if "refund" in row and len(set(row)) >= 5
    )
    details = text.manual_tfidf_details(corpus, index, "refund")
    count = corpus[index].count("refund")
    frequency = sum("refund" in row for row in corpus)
    expected = count / len(corpus[index]) * math.log(len(corpus) / frequency)
    assert details["total_documents"] == 900
    assert text.tfidf_manual(corpus, index, "refund") == pytest.approx(expected)
    top = text.top_manual_tfidf_terms(corpus, index)
    assert len(top) == 5
    assert all(
        row["tfidf"] == text.tfidf_manual(corpus, index, row["term"]) for row in top
    )
