"""C4 contracts with stand-ins; real vectorizer and classifier fitting is forbidden."""

import json
import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.pipeline import Pipeline

from src import text
from src.data import read_tickets


@pytest.fixture(autouse=True)
def forbid_real_fitting(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("C4 fitting is reserved for manual execution")

    for estimator in (
        text.CountVectorizer,
        text.TfidfVectorizer,
        text.LogisticRegression,
    ):
        monkeypatch.setattr(estimator, "fit", forbidden)
    for estimator in (text.CountVectorizer, text.TfidfVectorizer):
        monkeypatch.setattr(estimator, "fit_transform", forbidden)


@pytest.fixture
def tickets():
    return read_tickets("data/raw/tickets.csv")


class FixedTransformer(TransformerMixin, BaseEstimator):
    """A hand-built transform stand-in, never a learned vectorizer."""

    def __init__(self):
        self.vocabulary_ = {"fixture": 0}

    def fit(self, *args, **kwargs):
        raise AssertionError("Stand-in fitting must never run")

    def transform(self, documents):
        return np.zeros((len(documents), 1))


class FixedClassifier(ClassifierMixin, BaseEstimator):
    """Cycle labels for persistence checks only; never represent model performance."""

    def __init__(self):
        self.classes_ = np.array(text.TICKET_CATEGORIES)

    def fit(self, *args, **kwargs):
        raise AssertionError("Stand-in fitting must never run")

    def predict(self, matrix):
        return self.classes_[np.arange(len(matrix)) % len(self.classes_)]


def export_stand_in(tickets):
    train, _ = text.split_tickets(tickets)
    model = Pipeline([("tfidf", FixedTransformer()), ("classifier", FixedClassifier())])
    model.training_ticket_ids_ = tuple(train["ticket_id"])
    model.training_table_sha256_ = text._ticket_table_hash(train)
    return model


def test_split_is_fixed_stratified_disjoint_and_nonmutating(tickets):
    original = tickets.copy(deep=True)
    train, test = text.split_tickets(tickets)
    repeated_train, repeated_test = text.split_tickets(tickets)
    pd.testing.assert_frame_equal(train, repeated_train)
    pd.testing.assert_frame_equal(test, repeated_test)
    assert len(train) == 720 and len(test) == 180
    assert set(train["ticket_id"]).isdisjoint(test["ticket_id"])
    assert set(train["ticket_id"]) | set(test["ticket_id"]) == set(tickets["ticket_id"])
    assert train["category"].value_counts().to_dict() == {
        category: 120 for category in text.TICKET_CATEGORIES
    }
    assert test["category"].value_counts().to_dict() == {
        category: 30 for category in text.TICKET_CATEGORIES
    }
    pd.testing.assert_frame_equal(tickets, original)


def test_pipeline_is_unfitted_importable_and_uses_fresh_preprocessing():
    first, second = text.make_ticket_classifier(), text.make_ticket_classifier()
    vectorizer = first.named_steps["tfidf"]
    assert vectorizer is not second.named_steps["tfidf"]
    assert not hasattr(vectorizer, "vocabulary_")
    assert vectorizer.tokenizer is text.preprocess
    assert pickle.loads(pickle.dumps(vectorizer.tokenizer)) is text.preprocess
    assert vectorizer.tokenizer.__module__ == "src.text"
    assert vectorizer.token_pattern is None
    assert vectorizer.ngram_range == (1, 2)
    assert not vectorizer.lowercase
    estimator = first.named_steps["classifier"]
    assert estimator.C == 1.0 and estimator.max_iter == 2000
    assert estimator.random_state == 42 and estimator.solver == "lbfgs"


def test_training_orchestration_passes_only_train_text_and_labels(monkeypatch, tickets):
    train, test = text.split_tickets(tickets)
    calls = []

    class FitStandIn:
        def fit(self, documents, labels):
            calls.append((documents.copy(), labels.copy()))
            return self

    model = FitStandIn()
    monkeypatch.setattr(text, "make_ticket_classifier", lambda: model)
    result = text.fit_ticket_classifier(train)
    assert result is model
    assert calls == [(train["ticket_text"].tolist(), train["category"].tolist())]
    assert result.training_ticket_ids_ == tuple(train["ticket_id"])
    assert set(result.training_ticket_ids_).isdisjoint(test["ticket_id"])
    assert result.training_table_sha256_ == text._ticket_table_hash(train)


def test_metrics_have_fixed_order_correct_macro_and_confusion_counts():
    actual = list(text.TICKET_CATEGORIES)
    predicted = actual.copy()
    predicted[0] = actual[1]
    metrics = text.ticket_classification_metrics(actual, predicted)
    table, matrix = metrics["per_class"], metrics["confusion"]
    assert table["category"].tolist() == actual
    assert table["support"].tolist() == [1] * 6
    assert matrix.index.tolist() == actual == matrix.columns.tolist()
    assert matrix.shape == (6, 6)
    assert matrix.sum(axis=1).tolist() == [1] * 6
    assert matrix.iloc[0, 1] == 1 and matrix.iloc[1, 1] == 1
    assert table.iloc[0]["f1"] == 0.0
    assert table.iloc[1]["precision"] == 0.5
    assert table.iloc[1]["recall"] == 1.0
    assert table.iloc[1]["f1"] == pytest.approx(2 / 3)
    assert metrics["macro_f1"] == pytest.approx(7 / 9)


@pytest.mark.parametrize(
    ("actual", "predicted"),
    [
        ([], []),
        (["refund_status"], []),
        (["other"], ["refund_status"]),
        (["refund_status"], ["other"]),
    ],
)
def test_invalid_metric_labels_rejected(actual, predicted):
    with pytest.raises(ValueError):
        text.ticket_classification_metrics(actual, predicted)


def test_metrics_reject_bare_strings():
    with pytest.raises(TypeError, match="sequences"):
        text.ticket_classification_metrics("refund_status", "refund_status")


def test_evaluation_predicts_raw_test_text_only(tickets):
    _, test = text.split_tickets(tickets)
    seen = []

    class PredictOnly:
        def predict(self, documents):
            seen.extend(documents)
            return test["category"].to_numpy()

    result = text.evaluate_ticket_classifier(PredictOnly(), test)
    assert seen == test["ticket_text"].tolist()
    assert (
        result["macro_f1"] == 1.0
    )  # Perfect stand-in labels are not a measured model score.
    assert result["predictions"]["ticket_id"].tolist() == test["ticket_id"].tolist()
    assert result["confusion"].sum(axis=1).tolist() == [30] * 6


@pytest.mark.parametrize(
    "problem", ["duplicate", "blank_text", "missing_text", "unknown_label", "one_class"]
)
def test_invalid_ticket_inputs_rejected(tickets, problem):
    bad = tickets.copy()
    if problem == "duplicate":
        bad.loc[1, "ticket_id"] = bad.loc[0, "ticket_id"]
    elif problem == "blank_text":
        bad.loc[0, "ticket_text"] = " "
    elif problem == "missing_text":
        bad = bad.drop(columns="ticket_text")
    elif problem == "unknown_label":
        bad.loc[0, "category"] = "other"
    else:
        bad["category"] = "refund_status"
    with pytest.raises(ValueError):
        text.split_tickets(bad)


def test_unfitted_model_export_rejected(tickets, tmp_path):
    with pytest.raises(ValueError, match="not been fitted"):
        text.save_ticket_classifier(text.make_ticket_classifier(), tickets, tmp_path)
    assert not list(tmp_path.rglob("*"))


def test_evaluation_rejects_training_rows(tickets):
    train, _ = text.split_tickets(tickets)
    with pytest.raises(ValueError, match="overlap"):
        text.evaluate_ticket_classifier(export_stand_in(tickets), train)


def test_changed_training_content_rejected_before_export(tickets, tmp_path):
    model = export_stand_in(tickets)
    model.training_table_sha256_ = "different content"
    with pytest.raises(ValueError, match="training rows differ"):
        text.save_ticket_classifier(model, tickets, tmp_path)
    assert not list(tmp_path.rglob("*"))


def test_wrong_training_rows_rejected_before_export(tickets, tmp_path):
    model = export_stand_in(tickets)
    model.training_ticket_ids_ = tuple(tickets["ticket_id"])
    with pytest.raises(ValueError, match="training rows differ"):
        text.save_ticket_classifier(model, tickets, tmp_path)
    assert not list(tmp_path.rglob("*"))


def test_artifact_and_split_round_trip_uses_only_stand_ins(tickets, tmp_path):
    model = export_stand_in(tickets)
    paths = text.save_ticket_classifier(model, tickets, tmp_path)
    assert set(paths) == {"model", "split", "metadata"}
    assert b"\r\n" not in paths["split"].read_bytes()
    restored = text.load_ticket_classifier(tmp_path)
    train, test = text.load_ticket_split(tickets, tmp_path)
    expected_train, expected_test = text.split_tickets(tickets)
    pd.testing.assert_frame_equal(train, expected_train)
    pd.testing.assert_frame_equal(test, expected_test)
    assert restored.training_ticket_ids_ == tuple(train["ticket_id"])
    assert np.array_equal(
        model.predict(test["ticket_text"].tolist()),
        restored.predict(test["ticket_text"].tolist()),
    )
    original_bytes = {name: path.read_bytes() for name, path in paths.items()}
    with pytest.raises(FileExistsError, match="overwrite"):
        text.save_ticket_classifier(model, tickets, tmp_path)
    assert all(
        path.read_bytes() == original_bytes[name] for name, path in paths.items()
    )


@pytest.mark.parametrize("part", ["model", "split", "metadata"])
def test_any_existing_destination_blocks_export(tickets, tmp_path, part):
    paths = text._ticket_artifact_paths(tmp_path)
    path = paths[part]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"preserve existing work")
    with pytest.raises(FileExistsError):
        text.save_ticket_classifier(export_stand_in(tickets), tickets, tmp_path)
    assert path.read_bytes() == b"preserve existing work"
    assert all(not other.exists() for name, other in paths.items() if name != part)


@pytest.mark.parametrize("change", ["source", "manifest", "metadata"])
def test_saved_split_rejects_changed_source_or_contract(tickets, tmp_path, change):
    paths = text.save_ticket_classifier(export_stand_in(tickets), tickets, tmp_path)
    altered = tickets.copy()
    if change == "source":
        altered.loc[0, "ticket_text"] += " altered"
    elif change == "manifest":
        manifest = pd.read_csv(paths["split"])
        manifest.loc[0, "split"] = (
            "test" if manifest.loc[0, "split"] == "train" else "train"
        )
        manifest.to_csv(paths["split"], index=False)
    else:
        metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
        metadata["random_state"] = 99
        paths["metadata"].write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="differs"):
        text.load_ticket_split(altered, tmp_path)
