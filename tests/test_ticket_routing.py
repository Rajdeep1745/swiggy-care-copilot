"""C6 comparison/routing contracts without training or model downloads."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from src import embeddings, text, ticket_routing as routing


@pytest.fixture(autouse=True)
def forbid_training_downloads_and_clear_caches(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("C6 must never train or download models")

    routing.clear_ticket_routing_cache()
    monkeypatch.setattr(embeddings, "_create_embedding_encoder", forbidden)
    monkeypatch.setattr(torch.Tensor, "backward", forbidden)
    monkeypatch.setattr(torch.optim.Adam, "step", forbidden)
    for estimator in (
        text.CountVectorizer,
        text.TfidfVectorizer,
        text.LogisticRegression,
    ):
        monkeypatch.setattr(estimator, "fit", forbidden)
    for estimator in (text.CountVectorizer, text.TfidfVectorizer):
        monkeypatch.setattr(estimator, "fit_transform", forbidden)
    yield
    monkeypatch.undo()
    routing.clear_ticket_routing_cache()


@pytest.fixture
def results():
    labels = list(text.TICKET_CATEGORIES)
    actual = labels + labels[:2]
    reports = {}
    for name, errors in (("tfidf", [1, 2, 3, 4]), ("mlp", [0, 1])):
        predicted = actual.copy()
        for index in errors:
            predicted[index] = labels[(labels.index(actual[index]) + 1) % 6]
        report = text.ticket_classification_metrics(actual, predicted)
        report["predictions"] = pd.DataFrame(
            {
                "ticket_id": [f"T{i}" for i in range(8)],
                "ticket_text": [f"fixture ticket {i}" for i in range(8)],
                "category": actual,
                "predicted_category": predicted,
            }
        )
        reports[name] = report
    return reports


def test_comparison_and_winner_use_actual_macro_and_per_class_f1(results):
    table = routing.classifier_comparison(results)
    assert table.columns.tolist() == ["classifier", "macro_f1", *text.TICKET_CATEGORIES]
    assert table["classifier"].tolist() == ["tfidf", "mlp"]
    assert table.loc[1, "macro_f1"] == results["mlp"]["macro_f1"]
    assert routing.select_ticket_classifier(table) == "mlp"
    table["macro_f1"] = 0.5
    assert routing.select_ticket_classifier(table) == "tfidf"


@pytest.mark.parametrize("problem", ["order", "duplicate", "label", "score"])
def test_invalid_paired_comparison_rejected(results, problem):
    if problem == "order":
        results["mlp"]["predictions"] = results["mlp"]["predictions"].iloc[::-1]
    elif problem == "duplicate":
        results["mlp"]["predictions"].loc[1, "ticket_id"] = "T0"
    elif problem == "label":
        results["mlp"]["per_class"] = results["mlp"]["per_class"].iloc[:-1]
    else:
        results["mlp"]["macro_f1"] = float("nan")
    with pytest.raises(ValueError):
        routing.classifier_comparison(results)


def test_error_selection_starts_with_better_model_then_adds_distinct_errors(results):
    chosen = routing.select_ticket_errors(results)
    assert chosen["ticket_id"].tolist() == ["T0", "T1", "T2", "T3", "T4"]
    assert chosen["classifier"].tolist() == ["mlp", "mlp", "tfidf", "tfidf", "tfidf"]
    assert chosen["ticket_id"].is_unique
    assert (chosen["true_category"] != chosen["predicted_category"]).all()
    with pytest.raises(ValueError, match="Only 5 distinct"):
        routing.select_ticket_errors(results, n=6)


@pytest.mark.parametrize("n", [0, -1, True])
def test_invalid_error_count_rejected(results, n):
    with pytest.raises(ValueError, match="positive integer"):
        routing.select_ticket_errors(results, n)


@pytest.fixture
def artifact_root(tmp_path):
    for name in routing.ROUTING_ARTIFACTS:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if name.endswith("metadata.json"):
            path.write_text('{"source_table_sha256": "fixture"}\n', encoding="utf-8")
        elif name.endswith(".json"):
            path.write_text("{}\n", encoding="utf-8")
        elif name.endswith(".csv"):
            path.write_bytes(b"ticket_id,split\nT0,test\n")
        else:
            path.write_bytes(b"test fixture only")
    return tmp_path


def test_routing_choice_roundtrip_preserves_work_and_normalizes_text_eol(
    results, artifact_root
):
    table = routing.classifier_comparison(results)
    path = routing.save_ticket_routing(table, artifact_root)
    payload = routing.load_ticket_routing(artifact_root)
    assert payload["classifier"] == "mlp"
    assert payload["label_order"] == list(text.TICKET_CATEGORIES)
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        routing.save_ticket_routing(table, artifact_root)
    assert path.read_bytes() == original
    for name in routing.ROUTING_ARTIFACTS:
        if name.endswith((".json", ".csv")):
            target = artifact_root / name
            # Native Windows text fixtures may already contain CRLF.
            normalized = target.read_bytes().replace(b"\r\n", b"\n")
            target.write_bytes(normalized.replace(b"\n", b"\r\n"))
            assert b"\r\r\n" not in target.read_bytes()
    assert routing.load_ticket_routing(artifact_root)["classifier"] == "mlp"
    weights = artifact_root / "models/ticket_mlp_v1.pt"
    weights.write_bytes(weights.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="artifacts disagree"):
        routing.load_ticket_routing(artifact_root)


def test_invalid_saved_choice_labels_rejected(results, artifact_root):
    path = routing.save_ticket_routing(
        routing.classifier_comparison(results), artifact_root
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["label_order"].reverse()
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="disagree"):
        routing.load_ticket_routing(artifact_root)


class TfidfStandIn:
    classes_ = np.array(sorted(text.TICKET_CATEGORIES))

    def predict_proba(self, documents):
        self.documents = documents.copy()
        probabilities = np.full((1, 6), 0.02)
        probabilities[0, self.classes_.tolist().index("late_delivery")] = 0.9
        return probabilities


def test_tfidf_confidence_uses_estimator_class_order_and_is_cached(
    monkeypatch, tmp_path
):
    model = TfidfStandIn()
    calls = []

    def load(root):
        calls.append(root)
        return model

    monkeypatch.setattr(routing, "load_ticket_classifier", load)
    for _ in range(2):
        category, confidence = routing.predict_ticket_with_classifier(
            "Order is late!!!", "tfidf", tmp_path
        )
        assert category == "late_delivery" and confidence == 0.9
    assert model.documents == ["Order is late!!!"]
    assert len(calls) == 1


def test_mlp_confidence_uses_light_cleaning_eval_and_no_grad(monkeypatch):
    observed = []

    class MLPStandIn:
        def eval(self):
            self.training = False

        def __call__(self, values):
            observed.append((self.training, torch.is_grad_enabled(), values.shape))
            return torch.tensor([[5.0, 1.0, 0.0, 0.0, 0.0, -1.0]])

    def encode(documents, **options):
        assert documents == ["my order has not arrived and it is late"]
        assert options == {"revision": "fixture", "allow_download": False}
        return np.zeros((1, 384), dtype=np.float32)

    monkeypatch.setattr(routing, "encode_texts", encode)
    monkeypatch.setattr(
        routing,
        "_predictor",
        lambda name, root: {
            "model": MLPStandIn(),
            "metadata": {
                "label_order": list(text.TICKET_CATEGORIES),
                "embedding": {"resolved_revision": "fixture"},
            },
        },
    )
    category, confidence = routing.predict_ticket_with_classifier(
        "My order has not arrived and it is late!!!", "mlp"
    )
    assert category == "late_delivery" and isinstance(confidence, float)
    assert 0 < confidence < 1
    assert observed == [(False, False, (1, 384))]


@pytest.mark.parametrize(
    "probabilities",
    [
        np.zeros((1, 1)),
        np.full((1, 6), np.nan),
        np.full((1, 6), 0.1),
        np.array([[1.1, -0.1, 0, 0, 0, 0]]),
    ],
)
def test_invalid_probabilities_rejected(monkeypatch, probabilities):
    model = SimpleNamespace(
        classes_=np.array(text.TICKET_CATEGORIES),
        predict_proba=lambda documents: probabilities,
    )
    monkeypatch.setattr(routing, "_predictor", lambda name, root: model)
    with pytest.raises(ValueError, match="probabilities"):
        routing.predict_ticket_with_classifier("late delivery", "tfidf")


@pytest.mark.parametrize("value", [None, 1, "", " ", "@support #noise 123"])
def test_invalid_messages_rejected_before_loading_choice(value, tmp_path):
    with pytest.raises((TypeError, ValueError)):
        routing.route_ticket(value, tmp_path)


def test_missing_choice_requires_explicit_export(tmp_path):
    with pytest.raises(FileNotFoundError, match="C6 export"):
        routing.route_ticket("late delivery", tmp_path)


def test_required_src_text_entrypoint_delegates_to_persisted_router(monkeypatch):
    calls = []

    def route(message):
        calls.append(message)
        return "refund_status", 0.75

    monkeypatch.setattr(routing, "route_ticket", route)
    assert text.classify_ticket("refund status please") == ("refund_status", 0.75)
    assert calls == ["refund status please"]
