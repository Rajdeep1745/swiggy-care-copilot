"""F1 in-process contract checks; no server, live evidence or model fitting."""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app as api
from src import agent, memory, tools
from src.api_evaluation import cleaned_payloads


@pytest.fixture
def client(monkeypatch):
    api.sessions.clear()
    monkeypatch.setattr(api, "load_model", lambda version: object())
    monkeypatch.setattr(api, "predict_one", lambda payload: 0.2)
    monkeypatch.setattr(api, "classify_ticket", lambda text: ("late_delivery", 0.8))
    with TestClient(api.app, raise_server_exceptions=False) as client:
        yield client
    api.sessions.clear()


def test_health_requires_actual_artifact(client, monkeypatch):
    assert client.get("/health").json() == {"status": "ok", "model_version": "v2"}

    def unavailable(version):
        raise FileNotFoundError("private/path/model.pkl")

    monkeypatch.setattr(api, "load_model", unavailable)
    result = client.get("/health")
    assert result.status_code == 503
    assert "private/path" not in result.text


def test_prediction_delegates_complete_payload_and_threshold(client, monkeypatch):
    seen = []
    monkeypatch.setattr(api, "predict_one", lambda row: seen.append(row) or 0.2)
    payload = cleaned_payloads()[0]
    response = client.post("/predict-risk", json=payload)
    assert response.status_code == 200
    assert response.json() == {"risk_probability": 0.2, "threshold": 0.2, "flag": True}
    assert seen == [payload]
    monkeypatch.setattr(api, "predict_one", lambda row: 0.1999)
    assert client.post("/predict-risk", json=payload).json()["flag"] is False


@pytest.mark.parametrize("field,value", [
    ("customer_id", None), ("customer_id", "  "), ("order_date", "2026-02-30"),
    ("order_date", "2026-2-3"), ("city_tier", "Other"), ("items_count", 0),
    ("items_count", True), ("promised_eta_min", 0), ("order_value_inr", "50"),
    ("restaurant_rating", 6), ("order_hour", 24), ("is_high_value_order", 1),
    ("refund_requested", 0), ("weather", "Snow"), ("order_id", "ORD00026"),
])
def test_risk_rejects_invalid_cleaned_fields(client, field, value):
    payload = cleaned_payloads()[0]
    payload[field] = value
    assert client.post("/predict-risk", json=payload).status_code == 422


def test_risk_missing_customer_nonfinite_and_unknown_customer(client, monkeypatch):
    payload = cleaned_payloads()[0]
    del payload["customer_id"]
    assert client.post("/predict-risk", json=payload).status_code == 422
    payload = cleaned_payloads()[0]
    raw = json.dumps(payload).replace(str(payload["order_value_inr"]), "NaN", 1)
    response = client.post(
        "/predict-risk", content=raw,
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422

    def unknown(row):
        raise ValueError("private internal detail")

    monkeypatch.setattr(api, "predict_one", unknown)
    response = client.post("/predict-risk", json=cleaned_payloads()[0])
    assert response.status_code == 422
    assert "private internal detail" not in response.text


def test_triage_delegates_and_rejects_invalid_text(client):
    assert client.post("/triage", json={"text": "late order"}).json() == {
        "category": "late_delivery", "confidence": 0.8,
    }
    for payload in ({}, {"text": " "}, {"text": 42}, {"text": "!!!"}):
        assert client.post("/triage", json=payload).status_code == 422


def test_ask_rejects_invalid_before_session_creation(client):
    for payload in ({"message": "hi"}, {"message": " ", "session_id": "s"},
                    {"message": "hi", "session_id": " "}, {"message": 1, "session_id": "s"}):
        assert client.post("/ask", json=payload).status_code == 422
    assert not api.sessions


def test_ask_preserves_agent_tool_order_refusals_and_memory(client, monkeypatch):
    monkeypatch.setattr(memory, "encode_texts", lambda texts, **kw: np.ones((len(texts), 384)))
    monkeypatch.setattr(agent, "classify_ticket", lambda text: ("refund_status", 0.8))
    monkeypatch.setattr(
        tools, "predict_refund_risk",
        lambda order: {"risk_probability": 0.7, "flag": True},
    )
    monkeypatch.setattr(tools, "search_policy", lambda query: {"results": [], "sufficient": False})

    def ask(message, session="first"):
        response = client.post("/ask", json={"message": message, "session_id": session})
        assert response.status_code == 200
        return response.json()

    malformed = ask("Where is ORD00026?", "malformed")
    assert malformed["trace"] == []
    unknown = ask("ORD999999 never reached me", "unknown")
    assert [row["action"] for row in unknown["trace"]] == ["get_order_details"]
    ask("My order ORD000266 was late")
    followup = ask("Will I get compensation for it?")
    assert [row["action"] for row in followup["trace"]][:3] == [
        "get_order_details", "check_delay_compensation", "predict_refund_risk",
    ]
    assert "104" in followup["answer"] and "100" in followup["answer"]
    assert all(
        set(row) == {"thought", "action", "action_input", "observation"}
        for row in followup["trace"]
    )
    assert api.sessions["first"].key_facts["order_id"] == "ORD000266"
    fresh = ask("Will I get compensation for it?", "fresh")
    assert "get_order_details" not in [row["action"] for row in fresh["trace"]]
    refusal = ask("How long does a card refund take?", "policy")
    assert refusal["answer"] == "No policy found for this question."


def test_artifact_and_unexpected_errors_are_sanitized(client, monkeypatch):
    def unavailable(text):
        raise RuntimeError("private/path")

    monkeypatch.setattr(api, "classify_ticket", unavailable)
    result = client.post("/triage", json={"text": "late order"})
    assert result.status_code == 503 and "private/path" not in result.text

    def unexpected(text):
        raise ZeroDivisionError("private/path")

    monkeypatch.setattr(api, "classify_ticket", unexpected)
    result = client.post("/triage", json={"text": "late order"})
    assert result.status_code == 500 and "private/path" not in result.text
