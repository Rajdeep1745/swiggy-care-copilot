"""E1 tool contracts without training or artifact replacement."""

import pytest

from src import tools
from src.predict import predict_one


@pytest.mark.parametrize(
    "value", [None, 42, "", "ORD00026", "ord000266", "ORD999999", "ORD000266x"]
)
@pytest.mark.parametrize(
    "name", ["get_order_details", "check_delay_compensation", "predict_refund_risk"]
)
def test_order_tools_reject_invalid_ids(name, value):
    assert "error" in getattr(tools, name)(value)


@pytest.mark.parametrize(
    "delay,amount", [(-1, 0), (29, 0), (30, 50), (59, 50), (60, 100)]
)
def test_exact_compensation_boundaries(delay, amount):
    assert tools.compensation_amount(delay) == amount


@pytest.mark.parametrize(
    "identifier,promised,actual,amount",
    [
        ("ORD000266", 30, 134, 100),
        ("ORD000047", 41, 99, 50),
        ("ORD000009", 37, 67, 50),
        ("ORD000001", 31, 60, 0),
        ("ORD000002", 29, 37, 0),
    ],
)
def test_real_order_details(identifier, promised, actual, amount):
    details = tools.get_order_details(identifier)
    assert details["promised_eta_min"] == promised
    assert details["actual_delivery_min"] == actual
    assert details["delay_min"] == actual - promised
    assert {
        "city",
        "payment_mode",
        "order_value_inr",
        "membership_level",
    } <= details.keys()
    assert tools.check_delay_compensation(identifier) == {
        "order_id": identifier,
        "delay_min": actual - promised,
        "compensation_inr": amount,
        "policy_id": "P01",
    }


def test_risk_reuses_saved_inference():
    result = tools.predict_refund_risk("ORD000266")
    assert result["risk_probability"] == predict_one(tools._lookup("ORD000266"))
    assert result["flag"] is (result["risk_probability"] >= result["threshold"])
    assert tools.predict_refund_risk.__doc__


def test_policy_tool_preserves_retrieval_and_cutoff(monkeypatch):
    chunks = [{"id": f"P0{i}", "text": "source", "score": 1 / i} for i in (1, 2, 3)]
    monkeypatch.setattr(tools, "load_store", lambda: {"stored": True})
    monkeypatch.setattr(tools, "load_min_score", lambda store: 0.6)

    def retrieve(query, k, store):
        assert (query, k, store) == ("query", 3, {"stored": True})
        return chunks

    monkeypatch.setattr(tools, "retrieve", retrieve)
    assert tools.search_policy("query") == {
        "results": chunks,
        "min_score": 0.6,
        "sufficient": True,
    }
    assert "error" in tools.search_policy(" ")
