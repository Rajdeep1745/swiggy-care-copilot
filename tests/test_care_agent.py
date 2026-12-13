"""E2–E4 routing, validation and memory integration tests without training."""

from copy import deepcopy
import json

import numpy as np
import pytest

from src import agent, memory, tools


@pytest.fixture
def environment(monkeypatch):
    monkeypatch.setattr(
        memory, "encode_texts", lambda texts, **kwargs: np.ones((len(texts), 384))
    )
    monkeypatch.setattr(agent, "classify_ticket", lambda text: ("refund_status", 0.8))
    calls = []
    for name in (
        "get_order_details",
        "check_delay_compensation",
        "predict_refund_risk",
    ):
        original = getattr(tools, name)

        def spy(value, name=name, original=original):
            calls.append((name, value))
            if name == "predict_refund_risk":
                return {"risk_probability": 0.7, "flag": True, "threshold": 0.2}
            return original(value)

        monkeypatch.setattr(tools, name, spy)

    def search(query):
        calls.append(("search_policy", query))
        return {
            "results": [
                {
                    "id": "P02",
                    "text": "Card refunds take 5 to 7 business days after approval.",
                    "score": 0.7,
                }
            ],
            "sufficient": True,
        }

    monkeypatch.setattr(tools, "search_policy", search)
    return calls


def test_multiple_ids_and_ordinary_order_word(environment):
    result = agent.run_agent("My order ORD000266 and order ORD000002.", memory.Memory())
    assert [value for name, value in environment if name == "get_order_details"] == [
        "ORD000266",
        "ORD000002",
    ]
    assert len(result["trace"]) == 6
    assert (
        agent.order_candidates("The order is late, please check ordering status.") == []
    )


def test_declarative_app_complaint_uses_real_category_names(environment, monkeypatch):
    monkeypatch.setattr(agent, "classify_ticket", lambda text: ("app_or_account", 0.8))
    result = agent.run_agent("The app freezes on the cart page.", memory.Memory())
    assert [name for name, _ in environment] == ["search_policy"]
    assert len(result["trace"]) == 1


@pytest.mark.parametrize(
    "identifier,delay,amount",
    [
        ("ORD000266", 104, 100),
        ("ORD000047", 58, 50),
        ("ORD000009", 30, 50),
        ("ORD000001", 29, 0),
        ("ORD000002", 8, 0),
    ],
)
def test_explicit_id_overrides_category_and_grounded_mock(
    environment, identifier, delay, amount
):
    result = agent.run_agent(f"Check ({identifier}).", memory.Memory())
    assert [name for name, _ in environment] == [
        "get_order_details",
        "check_delay_compensation",
        "predict_refund_risk",
    ]
    assert result["trace"][1]["observation"]["delay_min"] == delay
    assert result["trace"][1]["observation"]["compensation_inr"] == amount
    assert f"INR {amount}" in result["answer"] and "[P01]" in result["answer"]
    assert len(result["answer"].split()) < 80
    assert "##" not in result["answer"]
    assert all(
        set(row) == {"thought", "action", "action_input", "observation"}
        for row in result["trace"]
    )
    json.dumps(result, allow_nan=False)


def test_semantic_recall_grounding_uses_rank_not_fixed_turn(environment, monkeypatch):
    session = memory.Memory()
    monkeypatch.setattr(
        session,
        "recall",
        lambda query: [
            {"turn": 3, "text": "How can I change my mobile number?", "score": 0.9}
        ],
    )
    result = agent.run_agent("What did I ask earlier about my number?", session)
    assert "turn 3" in result["answer"] and "mobile number" in result["answer"]
    assert environment == [] and "[MEMORY]" in result["answer"]


def test_insufficient_policy_is_exact_refusal(environment, monkeypatch):
    monkeypatch.setattr(
        tools,
        "search_policy",
        lambda query: {
            "results": [{"id": "P02", "text": "Irrelevant source."}],
            "sufficient": False,
        },
    )
    result = agent.run_agent("What is the refund policy?", memory.Memory())
    assert result["answer"] == "No policy found for this question."


def test_policy_context_does_not_mutate_tool_observation(environment, monkeypatch):
    observation = {
        "results": [
            {"id": identifier, "text": "Policy source.", "score": score}
            for identifier, score in (("P02", 0.9), ("P01", 0.5), ("P05", 0.3))
        ],
        "sufficient": True,
        "min_score": 0.1,
    }
    expected = deepcopy(observation)
    monkeypatch.setattr(tools, "search_policy", lambda query: observation)
    result = agent.run_agent("How long does a card refund take?", memory.Memory())
    assert observation == expected
    assert result["trace"][0]["observation"] == expected
    assert len(result["trace"][0]["observation"]["results"]) == 3


def test_prompt_contains_observations_facts_history_and_recall(
    environment, monkeypatch
):
    captured = []
    original = agent.build_prompt

    def build(*args, **kwargs):
        prompt = original(*args, **kwargs)
        captured.append(prompt)
        return prompt

    monkeypatch.setattr(agent, "build_prompt", build)
    session = memory.Memory()
    agent.run_agent("My name is Mira from Jaipur.", session)
    result = agent.run_agent("Check ORD000266.", session)
    assert all(
        value in captured[-1]
        for value in ("tool_results", "key_facts", "buffer", "recalled", "Mira")
    )
    assert result["memory"]["history_words"] <= 150


@pytest.mark.parametrize(
    "text",
    [
        "",
        "  ",
        "ORD00026",
        "ORD0002667",
        "ord000266",
        "ORDABC123",
        "ORD000266 and ORD00026",
    ],
)
def test_invalid_input_zero_actual_tools(environment, text):
    session = memory.Memory()
    session.key_facts["order_id"] = "ORD000266"
    result = agent.run_agent(text, session)
    assert result["trace"] == [] and environment == []
    assert "Please" in result["answer"]
    assert session.key_facts["order_id"] == "ORD000266"


def test_unknown_order_short_circuits_actual_calls(environment):
    result = agent.run_agent("ORD999999 never reached me", memory.Memory())
    assert environment == [("get_order_details", "ORD999999")]
    assert len(result["trace"]) == 1 and "not found" in result["answer"]


def test_compensation_followup_facts_and_policy_independence(environment):
    session = memory.Memory()
    agent.run_agent("Hi, I am Aarav from Pune.", session)
    agent.run_agent("My order ORD000266 was late.", session)
    environment.clear()
    result = agent.run_agent("Will I get compensation for it?", session)
    assert environment[0] == ("get_order_details", "ORD000266")
    assert all(value in result["answer"] for value in ("ORD000266", "104", "100"))
    environment.clear()
    fact = agent.run_agent(
        "Remind me which order I complained about and what is my name?", session
    )
    assert environment == []
    assert all(value in fact["answer"] for value in ("Aarav", "ORD000266", "[MEMORY]"))
    result = agent.run_agent("How long does a card refund take?", session)
    assert [name for name, _ in environment] == ["search_policy"]
    assert "[P02]" in result["answer"]
