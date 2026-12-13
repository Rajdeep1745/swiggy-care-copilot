"""E6 scenario evidence and public-tool boundaries without fitting models."""

import json

import pytest

from src import tools
from src.agent_evaluation import SCENARIOS, report_block
from src.data import PROJECT_ROOT


def _saved_scenarios():
    notebook = json.loads(
        (PROJECT_ROOT / "notebooks/29_e6_fresh_session_scenarios.ipynb").read_text(
            encoding="utf-8"
        )
    )
    cells = [
        cell
        for cell in notebook["cells"]
        if cell["cell_type"] == "code" and "".join(cell["source"]).strip()
    ]
    assert len(cells) == 4 and all(
        cell["execution_count"] is not None for cell in cells
    )
    assert not any(
        output["output_type"] == "error" for cell in cells for output in cell["outputs"]
    )

    def stdout(cell):
        return "".join(
            "".join(output["text"])
            for output in cell["outputs"]
            if output["output_type"] == "stream" and output["name"] == "stdout"
        )

    return json.loads(stdout(cells[1])), stdout(cells[3])


def test_eight_exact_messages_and_fresh_session_evidence():
    evidence, _ = _saved_scenarios()
    messages = [
        "ORD000266 was delivered so late, what do I get?",
        "Order ORD000047 arrived late",
        "ORD000009 reached after a long wait",
        "ORD000001 was a bit late",
        "ORD000002 was fine, just checking the status",
        "ORD999999 never reached me",
        "Where is ORD00026?",
        "How long does a card refund take?",
    ]
    assert [row[0] for row in SCENARIOS] == messages
    assert [row["message"] for row in evidence["turns"]] == messages
    assert [row["message"] for row in evidence["table"]] == messages
    assert evidence["all_matched"] and all(row["match"] for row in evidence["table"])
    for row in evidence["turns"]:
        assert row["turn"] == 1
        assert row["memory"]["history"] == row["memory"]["recalled"] == []
        assert row["memory"]["history_words"] == 0
        assert row["memory"]["older_messages_omitted"] is False
        assert len(row["answer"].split()) < 80
        assert all(
            set(item) == {"thought", "action", "action_input", "observation"}
            for item in row["trace"]
        )


def test_measured_order_values_refusals_and_policy_answer():
    evidence, _ = _saved_scenarios()
    expected = [
        (30, 134, 104, 100),
        (41, 99, 58, 50),
        (37, 67, 30, 50),
        (31, 60, 29, 0),
        (29, 37, 8, 0),
    ]
    for row, turn, (promised, actual, delay, amount) in zip(
        evidence["table"], evidence["turns"], expected
    ):
        assert (
            row["promised"],
            row["actual"],
            row["delay_min"],
            row["compensation_inr"],
        ) == (promised, actual, delay, amount)
        assert row["expected_delay"] == delay and row["expected_inr"] == amount
        assert turn["tools_called"] == [
            "get_order_details",
            "check_delay_compensation",
            "predict_refund_risk",
        ]
        details, compensation, risk = [item["observation"] for item in turn["trace"]]
        assert (
            details["actual_delivery_min"] - details["promised_eta_min"]
            == compensation["delay_min"]
            == delay
        )
        assert (
            compensation["compensation_inr"] == amount
            and compensation["policy_id"] == "P01"
        )
        assert f"INR {amount}" in turn["answer"] and "[P01]" in turn["answer"]
        assert 0 <= risk["risk_probability"] <= 1
        assert risk["threshold"] == 0.2 and risk["flag"] is (
            risk["risk_probability"] >= 0.2
        )
    unknown, malformed, policy = evidence["turns"][5:]
    assert unknown["tools_called"] == ["get_order_details"]
    assert "not found" in unknown["trace"][0]["observation"]["error"]
    assert "Sorry" in unknown["answer"] and unknown["memory"]["prompt_used"] is False
    assert malformed["trace"] == [] and "Please" in malformed["answer"]
    assert malformed["memory"]["prompt_used"] is False
    assert policy["tools_called"] == ["search_policy"]
    assert "[P02]" in policy["answer"] and "5 to 7 business days" in policy["answer"]
    assert "approved" in policy["answer"]
    results = policy["trace"][0]["observation"]["results"]
    assert len(results) == 3 and results[0]["id"] == "P02"
    assert all(
        left["score"] >= right["score"] for left, right in zip(results, results[1:])
    )


@pytest.mark.parametrize(
    "delay,amount", [(-5, 0), (29, 0), (30, 50), (59, 50), (60, 100)]
)
def test_public_compensation_tool_exact_boundaries(monkeypatch, delay, amount):
    monkeypatch.setattr(
        tools,
        "_lookup",
        lambda order_id: {"promised_eta_min": 100, "actual_delivery_min": 100 + delay},
    )
    assert tools.check_delay_compensation("ORD123456") == {
        "order_id": "ORD123456",
        "delay_min": delay,
        "compensation_inr": amount,
        "policy_id": "P01",
    }


def test_report_table_json_and_printer_preserve_all_eight_scenarios():
    evidence, printed = _saved_scenarios()
    report = (PROJECT_ROOT / "docs/agent_report.md").read_text(encoding="utf-8")
    block = report.split("<!-- E6_RESULTS_START -->", 1)[1].split(
        "<!-- E6_RESULTS_END -->", 1
    )[0]
    lines = [line for line in block.splitlines() if line.startswith("|")]
    headers = [cell.strip() for cell in lines[0].strip("|").split("|")]
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines[2:]]
    assert len(rows) == len(evidence["table"]) == 8
    for expected, values in zip(evidence["table"], rows):
        parsed = dict(zip(headers, values))
        assert parsed == {key: str(value) for key, value in expected.items()}
    assert all(row["answer"] in block for row in evidence["turns"])
    assert report_block("E6", evidence).strip() == printed.strip()
    assert all(
        row["message"] in block.split("```json", 1)[0] for row in evidence["table"]
    )
