"""E5 saved transcript contracts; no training or model downloads."""

import json

from src.agent_evaluation import SCRIPT, report_block
from src.data import PROJECT_ROOT


def _saved_session():
    path = PROJECT_ROOT / "notebooks/28_e5_scripted_conversation.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    cells = [
        cell
        for cell in notebook["cells"]
        if cell["cell_type"] == "code" and "".join(cell["source"]).strip()
    ]
    assert len(cells) == 4
    assert all(cell["execution_count"] is not None for cell in cells)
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


def test_exact_script_and_chronological_saved_transcript():
    expected = [
        "Hi, I am Aarav from Pune.",
        "My order ORD000266 was very late.",
        "Will I get any compensation for it?",
        "Also what is the refund timeline for UPI?",
        "Can I use two promo codes next time?",
        "How do I change my registered mobile number?",
        "Do Gold members get free delivery?",
        "The app freezes on the cart page.",
        "What is the cancellation fee after the restaurant accepts?",
        "Is Cash on Delivery allowed for a 2500 rupee order?",
        "Remind me which order I complained about and what is my name?",
        "What did I ask earlier about changing my number?",
    ]
    evidence, _ = _saved_session()
    assert SCRIPT == expected == [row["message"] for row in evidence["turns"]]
    assert [row["turn"] for row in evidence["turns"]] == list(range(1, 13))
    assert evidence["full_messages"] == 24 and evidence["vectors"] == 12
    for row in evidence["turns"]:
        metadata = row["memory"]
        assert metadata["history_words"] == sum(
            len(item["text"].split()) for item in metadata["history"]
        )
        assert metadata["history_words"] <= 150
        assert all(item["turn"] < row["turn"] for item in metadata["recalled"])
        assert len(row["answer"].split()) < 80


def test_three_required_memory_outcomes_and_exact_action_order():
    evidence, _ = _saved_session()
    turns = evidence["turns"]
    assert all(evidence["checks"].values())
    assert all(
        value in turns[2]["answer"] for value in ("ORD000266", "104", "100", "[P01]")
    )
    assert all(
        value in turns[10]["answer"] for value in ("Aarav", "ORD000266", "[MEMORY]")
    )
    assert turns[10]["memory"]["older_messages_omitted"]
    assert not any(
        "Aarav" in item["text"] or "ORD000266" in item["text"]
        for item in turns[10]["memory"]["history"]
    )
    recalled = turns[11]["memory"]["recalled"][0]
    assert recalled["turn"] == 6 and recalled["text"] == SCRIPT[5]
    assert (
        "turn 6" in turns[11]["answer"]
        and "registered mobile number" in turns[11]["answer"]
    )
    assert SCRIPT[5] not in [item["text"] for item in turns[11]["memory"]["history"]]
    for index, row in enumerate(turns):
        expected = (
            ["get_order_details", "check_delay_compensation", "predict_refund_risk"]
            if index in (1, 2)
            else ["search_policy"] if 3 <= index <= 9 else []
        )
        assert (
            row["tools_called"] == expected == [item["action"] for item in row["trace"]]
        )
        assert all(
            set(item) == {"thought", "action", "action_input", "observation"}
            for item in row["trace"]
        )
        assert all(
            len(item["observation"]["results"]) == 3
            for item in row["trace"]
            if item["action"] == "search_policy"
        )


def test_report_preserves_complete_measured_transcript_and_printer():
    evidence, printed = _saved_session()
    report = (PROJECT_ROOT / "docs/agent_report.md").read_text(encoding="utf-8")
    block = report.split("<!-- E5_RESULTS_START -->", 1)[1].split(
        "<!-- E5_RESULTS_END -->", 1
    )[0]
    for row in evidence["turns"]:
        section = block.split(f"#### Turn {row['turn']}\n", 1)[1].split(
            "#### Turn ", 1
        )[0]
        assert row["message"] in section and row["answer"] in section
        assert "Tools: " + (", ".join(row["tools_called"]) or "None") + "." in section
        assert (
            f"History: {row['memory']['history_words']} words; older messages omitted: {str(row['memory']['older_messages_omitted']).lower()}."
            in section
        )
        assert all(
            item["text"] in section and str(item["score"]) in section
            for item in row["memory"]["recalled"]
        )
    assert report_block("E5", evidence).strip() == printed.strip()
