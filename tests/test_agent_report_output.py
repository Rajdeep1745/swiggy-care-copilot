"""E7 final report and saved-notebook evidence contracts without inference."""

import json

import pytest

from src.agent_evaluation import RATIONALE, report_block
from src.data import PROJECT_ROOT
from src.tool_evaluation import report_block as tool_report_block

NOTEBOOKS = [
    "24_e1_four_local_tools.ipynb",
    "25_e2_agent_routing.ipynb",
    "26_e3_validation_and_tool_order.ipynb",
    "27_e4_three_part_memory.ipynb",
    "28_e5_scripted_conversation.ipynb",
    "29_e6_fresh_session_scenarios.ipynb",
    "30_e7_single_agent_rationale.ipynb",
]


@pytest.mark.parametrize("number,filename", list(enumerate(NOTEBOOKS, 1)))
def test_saved_notebooks_and_report_preserve_each_subpart(number, filename):
    notebook = json.loads(
        (PROJECT_ROOT / "notebooks" / filename).read_text(encoding="utf-8")
    )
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

    part = f"E{number}"
    report = (PROJECT_ROOT / "docs/agent_report.md").read_text(encoding="utf-8")
    start, end = f"<!-- {part}_RESULTS_START -->", f"<!-- {part}_RESULTS_END -->"
    assert report.count(start) == report.count(end) == 1
    pasted = report.split(start, 1)[1].split(end, 1)[0]
    if number == 7:
        assert "\n".join(RATIONALE) in pasted
        evidence = {"rationale": RATIONALE}
    else:
        evidence = json.loads(stdout(cells[1]))
        if number == 1:
            actual = json.loads(pasted.split("```json\n", 1)[1].split("\n```", 1)[0])
            assert actual == evidence["normal"]
            assert all(
                str(row["score"]) in pasted for row in evidence["search"]["results"]
            )
            assert all(
                f"| {row['delay_min']}" in pasted for row in evidence["boundaries"]
            )
        elif number in (2, 3):
            assert all(row["answer"] in pasted for row in evidence)
            if number == 2:
                assert all(
                    str(row["perception"]["confidence"]) in pasted for row in evidence
                )
        elif number in (4, 5):
            for row in evidence["turns"]:
                section = pasted.split(f"#### Turn {row['turn']}\n", 1)[1].split(
                    "#### Turn ", 1
                )[0]
                assert row["message"] in section and row["answer"] in section
                assert f"History: {row['memory']['history_words']} words" in section
                assert all(
                    item["text"] in section and str(item["score"]) in section
                    for item in row["memory"]["recalled"]
                )
        else:
            assert all(row["answer"] in pasted for row in evidence["turns"])
            assert all(row["message"] in pasted for row in evidence["table"])
    printer = tool_report_block if number == 1 else report_block
    assert printer(part, evidence).strip() == stdout(cells[3]).strip()


def test_single_agent_discussion_and_prior_notebook_review():
    assert 6 <= len(RATIONALE) <= 10
    discussion = "\n".join(RATIONALE)
    assert "four tightly scoped, read-only tools" in discussion
    assert "small editable handbook" in discussion
    assert "larger workflows" in discussion
    assert all(
        role in discussion
        for role in ("intake specialist", "order specialist", "policy specialist")
    )
    assert all(
        payload in discussion
        for payload in (
            "validated order details",
            "classification",
            "risk probability",
            "citation IDs",
            "action traces",
        )
    )
    assert "remain hypothetical" in discussion
    notebook = json.loads(
        (PROJECT_ROOT / "notebooks" / NOTEBOOKS[-1]).read_text(encoding="utf-8")
    )
    review_output = "".join(
        "".join(output.get("text", []))
        for cell in notebook["cells"]
        for output in cell.get("outputs", [])
        if output["output_type"] == "stream" and output["name"] == "stdout"
    )
    for filename in NOTEBOOKS[:-1]:
        prior = json.loads(
            (PROJECT_ROOT / "notebooks" / filename).read_text(encoding="utf-8")
        )
        actions = [
            cell
            for cell in prior["cells"]
            if cell["cell_type"] == "code" and "".join(cell["source"]).strip()
        ]
        assert len(actions) == 4 and all(
            cell["execution_count"] is not None for cell in actions
        )
