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
        assert (
            json.loads(pasted.split("```json\n", 1)[1].split("\n```", 1)[0]) == evidence
        )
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
    assert all(
        f"E{number}: saved executed cells 4/4" in review_output
        for number in range(1, 7)
    )
