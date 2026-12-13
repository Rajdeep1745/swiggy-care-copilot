"""Regression checks for report formatting and verbatim policy examples."""

import ast
from contextlib import redirect_stdout
import io
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*_d[1-7]_*.ipynb"))


@pytest.mark.parametrize("notebook_path", NOTEBOOKS, ids=lambda path: path.stem)
def test_report_output_fits_document_slot_and_preserves_quoted_policy(notebook_path):
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    part = notebook_path.name.split("_")[1].upper()
    sources = [
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    ]
    setup = next(source for source in sources if "def report_block(" in source)
    printer = next(
        node
        for node in ast.parse(setup).body
        if isinstance(node, ast.FunctionDef) and node.name == "report_block"
    )
    namespace = {}
    exec(
        compile(
            ast.Module(body=[printer], type_ignores=[]), "<report printer>", "exec"
        ),
        namespace,
    )
    body = (
        "Measured report text.\n\n### Example heading\n\n"
        "```text\n## P02 - Refund Timelines\nOriginal handbook slice.\n```"
    )
    with redirect_stdout(io.StringIO()) as captured:
        namespace["report_block"](part, body)
    output = captured.getvalue()
    assert output.startswith(f"<!-- BEGIN {part} -->\nMeasured report text.")
    assert output.endswith(f"\n<!-- END {part} -->\n")
    assert "Destination:" not in output
    assert "#### Example heading" in output
    assert "```text\n## P02 - Refund Timelines\nOriginal handbook slice.\n```" in output
    assert "notebook results" not in output

    report = (ROOT / "docs/rag_report.md").read_text(encoding="utf-8")
    begin, end = f"<!-- BEGIN {part} -->", f"<!-- END {part} -->"
    assert report.count(begin) == report.count(end) == 1
    start = report.index(begin)
    finish = report.index(end, start) + len(end)
    section_start = report.rindex(f"## {part} —", 0, start)
    assert "### Results" in report[section_start:start]
    pasted = report[:start] + output.rstrip() + report[finish:]
    assert pasted.count(begin) == pasted.count(end) == 1
    assert pasted[:start] == report[:start]
    assert pasted.endswith(report[finish:])
    remaining = pasted[pasted.index(end, start) :]
    if part != "D7":
        assert f"## D{int(part[1:]) + 1} —" in remaining
    else:
        assert remaining.strip().endswith(end)


@pytest.mark.parametrize("notebook_path", NOTEBOOKS, ids=lambda path: path.stem)
def test_final_report_cell_has_no_destination_or_gate_prints(notebook_path):
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    report_cells = [
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
        and "report_block(" in "".join(cell["source"])
        and "def report_block(" not in "".join(cell["source"])
    ]
    assert len(report_cells) == 1
    calls = [
        node.func.id
        for node in ast.walk(ast.parse(report_cells[0]))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]
    assert calls.count("report_block") == 1
    assert "print" not in calls
    assert "display" not in calls
