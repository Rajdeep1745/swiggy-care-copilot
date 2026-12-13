"""Terminal interaction checks with inference stand-ins; no fitting or server."""

import pytest

import demo


def run_demo(monkeypatch, capsys, entries):
    values = iter(entries)
    monkeypatch.setattr("builtins.input", lambda prompt: next(values))
    demo.main()
    return capsys.readouterr().out


def test_chat_reuses_session_and_reset_clears_trace(monkeypatch, capsys):
    sessions = []

    def agent(message, session):
        sessions.append(session)
        return {
            "answer": message,
            "trace": [{"action": "get_order_details", "observation": {"ok": True}}],
        }

    monkeypatch.setattr(demo, "run_agent", agent)
    output = run_demo(
        monkeypatch, capsys,
        ["1", "first", "followup", "/back", "4", "5", "4", "1", "new", "/back", "0"],
    )
    assert sessions[0] is sessions[1]
    assert sessions[2] is not sessions[0]
    assert '"observation"' in output
    assert "No chat response yet." in output
    assert "Tools: get_order_details" in output


def test_triage_and_risk_use_existing_functions(monkeypatch, capsys):
    calls = []

    def classify(text):
        calls.append(text)
        return "late_delivery", 0.9

    def risk(order_id):
        calls.append(order_id)
        return {"risk_probability": 0.3, "threshold": 0.2, "flag": True}

    monkeypatch.setattr(demo, "classify_ticket", classify)
    monkeypatch.setattr(demo, "predict_refund_risk", risk)
    output = run_demo(monkeypatch, capsys, ["2", "late food", "3", "ORD000266", "0"])
    assert calls == ["late food", "ORD000266"]
    assert '"category": "late_delivery"' in output
    assert '"flag": true' in output


def test_invalid_menu_and_empty_inputs_do_not_call_inference(monkeypatch, capsys):
    def forbidden(*args):
        pytest.fail("Invalid input reached inference")

    monkeypatch.setattr(demo, "run_agent", forbidden)
    monkeypatch.setattr(demo, "classify_ticket", forbidden)
    output = run_demo(monkeypatch, capsys, ["9", "2", "  ", "1", "", "/back", "0"])
    assert "Choose a menu number" in output
    assert "Enter ticket text containing words." in output
    assert "Enter a nonblank message." in output


def test_invalid_order_error_is_shown(monkeypatch, capsys):
    output = run_demo(monkeypatch, capsys, ["3", "ORD123", "0"])
    assert "exactly six digits" in output


@pytest.mark.parametrize("chat_mode", [False, True])
def test_artifact_failure_is_safe_and_menu_continues(monkeypatch, capsys, chat_mode):
    def unavailable(*args):
        raise OSError("private/path/secret")

    monkeypatch.setattr(demo, "classify_ticket", unavailable)
    monkeypatch.setattr(demo, "run_agent", unavailable)
    entries = ["1", "help", "/back", "0"] if chat_mode else ["2", "late food", "0"]
    output = run_demo(monkeypatch, capsys, entries)
    assert "inference is unavailable" in output.lower()
    assert "private/path" not in output
    assert "Demo closed." in output


@pytest.mark.parametrize("exception", [EOFError, KeyboardInterrupt])
def test_interrupted_input_exits_cleanly(monkeypatch, capsys, exception):
    def interrupted(prompt):
        raise exception

    monkeypatch.setattr("builtins.input", interrupted)
    demo.main()
    assert "Demo closed." in capsys.readouterr().out
