"""F2 HTTP evidence checks with transport stand-ins; no live measurements."""


import json

import httpx
import pytest

from src import api_evaluation as evaluation


@pytest.mark.parametrize("url", [
    "https://127.0.0.1:8000", "http://example.com", "http://127.0.0.1.example.com",
    "http://user@localhost", "http://localhost/path", "http://localhost?query=1",
])
def test_http_capture_restricts_origin_to_loopback(url):
    with pytest.raises(ValueError, match="loopback"):
        evaluation._local_url(url)


def test_http_report_retains_actual_status_bodies_and_context(monkeypatch):
    client_class = httpx.Client
    response = {"status": "ok", "model_version": "v2"}
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=response))
    monkeypatch.setattr(
        evaluation.httpx, "Client",
        lambda **kw: client_class(transport=transport, **kw),
    )
    times = iter([10.0, 10.125])
    monkeypatch.setattr(evaluation, "perf_counter", lambda: next(times))
    result = evaluation.health_evidence("test-only startup label", {"test_only": True})
    assert result["calls"][0]["elapsed_ms"] == 125
    assert result["checks"] == {"health_ok_v2": True}
    report = evaluation.http_report(result, "F1")
    assert report.startswith("<!-- BEGIN F1 -->")
    assert report.endswith("<!-- END F1 -->")
    assert '"model_version": "v2"' in report
    assert "HTTP 200; elapsed 125.000000 ms" in report
    assert "Not a controlled cold" in report


def test_live_cases_capture_rejections_and_same_session_with_transport_standin(monkeypatch):
    client_class = httpx.Client
    requests = []

    def respond(request):
        path = request.url.path
        payload = json.loads(request.content) if request.content else None
        requests.append((path, payload))
        if path == "/health":
            return httpx.Response(200, json={"status": "ok", "model_version": "v2"})
        if path == "/predict-risk":
            body = {"risk_probability": 0.2, "threshold": 0.2, "flag": True}
            status = 200 if "customer_id" in payload else 422
        elif path == "/triage":
            body = {"category": "late_delivery", "confidence": 0.8}
            status = 200 if payload["text"].strip() else 422
        else:
            status = 200 if "session_id" in payload else 422
            message = payload["message"]
            names = [] if "ORD00026?" in message else ["get_order_details"]
            body = {
                "answer": "ORD000266 delay 104 minutes INR 100.",
                "perception": {"order_candidates": []},
                "trace": [{"thought": "test stand-in", "action": name,
                           "action_input": {"order_id": "ORD000266"}, "observation": {}}
                          for name in names],
            }
        return httpx.Response(status, json=body)

    transport = httpx.MockTransport(respond)
    monkeypatch.setattr(
        evaluation.httpx, "Client",
        lambda **kw: client_class(transport=transport, **kw),
    )
    monkeypatch.setattr(evaluation, "perf_counter", lambda: 1.0)
    result = evaluation.live_requests("test-only", {"test_only": True})
    assert len(result["calls"]) == 12
    assert all(result["checks"].values())
    asks = [payload for path, payload in requests if path == "/ask"]
    assert asks[0]["session_id"] == asks[1]["session_id"]
    for path in ("/predict-risk", "/triage", "/ask"):
        rows = [row for row in result["calls"] if row["path"] == path]
        assert len(rows) >= 3
        assert any(row["status"] == 422 for row in rows)
