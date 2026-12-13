"""F1–F2 runtime inspection and explicit local HTTP evidence; no server startup."""

from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import json
import os
import platform
import subprocess
import sys
from time import perf_counter
from urllib.parse import urlparse
from uuid import uuid4

import httpx

from src.data import PROJECT_ROOT, read_orders
from src.predict import CLEANED_FIELDS, RISK_THRESHOLD
from src.text import TICKET_CATEGORIES


DOCKER_START = "docker compose up care"


NATIVE_START = (
    "python -m uvicorn app:app --host 127.0.0.1 --port 8000 --workers 1"
)


def environment() -> dict:
    """Describe the process that actually executes this function."""
    try:
        xgboost_version = version("xgboost")
    except PackageNotFoundError:
        xgboost_version = version("xgboost-cpu")
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "executable": sys.executable,
        "machine": platform.machine(),
        "logical_cpu_count": os.cpu_count(),
        "packages": {
            name: version(name)
            for name in (
                "numpy", "pandas", "scikit-learn", "fastapi",
                "pydantic", "uvicorn", "httpx", "joblib", "torch",
                "sentence-transformers", "transformers",
            )
        },
        "xgboost_version": xgboost_version,
    }


def server_environment(mode: str) -> dict:
    """Inspect the running Compose service or the current native interpreter.

    Native mode requires the server and notebook to use the same interpreter.
    Docker mode executes only an environment probe inside the running service.
    """
    if mode == "native":
        return environment()
    if mode != "docker":
        raise ValueError("Choose docker or native")
    result = subprocess.run(
        [
            "docker", "compose", "exec", "-T", "care", "python", "-c",
            "import json; from src.api_evaluation import environment; "
            "print(json.dumps(environment()))",
        ],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return json.loads(result.stdout)


def _local_url(base_url: str) -> str:
    parsed = urlparse(base_url)
    if (
        parsed.scheme != "http"
        or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
        or parsed.path not in {"", "/"}
    ):
        raise ValueError("Use a loopback-only HTTP origin")
    return base_url.rstrip("/")


def cleaned_payloads() -> list[dict]:
    """Return real cleaned inputs, excluding target and unrelated derived columns."""
    frame = read_orders("data/processed/orders_clean.csv")
    return json.loads(
        frame.iloc[[0, 265]][list(CLEANED_FIELDS)].to_json(orient="records")
    )


def _call(client, method: str, path: str, payload, context: str) -> dict:
    start = perf_counter()
    response = client.request(
        method, path, **({"json": payload} if payload is not None else {})
    )
    elapsed = (perf_counter() - start) * 1000
    return {
        "method": method,
        "path": path,
        "request": payload,
        "status": response.status_code,
        "response": response.json(),
        "elapsed_ms": elapsed,
        "timing_context": context,
    }


def health_evidence(
    startup_command: str,
    server_env: dict,
    base_url: str = "http://127.0.0.1:8000",
) -> dict:
    """Make one live health call; no server is started by this helper."""
    with httpx.Client(
        base_url=_local_url(base_url), timeout=120,
        trust_env=False, follow_redirects=False,
    ) as client:
        row = _call(
            client, "GET", "/health", None,
            "First health call in this run; risk artifact may already be cached. "
            "Not a controlled cold measurement.",
        )
    return {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "startup_command": startup_command,
        "server_environment": server_env,
        "client_environment": environment(),
        "base_url": base_url,
        "calls": [row],
        "checks": {
            "health_ok_v2": row["status"] == 200
            and row["response"] == {"status": "ok", "model_version": "v2"}
        },
    }


def live_requests(
    startup_command: str,
    server_env: dict,
    base_url: str = "http://127.0.0.1:8000",
) -> dict:
    """Capture actual health and POST responses, including same-session follow-up."""
    evidence = health_evidence(startup_command, server_env, base_url)
    first, second = cleaned_payloads()
    invalid = dict(first)
    del invalid["customer_id"]
    session = f"part-f-{uuid4().hex}"
    cases = [
        ("/predict-risk", first, 200),
        ("/predict-risk", second, 200),
        ("/predict-risk", invalid, 422),
        ("/triage", {"text": "my order has not arrived and it is late"}, 200),
        ("/triage", {"text": "Payment failed but money was deducted from my account"}, 200),
        ("/triage", {"text": "   "}, 422),
        ("/ask", {"message": "My order ORD000266 was very late.", "session_id": session}, 200),
        ("/ask", {"message": "Will I get any compensation for it?", "session_id": session}, 200),
        ("/ask", {"message": "How long does a card refund take?"}, 422),
        ("/ask", {"message": "Where is ORD00026?", "session_id": session + "-malformed"}, 200),
        ("/ask", {
            "message": "ORD999999 never reached me",
            "session_id": session + "-unknown",
        }, 200),
    ]
    seen = set()
    with httpx.Client(
        base_url=_local_url(base_url), timeout=120,
        trust_env=False, follow_redirects=False,
    ) as client:
        for path, payload, expected in cases:
            context = (
                "First POST to this route in this run; lazy dependencies may be cold. "
                "Server may have earlier traffic."
                if path not in seen
                else "Later call in this run; dependencies used by earlier calls "
                "may be warm."
            )
            row = _call(client, "POST", path, payload, context)
            evidence["calls"].append(row)
            evidence["checks"][f"call_{len(evidence['calls'])}_status"] = (
                row["status"] == expected
            )
            seen.add(path)
    asks = [row for row in evidence["calls"] if row["path"] == "/ask"]
    def actions(row):
        return [item["action"] for item in row["response"].get("trace", [])]

    followup = asks[1]["response"]
    evidence["checks"].update({
        "same_session_order_followup": (
            asks[0]["request"]["session_id"] == asks[1]["request"]["session_id"]
        ),
        "followup_remembers_order": (
            followup.get("perception", {}).get("order_candidates") == []
            and any(
                item.get("action_input", {}).get("order_id") == "ORD000266"
                for item in followup.get("trace", [])
            )
            and "104" in followup.get("answer", "")
            and "100" in followup.get("answer", "")
        ),
        "malformed_no_tools": asks[3]["status"] == 200 and actions(asks[3]) == [],
        "unknown_only_lookup": (
            asks[4]["status"] == 200 and actions(asks[4]) == ["get_order_details"]
        ),
    })
    for index, row in enumerate(evidence["calls"], 1):
        body = row["response"]
        if row["path"] == "/predict-risk" and row["status"] == 200:
            probability = body.get("risk_probability")
            evidence["checks"][f"call_{index}_risk_contract"] = (
                isinstance(probability, (int, float))
                and not isinstance(probability, bool)
                and 0 <= probability <= 1
                and body.get("threshold") == RISK_THRESHOLD
                and body.get("flag") is (probability >= RISK_THRESHOLD)
            )
        elif row["path"] == "/triage" and row["status"] == 200:
            confidence = body.get("confidence")
            evidence["checks"][f"call_{index}_triage_contract"] = (
                body.get("category") in TICKET_CATEGORIES
                and isinstance(confidence, (int, float))
                and not isinstance(confidence, bool)
                and 0 <= confidence <= 1
            )
        elif row["path"] == "/ask" and row["status"] == 200:
            evidence["checks"][f"call_{index}_agent_contract"] = (
                isinstance(body.get("answer"), str)
                and isinstance(body.get("trace"), list)
                and all(
                    set(item) == {"thought", "action", "action_input", "observation"}
                    for item in body["trace"]
                )
            )
    return evidence


def _json(value) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)


def http_report(evidence: dict, task="F2") -> str:
    """Return one complete replacement block for docs/api_log.md."""
    context = {
        key: value for key, value in evidence.items()
        if key not in {"calls", "checks"}
    }
    lines = [
        f"<!-- BEGIN {task} -->", "", "#### Runtime context", "", "```json",
        _json(context), "```", "",
    ]
    for index, row in enumerate(evidence["calls"], 1):
        lines.extend([
            f"#### Request {index} — {row['method']} {row['path']}", "",
            f"HTTP {row['status']}; elapsed {row['elapsed_ms']:.6f} ms "
            "(perf_counter, client round trip).",
            "", row["timing_context"], "", "Request JSON:", "", "```json", _json(row["request"]),
            "```", "", "Response JSON:", "", "```json", _json(row["response"]), "```", "",
        ])
    lines.extend([
        "#### Checks", "", "```json", _json(evidence["checks"]), "```", "",
        "These are local synthetic requests. HTTP timings include serialization, "
        "transport and inference; they are not controlled cold-start or "
        "production latency estimates.", "", f"<!-- END {task} -->",
    ])
    return "\n".join(lines)
