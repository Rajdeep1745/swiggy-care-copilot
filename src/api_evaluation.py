"""F1 runtime inspection and explicit live health evidence; no server startup."""

from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import json
import os
import platform
import subprocess
import sys
from time import perf_counter
from urllib.parse import urlparse

import httpx

from src.data import PROJECT_ROOT, read_orders
from src.predict import CLEANED_FIELDS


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


def _json(value) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)


def http_report(evidence: dict, task="F1") -> str:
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
