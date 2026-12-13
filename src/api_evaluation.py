"""Explicit Part F HTTP evidence and prediction-only benchmark entry points."""

import argparse
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.parse import urlparse
from uuid import uuid4

import httpx
import numpy as np
import pandas as pd

from scripts.part_a import markdown_table
from src.data import PROJECT_ROOT, read_orders
from src.predict import CLEANED_FIELDS, RISK_THRESHOLD, predict_batch, predict_one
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


def parity_evidence() -> dict:
    """Check 20 fixed varied rows without fitting or replacing any saved file."""
    frame = read_orders("data/processed/orders_clean.csv")
    rows = frame.iloc[np.linspace(0, len(frame) - 1, 20, dtype=int)].copy()
    singles = np.array([predict_one(row) for row in rows.to_dict("records")])
    with TemporaryDirectory(prefix="care-parity-") as directory:
        source = Path(directory) / "input.csv"
        output = Path(directory) / "output.csv"
        rows.to_csv(source, index=False)
        batch = predict_batch(source, output)
        restored = pd.read_csv(output)
    probabilities = batch.risk_probability.to_numpy()
    checks = {
        "twenty_rows": len(rows) == 20,
        "both_city_tiers": rows.city_tier.nunique() == 2,
        "in_memory_atol_1e_9_rtol_0": bool(
            np.allclose(probabilities, singles, atol=1e-9, rtol=0)
        ),
        "csv_atol_1e_6_rtol_0": bool(
            np.allclose(restored.risk_probability, singles, atol=1e-6, rtol=0)
        ),
        "identical_flags": bool(
            np.array_equal(batch.flag, singles >= RISK_THRESHOLD)
            and np.array_equal(restored.flag, batch.flag)
        ),
        "stable_order": (
            rows.order_id.tolist()
            == batch.order_id.tolist()
            == restored.order_id.tolist()
        ),
    }
    table = pd.DataFrame({
        "order_id": rows.order_id.to_numpy(),
        "city_tier": rows.city_tier.to_numpy(),
        "payment_mode": rows.payment_mode.to_numpy(),
        "single_probability": singles,
        "batch_probability": probabilities,
        "csv_probability": restored.risk_probability,
        "flag": batch.flag,
    })
    return {
        "table": table,
        "checks": checks,
        "max_in_memory_difference": float(np.max(np.abs(probabilities - singles))),
        "max_csv_difference": float(np.max(np.abs(restored.risk_probability - singles))),
    }


def warm_benchmark() -> dict:
    """Measure 100 single calls and one full 4,000-row batch including CSV I/O."""
    source = PROJECT_ROOT / "data/processed/orders_clean.csv"
    frame = read_orders(source)
    if len(frame) != 4000:
        raise ValueError("The required benchmark needs all 4,000 cleaned orders")
    records = frame.iloc[np.linspace(0, len(frame) - 1, 100, dtype=int)].to_dict(
        "records"
    )
    # Warm both paths and OS input cache explicitly, outside the measured intervals.
    predict_one(records[0])
    with TemporaryDirectory(prefix="care-benchmark-") as directory:
        warm_input = Path(directory) / "warm.csv"
        frame.iloc[:20].to_csv(warm_input, index=False)
        predict_batch(warm_input, Path(directory) / "warm-output.csv")
        start = perf_counter()
        for record in records:
            predict_one(record)
        single_ms = (perf_counter() - start) * 1000
        start = perf_counter()
        batch = predict_batch(source, Path(directory) / "batch-output.csv")
        batch_ms = (perf_counter() - start) * 1000
    if len(batch) != 4000 or batch.order_id.tolist() != frame.order_id.tolist():
        raise ValueError("Full batch did not preserve all 4,000 rows in order")
    table = pd.DataFrame([
        {
            "mode": "predict_one", "orders": 100, "total_ms": single_ms,
            "average_ms_per_order": single_ms / 100, "csv_io_included": False,
        },
        {
            "mode": "predict_batch", "orders": 4000, "total_ms": batch_ms,
            "average_ms_per_order": batch_ms / 4000, "csv_io_included": True,
        },
    ])
    return {
        "table": table,
        "environment": environment(),
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "warmup": (
            "Loaded input; one predict_one and one 20-row predict_batch before "
            "timing. Caches retained; no fitting."
        ),
        "measurement": (
            "perf_counter; 100 fixed spread-out single records, one full batch "
            "with input read and output write/close. No HTTP. One run; OS noise "
            "is not estimated."
        ),
    }


USE_CASES = (
    "Use immediate single-order prediction to support a live care conversation "
    "once actual delivery information is available.\n"
    "Use batch prediction for a nightly proactive review list across completed orders.\n"
    "Both modes flag cases for human review and cannot approve or reject refunds."
)


def batch_report(parity: dict, benchmark: dict) -> str:
    """Render the full F3 results block with unrounded probability strings."""
    details = {key: value for key, value in parity.items() if key != "table"}
    context = {key: value for key, value in benchmark.items() if key != "table"}
    probabilities = parity["table"].assign(**{
        name: parity["table"][name].map(lambda value: f"{value:.17g}")
        for name in ("single_probability", "batch_probability", "csv_probability")
    })
    return "\n\n".join([
        "<!-- BEGIN F3 -->",
        "#### Numerical agreement",
        markdown_table(probabilities),
        "```json\n" + _json(details) + "\n```",
        "#### Warm benchmark",
        markdown_table(benchmark["table"]),
        "```json\n" + _json(context) + "\n```",
        "#### Care use cases",
        USE_CASES,
        "<!-- END F3 -->",
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("health", "requests", "benchmark"))
    parser.add_argument("--mode", choices=("docker", "native"), default="docker")
    parser.add_argument(
        "--startup-command", help="Exact command actually used to start the server"
    )
    args = parser.parse_args()
    if args.task == "benchmark":
        print(batch_report(parity_evidence(), warm_benchmark()))
    else:
        if not args.startup_command:
            parser.error("--startup-command is required for real HTTP evidence")
        collect = health_evidence if args.task == "health" else live_requests
        evidence = collect(args.startup_command, server_environment(args.mode))
        print(http_report(evidence, "F1" if args.task == "health" else "F2"))


if __name__ == "__main__":
    main()
