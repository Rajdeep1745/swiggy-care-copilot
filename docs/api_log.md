# Part F — Local API and batch inference

Exposed saved refund-risk, ticket-routing and care-agent inference through a local FastAPI application. Recorded the live health response and runtime environment. POST request evidence and the Part F batch timing measurements remain pending execution.

## F1 — FastAPI serving

### Method

Implemented `app.py` with four mandatory routes and Pydantic request validation. Reused `predict_one`, `classify_ticket` and `run_agent`; imports and requests do not fit models. Risk inference uses the cached v2 pipeline, saved 36-feature schema, customer-segment lookup and threshold 0.2.

| Method | Path            | Request                                                                                     | Response                                                         |
| ------ | --------------- | ------------------------------------------------------------------------------------------- | ---------------------------------------------------------------- |
| GET    | `/health`       | None                                                                                        | Risk model availability, status and active version               |
| POST   | `/predict-risk` | Complete cleaned-order fields, including `customer_id` and `is_high_value_order`; no target | `risk_probability`, `threshold`, `flag`                          |
| POST   | `/triage`       | `text`                                                                                      | `category`, `confidence`                                         |
| POST   | `/ask`          | `message`, `session_id`                                                                     | Existing agent `answer`, full `trace`, `memory` and `perception` |

Reject missing fields, invalid types, nonfinite or out-of-range numbers, zero denominators, invalid dates and unsupported model categories with HTTP 422. Unknown customers cannot be scored. Extra request fields are rejected. The target is excluded from the API schema. Artifact failures produce sanitized errors; internal stack traces are not returned. Health verifies the active risk artifact, not the readiness of every text/retrieval dependency.

Preserved Part E's semantic handling: malformed order IDs yield an agent refusal without tools; well-formed unknown IDs call only `get_order_details` before refusal. Blank API messages are rejected before an agent turn. Each session ID selects one process-local `Memory`. A lock serializes agent turns. Sessions reset on restart and do not support continuity across workers; run one worker. No authentication or persistent storage is implemented. Use synthetic inputs only.

Start Docker serving from the repository root with `docker compose up care`. Uvicorn listens on `0.0.0.0:8000` inside the container with one worker; Compose publishes only `127.0.0.1:8000:8000` on the host. The native equivalent is `python -m uvicorn app:app --host 127.0.0.1 --port 8000 --workers 1` in the pinned environment. Stop the foreground server with Ctrl+C. Local Swagger schema and examples are available at `http://127.0.0.1:8000/docs`.

### Results

Verified F1 contracts with `docker compose run --rm --no-deps care python -m pytest -q tests/test_api.py`: **22 passed in 3.87 s**. Tests used an in-process client and inference/embedding stand-ins where needed; they did not start a server or fit models. One upstream test-client deprecation warning was emitted; dependencies were preserved. The live health evidence below was recorded separately.

<!-- BEGIN F1 -->

#### Runtime context

```json
{
  "captured_at_utc": "2026-12-13T15:51:01.039747+00:00",
  "startup_command": "docker compose up care",
  "server_environment": {
    "python": "3.11.18",
    "platform": "Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.36",
    "executable": "/usr/local/bin/python",
    "machine": "x86_64",
    "logical_cpu_count": 12,
    "packages": {
      "numpy": "2.4.6",
      "pandas": "3.1.1",
      "scikit-learn": "1.9.1",
      "fastapi": "0.165.2",
      "pydantic": "2.14.4",
      "uvicorn": "0.56.0",
      "httpx": "0.29.0",
      "joblib": "1.6.0",
      "torch": "2.9.1+cpu",
      "sentence-transformers": "3.4.1",
      "transformers": "4.48.3"
    },
    "xgboost_version": "3.2.0"
  },
  "client_environment": {
    "python": "3.11.9",
    "platform": "Windows-10-10.0.26300-SP0",
    "executable": "c:\\Users\\Dell\\Desktop\\Projects\\CareRelay\\swiggy-care-copilot\\.venv\\Scripts\\python.exe",
    "machine": "AMD64",
    "logical_cpu_count": 12,
    "packages": {
      "numpy": "2.4.6",
      "pandas": "3.1.1",
      "scikit-learn": "1.9.1",
      "fastapi": "0.165.2",
      "pydantic": "2.14.4",
      "uvicorn": "0.56.0",
      "httpx": "0.29.0",
      "joblib": "1.6.0",
      "torch": "2.9.1+cpu",
      "sentence-transformers": "3.4.1",
      "transformers": "4.48.3"
    },
    "xgboost_version": "3.2.0"
  },
  "base_url": "http://127.0.0.1:8000"
}
```

#### Request 1 — GET /health

HTTP 200; elapsed 95.955300 ms (perf_counter, client round trip).

First health call in this run; risk artifact may already be cached. Not a controlled cold measurement.

Request JSON:

```json
null
```

Response JSON:

```json
{
  "status": "ok",
  "model_version": "v2"
}
```

#### Checks

```json
{
  "health_ok_v2": true
}
```

These are local synthetic requests. HTTP timings include serialization, transport and inference; they are not controlled cold-start or production latency estimates.

<!-- END F1 -->
