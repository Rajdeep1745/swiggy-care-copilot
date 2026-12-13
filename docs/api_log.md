# Part F — Local API and batch inference

Exposed saved refund-risk, ticket-routing and care-agent inference through a local FastAPI application. Recorded the live health response and runtime environment. Recorded the first POST request run, including six HTTP 503 failures traced to a missing Docker embedding cache. Restored the existing offline cache; a successful HTTP rerun and Part F batch measurements remain pending.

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

## F2 — Live request and response log

### Method

Prepared `src.api_evaluation.live_requests` to send real loopback HTTP requests with `httpx`, with proxy use and redirects disabled. Record JSON requests/responses, status and `perf_counter` elapsed milliseconds around each client call. Include health verification, two valid and one invalid payload for each POST endpoint, plus malformed and unknown order refusals. Use a fresh session ID for an order query and its compensation follow-up, and separate IDs for the refusal cases.

Record the exact startup command and inspect the running Compose service's environment, or the native interpreter shared with the server. Distinguish first-route calls from later calls; earlier activity can already warm a server. These request timings are not controlled cold-start benchmarks.

Reproduce the real HTTP capture against the running Docker server with:

```powershell
docker compose exec -T care python -c "from src.api_evaluation import environment, live_requests, http_report; print(http_report(live_requests('docker compose up care', environment()), 'F2'))"
```

For native serving, call the same functions using the pinned native interpreter and the actual native startup command; use `environment()` only when capture and server share that environment.

### Results

#### Execution review

Recorded twelve real HTTP calls: one health request and eleven POST requests. Health and both valid risk requests returned HTTP 200. Missing customer ID, blank ticket text and missing session ID each returned HTTP 422. The risk probabilities were 0.2808040380477905 (flagged) and 0.05076872929930687 (not flagged), using threshold 0.2.

Both valid triage calls and four agent calls returned HTTP 503. Consequently, ticket routing, remembered compensation, malformed-ID refusal and unknown-order tool order were not verified by this live run. Reusing the session ID alone does not establish successful memory behaviour. F2 remains incomplete.

Diagnosed the failure with a direct, non-HTTP call to the saved ticket classifier inside the running container. The loader raised `FileNotFoundError` because `/cache/huggingface/hub` did not contain the pinned MiniLM model. The native ignored cache already contained revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Copied fifteen existing cache files into the empty persistent Docker cache, verified their SHA-256 hashes and confirmed offline loading with 384 output dimensions. No download, fitting, model-artifact replacement or new HTTP measurement occurred. A new live F2 run is required after this cache repair; the original failed responses and timings are preserved below.

<!-- BEGIN F2 -->

#### Runtime context

```json
{
  "captured_at_utc": "2026-12-13T15:56:46.018853+00:00",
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

HTTP 200; elapsed 53.618100 ms (perf_counter, client round trip).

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

#### Request 2 — POST /predict-risk

HTTP 200; elapsed 227.343700 ms (perf_counter, client round trip).

First POST to this route in this run; lazy dependencies may be cold. Server may have earlier traffic.

Request JSON:

```json
{
  "order_id": "ORD001627",
  "customer_id": "C0878",
  "order_date": "2026-03-16",
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "order_hour": 22,
  "items_count": 4,
  "order_value_inr": 864,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766,
  "is_high_value_order": true
}
```

Response JSON:

```json
{
  "risk_probability": 0.2808040380477905,
  "threshold": 0.2,
  "flag": true
}
```

#### Request 3 — POST /predict-risk

HTTP 200; elapsed 27.728300 ms (perf_counter, client round trip).

Later call in this run; dependencies used by earlier calls may be warm.

Request JSON:

```json
{
  "order_id": "ORD002958",
  "customer_id": "C0081",
  "order_date": "2026-04-22",
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "North Indian",
  "membership_level": "Silver",
  "payment_mode": "Card",
  "weather": "Clear",
  "order_hour": 20,
  "items_count": 3,
  "order_value_inr": 1258,
  "delivery_distance_km": 0.6,
  "promised_eta_min": 20,
  "actual_delivery_min": 29,
  "restaurant_rating": 4.6,
  "customer_age": 30.0,
  "customer_tenure_days": 496,
  "orders_last_90d": 7,
  "avg_order_value_inr": 892,
  "is_high_value_order": true
}
```

Response JSON:

```json
{
  "risk_probability": 0.05076872929930687,
  "threshold": 0.2,
  "flag": false
}
```

#### Request 4 — POST /predict-risk

HTTP 422; elapsed 6.639400 ms (perf_counter, client round trip).

Later call in this run; dependencies used by earlier calls may be warm.

Request JSON:

```json
{
  "order_id": "ORD001627",
  "order_date": "2026-03-16",
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "order_hour": 22,
  "items_count": 4,
  "order_value_inr": 864,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766,
  "is_high_value_order": true
}
```

Response JSON:

```json
{
  "detail": [
    {
      "loc": [
        "body",
        "customer_id"
      ],
      "msg": "Field required",
      "type": "missing"
    }
  ]
}
```

#### Request 5 — POST /triage

HTTP 503; elapsed 4237.643400 ms (perf_counter, client round trip).

First POST to this route in this run; lazy dependencies may be cold. Server may have earlier traffic.

Request JSON:

```json
{
  "text": "my order has not arrived and it is late"
}
```

Response JSON:

```json
{
  "detail": "Ticket inference artifacts are unavailable or incompatible."
}
```

#### Request 6 — POST /triage

HTTP 503; elapsed 10.664200 ms (perf_counter, client round trip).

Later call in this run; dependencies used by earlier calls may be warm.

Request JSON:

```json
{
  "text": "Payment failed but money was deducted from my account"
}
```

Response JSON:

```json
{
  "detail": "Ticket inference artifacts are unavailable or incompatible."
}
```

#### Request 7 — POST /triage

HTTP 422; elapsed 3.255700 ms (perf_counter, client round trip).

Later call in this run; dependencies used by earlier calls may be warm.

Request JSON:

```json
{
  "text": "   "
}
```

Response JSON:

```json
{
  "detail": [
    {
      "loc": [
        "body",
        "text"
      ],
      "msg": "Value error, Ticket text must contain words after cleaning",
      "type": "value_error"
    }
  ]
}
```

#### Request 8 — POST /ask

HTTP 503; elapsed 11.489200 ms (perf_counter, client round trip).

First POST to this route in this run; lazy dependencies may be cold. Server may have earlier traffic.

Request JSON:

```json
{
  "message": "My order ORD000266 was very late.",
  "session_id": "part-f-ab4cbf06d484493b93c919666a97bb41"
}
```

Response JSON:

```json
{
  "detail": "Care inference artifacts are unavailable or incompatible."
}
```

#### Request 9 — POST /ask

HTTP 503; elapsed 9.520100 ms (perf_counter, client round trip).

Later call in this run; dependencies used by earlier calls may be warm.

Request JSON:

```json
{
  "message": "Will I get any compensation for it?",
  "session_id": "part-f-ab4cbf06d484493b93c919666a97bb41"
}
```

Response JSON:

```json
{
  "detail": "Care inference artifacts are unavailable or incompatible."
}
```

#### Request 10 — POST /ask

HTTP 422; elapsed 2.612100 ms (perf_counter, client round trip).

Later call in this run; dependencies used by earlier calls may be warm.

Request JSON:

```json
{
  "message": "How long does a card refund take?"
}
```

Response JSON:

```json
{
  "detail": [
    {
      "loc": [
        "body",
        "session_id"
      ],
      "msg": "Field required",
      "type": "missing"
    }
  ]
}
```

#### Request 11 — POST /ask

HTTP 503; elapsed 10.967100 ms (perf_counter, client round trip).

Later call in this run; dependencies used by earlier calls may be warm.

Request JSON:

```json
{
  "message": "Where is ORD00026?",
  "session_id": "part-f-ab4cbf06d484493b93c919666a97bb41-malformed"
}
```

Response JSON:

```json
{
  "detail": "Care inference artifacts are unavailable or incompatible."
}
```

#### Request 12 — POST /ask

HTTP 503; elapsed 9.221100 ms (perf_counter, client round trip).

Later call in this run; dependencies used by earlier calls may be warm.

Request JSON:

```json
{
  "message": "ORD999999 never reached me",
  "session_id": "part-f-ab4cbf06d484493b93c919666a97bb41-unknown"
}
```

Response JSON:

```json
{
  "detail": "Care inference artifacts are unavailable or incompatible."
}
```

#### Checks

```json
{
  "health_ok_v2": true,
  "call_2_status": true,
  "call_3_status": true,
  "call_4_status": true,
  "call_5_status": false,
  "call_6_status": false,
  "call_7_status": true,
  "call_8_status": false,
  "call_9_status": false,
  "call_10_status": true,
  "call_11_status": false,
  "call_12_status": false,
  "same_session_order_followup": true,
  "followup_remembers_order": false,
  "malformed_no_tools": false,
  "unknown_only_lookup": false,
  "call_2_risk_contract": true,
  "call_3_risk_contract": true
}
```

These are local synthetic requests. HTTP timings include serialization, transport and inference; they are not controlled cold-start or production latency estimates.

<!-- END F2 -->
