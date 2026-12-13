# Part F — Local API and batch inference

Recorded local API contracts, HTTP request evidence and the batch inference method.

## F1 — FastAPI serving

### Method

Implemented `app.py` with four mandatory routes and Pydantic request validation. Reused `predict_one`, `classify_ticket` and `run_agent`; imports and requests do not fit models. Risk inference uses the cached v2 pipeline, saved 36-feature schema, customer-segment lookup and threshold 0.2.

| Method | Path            | Request                                                                                     | Response                                                         |
| ------ | --------------- | ------------------------------------------------------------------------------------------- | ---------------------------------------------------------------- |
| GET    | `/health`       | None                                                                                        | Risk model availability, status and active version               |
| POST   | `/predict-risk` | Complete cleaned-order fields, including `customer_id` and `is_high_value_order`; no target | `risk_probability`, `threshold`, `flag`                          |
| POST   | `/triage`       | `text`                                                                                      | `category`, `confidence`                                         |
| POST   | `/ask`          | `message`, `session_id`                                                                     | Existing agent `answer`, full `trace`, `memory` and `perception` |

Reject missing fields, invalid types, nonfinite or out-of-range numbers, zero denominators, invalid dates and unsupported model categories with HTTP 422. Unknown customers cannot be scored; extra fields, including the target, are rejected. Artifact failures produce sanitized errors; internal stack traces are not returned. Health verifies the active risk artifact, not the readiness of every text/retrieval dependency.

Preserved Part E's semantic handling: malformed order IDs yield an agent refusal without tools; well-formed unknown IDs call only `get_order_details` before refusal. Blank API messages are rejected before an agent turn. Each session ID selects one process-local `Memory`. A lock serializes agent turns. Sessions reset on restart and do not support continuity across workers; run one worker. No authentication or persistent storage is implemented. Use synthetic inputs only.

Docker serving uses Uvicorn on `0.0.0.0:8000` inside the container with one worker; Compose publishes only `127.0.0.1:8000:8000` on the host. The native equivalent is `python -m uvicorn app:app --host 127.0.0.1 --port 8000 --workers 1` in the pinned environment. Stop the foreground server with Ctrl+C. Local Swagger schema and examples are available at `http://127.0.0.1:8000/docs`.

### Results

Verified the non-training Docker suite with `docker compose run --rm --no-deps care python -m pytest -q`: **482 passed in 18.43 s**, including 31 Part F tests. API tests used an in-process client; evaluation-helper tests used transport/scoring stand-ins. These checks do not constitute live HTTP or benchmark evidence. One upstream test-client deprecation warning was emitted; dependencies were preserved.

<!-- BEGIN F1 -->

#### Runtime environment

Started the server with `docker compose up care` and accessed `http://127.0.0.1:8000`. The recorded HTTP runs used the same environment.

| Component    | Docker server                                                 | Native client                                                                           |
| ------------ | ------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| Python       | 3.11.18                                                       | 3.11.9                                                                                  |
| Platform     | Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.36 | Windows-10-10.0.26300-SP0                                                               |
| Interpreter  | `/usr/local/bin/python`                                       | `c:\Users\Dell\Desktop\Projects\CareRelay\swiggy-care-copilot\.venv\Scripts\python.exe` |
| Architecture | x86_64                                                        | AMD64                                                                                   |
| Logical CPUs | 12                                                            | 12                                                                                      |

The following package versions were identical in both processes:

| Package               | Version   |
| --------------------- | --------- |
| numpy                 | 2.4.6     |
| pandas                | 3.1.1     |
| scikit-learn          | 1.9.1     |
| fastapi               | 0.165.2   |
| pydantic              | 2.14.4    |
| uvicorn               | 0.56.0    |
| httpx                 | 0.29.0    |
| joblib                | 1.6.0     |
| torch                 | 2.9.1+cpu |
| sentence-transformers | 3.4.1     |
| transformers          | 4.48.3    |
| xgboost               | 3.2.0     |

Captured F1 at `2026-12-13T15:51:01.039747+00:00`.

#### Request 1 — GET /health

HTTP 200; elapsed 95.955300 ms (perf_counter, client round trip).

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

<!-- END F1 -->

## F2 — Live request and response log

### Method

Sent loopback requests with `src.api_evaluation.live_requests` and `httpx`, with proxies and redirects disabled. Covered health, two valid and one invalid payload per POST route, and malformed/unknown order cases. The order query and compensation follow-up shared a fresh session ID; refusal cases used separate IDs.

Measured client round-trip milliseconds with `perf_counter`, including serialization, transport and inference. First-route calls may include lazy loading; prior server activity can already warm dependencies. These runs were not controlled cold-start or production latency benchmarks.

Reproduce the capture against the running Docker server with:

```powershell
docker compose exec -T care python -c "from src.api_evaluation import environment, live_requests, http_report; print(http_report(live_requests('docker compose up care', environment()), 'F2'))"
```

For native serving, use the pinned interpreter and actual native startup command. Use `environment()` when capture and server share that environment.

### Results

#### Execution review

Recorded nine HTTP 200 responses and three expected HTTP 422 rejections across twelve calls. Both risk predictions used threshold 0.2; triage returned `late_delivery` and `payment_failure`. Their class probabilities are model outputs, not calibrated certainty.

The same-session follow-up recovered `ORD000266` and called order lookup, compensation and risk prediction in that order. Both answers cited P01 and reported a 104-minute delay with INR 100 synthetic credit eligibility. The malformed ID invoked no tools; the unknown ID invoked only `get_order_details`. All 24 recorded checks passed.

#### Earlier cache failure

The first run at `2026-12-13T15:56:46.018853+00:00` returned six HTTP 503 errors because Docker lacked MiniLM revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Copied fifteen existing native-cache files, verified their SHA-256 hashes and confirmed offline loading with 384 dimensions. The successful rerun verified recovery without downloading or fitting models. Retained the first run's statuses and measured timings below; its complete original request/response bodies remain in commit `b2c6969`.

| Request | Endpoint             | HTTP status | Elapsed ms  |
| ------- | -------------------- | ----------- | ----------- |
| 1       | GET `/health`        | 200         | 53.618100   |
| 2       | POST `/predict-risk` | 200         | 227.343700  |
| 3       | POST `/predict-risk` | 200         | 27.728300   |
| 4       | POST `/predict-risk` | 422         | 6.639400    |
| 5       | POST `/triage`       | 503         | 4237.643400 |
| 6       | POST `/triage`       | 503         | 10.664200   |
| 7       | POST `/triage`       | 422         | 3.255700    |
| 8       | POST `/ask`          | 503         | 11.489200   |
| 9       | POST `/ask`          | 503         | 9.520100    |
| 10      | POST `/ask`          | 422         | 2.612100    |
| 11      | POST `/ask`          | 503         | 10.967100   |
| 12      | POST `/ask`          | 503         | 9.221100    |

<!-- BEGIN F2 -->

#### Capture context

Captured the successful F2 rerun at `2026-12-13T16:21:49.024895+00:00` using the F1 runtime environment. The first POST calls to each route were requests 2, 5 and 8; the other POST calls followed earlier requests to their route.

#### Request 1 — GET /health

HTTP 200; elapsed 64.980900 ms (perf_counter, client round trip).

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

HTTP 200; elapsed 207.590800 ms (perf_counter, client round trip).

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

HTTP 200; elapsed 27.619500 ms (perf_counter, client round trip).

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

HTTP 422; elapsed 5.113900 ms (perf_counter, client round trip).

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

HTTP 200; elapsed 871.438100 ms (perf_counter, client round trip).

Request JSON:

```json
{
  "text": "my order has not arrived and it is late"
}
```

Response JSON:

```json
{
  "category": "late_delivery",
  "confidence": 0.9999876022338867
}
```

#### Request 6 — POST /triage

HTTP 200; elapsed 30.050100 ms (perf_counter, client round trip).

Request JSON:

```json
{
  "text": "Payment failed but money was deducted from my account"
}
```

Response JSON:

```json
{
  "category": "payment_failure",
  "confidence": 0.9998705387115479
}
```

#### Request 7 — POST /triage

HTTP 422; elapsed 4.345600 ms (perf_counter, client round trip).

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

HTTP 200; elapsed 123.103400 ms (perf_counter, client round trip).

Request JSON:

```json
{
  "message": "My order ORD000266 was very late.",
  "session_id": "part-f-7101ff92a05c40098b5dfdeeab384919"
}
```

Response JSON:

```json
{
  "answer": "Order ORD000266 had a delay of 104 minutes. Calculated synthetic wallet credit eligibility: INR 100. This calculation does not issue a payment. When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request. [P01]",
  "trace": [
    {
      "thought": "Validate order existence before other actions.",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "order_value_inr": 406,
        "membership_level": "Gold",
        "delay_min": 104
      }
    },
    {
      "thought": "Apply P01 regardless of ticket category.",
      "action": "check_delay_compensation",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "Provide proactive risk review separately from compensation.",
      "action": "predict_refund_risk",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "risk_probability": 0.6597716212272644,
        "threshold": 0.2,
        "flag": true
      }
    }
  ],
  "memory": {
    "history": [],
    "history_words": 0,
    "older_messages_omitted": false,
    "history_measurement": "prior-turn view passed to prompt",
    "recalled": [],
    "prompt_used": true
  },
  "perception": {
    "raw_text": "My order ORD000266 was very late.",
    "order_candidates": [
      "ORD000266"
    ],
    "category": "late_delivery",
    "confidence": 0.9988226294517517
  }
}
```

#### Request 9 — POST /ask

HTTP 200; elapsed 85.664800 ms (perf_counter, client round trip).

Request JSON:

```json
{
  "message": "Will I get any compensation for it?",
  "session_id": "part-f-7101ff92a05c40098b5dfdeeab384919"
}
```

Response JSON:

```json
{
  "answer": "Order ORD000266 had a delay of 104 minutes. Calculated synthetic wallet credit eligibility: INR 100. This calculation does not issue a payment. When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request. [P01]",
  "trace": [
    {
      "thought": "Validate order existence before other actions.",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "order_value_inr": 406,
        "membership_level": "Gold",
        "delay_min": 104
      }
    },
    {
      "thought": "Apply P01 regardless of ticket category.",
      "action": "check_delay_compensation",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "Provide proactive risk review separately from compensation.",
      "action": "predict_refund_risk",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "risk_probability": 0.6597716212272644,
        "threshold": 0.2,
        "flag": true
      }
    }
  ],
  "memory": {
    "history": [
      {
        "role": "user",
        "text": "My order ORD000266 was very late."
      },
      {
        "role": "AI",
        "text": "Order ORD000266 had a delay of 104 minutes. Calculated synthetic wallet credit eligibility: INR 100. This calculation does not issue a payment. When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request. [P01]"
      }
    ],
    "history_words": 78,
    "older_messages_omitted": false,
    "history_measurement": "prior-turn view passed to prompt",
    "recalled": [
      {
        "turn": 1,
        "text": "My order ORD000266 was very late.",
        "score": 0.11316131744326022
      }
    ],
    "prompt_used": true
  },
  "perception": {
    "raw_text": "Will I get any compensation for it?",
    "order_candidates": [],
    "category": "refund_status",
    "confidence": 0.9064350128173828
  }
}
```

#### Request 10 — POST /ask

HTTP 422; elapsed 3.199400 ms (perf_counter, client round trip).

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

HTTP 200; elapsed 16.027100 ms (perf_counter, client round trip).

Request JSON:

```json
{
  "message": "Where is ORD00026?",
  "session_id": "part-f-7101ff92a05c40098b5dfdeeab384919-malformed"
}
```

Response JSON:

```json
{
  "answer": "Please provide a nonempty message and an order ID in the format ORD followed by six digits.",
  "trace": [],
  "memory": {
    "history": [],
    "history_words": 0,
    "older_messages_omitted": false,
    "history_measurement": "available view; no prompt used",
    "recalled": [],
    "prompt_used": false
  },
  "perception": {
    "raw_text": "Where is ORD00026?",
    "order_candidates": [
      "ORD00026"
    ],
    "category": null,
    "confidence": null
  }
}
```

#### Request 12 — POST /ask

HTTP 200; elapsed 29.742700 ms (perf_counter, client round trip).

Request JSON:

```json
{
  "message": "ORD999999 never reached me",
  "session_id": "part-f-7101ff92a05c40098b5dfdeeab384919-unknown"
}
```

Response JSON:

```json
{
  "answer": "Sorry, Order ORD999999 was not found. Please check the order ID.",
  "trace": [
    {
      "thought": "Validate order existence before other actions.",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD999999"
      },
      "observation": {
        "error": "Order ORD999999 was not found."
      }
    }
  ],
  "memory": {
    "history": [],
    "history_words": 0,
    "older_messages_omitted": false,
    "history_measurement": "available view; no prompt used",
    "recalled": [],
    "prompt_used": false
  },
  "perception": {
    "raw_text": "ORD999999 never reached me",
    "order_candidates": [
      "ORD999999"
    ],
    "category": "late_delivery",
    "confidence": 0.9998095631599426
  }
}
```

#### Checks

```json
{
  "health_ok_v2": true,
  "call_2_status": true,
  "call_3_status": true,
  "call_4_status": true,
  "call_5_status": true,
  "call_6_status": true,
  "call_7_status": true,
  "call_8_status": true,
  "call_9_status": true,
  "call_10_status": true,
  "call_11_status": true,
  "call_12_status": true,
  "same_session_order_followup": true,
  "followup_remembers_order": true,
  "malformed_no_tools": true,
  "unknown_only_lookup": true,
  "call_2_risk_contract": true,
  "call_3_risk_contract": true,
  "call_5_triage_contract": true,
  "call_6_triage_contract": true,
  "call_8_agent_contract": true,
  "call_9_agent_contract": true,
  "call_11_agent_contract": true,
  "call_12_agent_contract": true
}
```

<!-- END F2 -->

## F3 — Batch versus real-time prediction

### Method

Reused B9's unchanged `predict_one` and `predict_batch`, with the saved v2 model and threshold 0.2. Selected twenty fixed rows at evenly spaced integer positions from 0 through 3,999, covering both city tiers and three payment modes. Compared returned in-memory batch probabilities with single predictions at `atol=1e-9, rtol=0`, then checked CSV re-reading at `atol=1e-6, rtol=0`. Checked identical flags and original row order.

Loaded the input and warmed one single prediction and a twenty-row batch before timing. Retained caches, then measured 100 spread-out single calls and one batch over all 4,000 cleaned orders with `perf_counter`. The batch interval included input CSV reading and output writing/closing; single-call input preparation occurred outside its interval. Temporary files protected canonical data and fitted artifacts. No fitting occurred, and the benchmark used no HTTP calls.

### Results

<!-- BEGIN F3 -->

#### Numerical agreement

| order_id  | city_tier | payment_mode     | single_probability   | batch_probability    | csv_probability      | flag  |
| --------- | --------- | ---------------- | -------------------- | -------------------- | -------------------- | ----- |
| ORD001627 | Metro     | UPI              | 0.28080403804779053  | 0.28080403804779053  | 0.28080403804779053  | True  |
| ORD001835 | Metro     | UPI              | 0.05802193284034729  | 0.05802193284034729  | 0.05802193284034729  | False |
| ORD001792 | Tier-2    | UPI              | 0.26086205244064331  | 0.26086205244064331  | 0.26086205244064331  | True  |
| ORD003907 | Metro     | UPI              | 0.094236761331558228 | 0.094236761331558228 | 0.094236761331558228 | False |
| ORD002334 | Tier-2    | Cash on Delivery | 0.53580963611602783  | 0.53580963611602783  | 0.53580963611602783  | True  |
| ORD003816 | Metro     | UPI              | 0.10461572557687759  | 0.10461572557687759  | 0.10461572557687759  | False |
| ORD003533 | Tier-2    | UPI              | 0.095829695463180542 | 0.095829695463180542 | 0.095829695463180542 | False |
| ORD003261 | Metro     | UPI              | 0.087128810584545135 | 0.087128810584545135 | 0.087128810584545135 | False |
| ORD000944 | Tier-2    | UPI              | 0.083285018801689148 | 0.083285018801689148 | 0.083285018801689148 | False |
| ORD002081 | Metro     | Wallet           | 0.036291193217039108 | 0.036291193217039108 | 0.036291193217039108 | False |
| ORD002001 | Metro     | UPI              | 0.048280861228704453 | 0.048280861228704453 | 0.048280861228704453 | False |
| ORD000797 | Metro     | UPI              | 0.17935232818126678  | 0.17935232818126678  | 0.17935232818126678  | False |
| ORD000183 | Metro     | UPI              | 0.10553864389657974  | 0.10553864389657974  | 0.10553864389657974  | False |
| ORD001626 | Tier-2    | Cash on Delivery | 0.60389924049377441  | 0.60389924049377441  | 0.60389924049377441  | True  |
| ORD001628 | Metro     | Cash on Delivery | 0.084584943950176239 | 0.084584943950176239 | 0.084584943950176239 | False |
| ORD001949 | Metro     | UPI              | 0.033591076731681824 | 0.033591076731681824 | 0.033591076731681824 | False |
| ORD001944 | Metro     | Cash on Delivery | 0.059519786387681961 | 0.059519786387681961 | 0.059519786387681961 | False |
| ORD001056 | Metro     | UPI              | 0.040062099695205688 | 0.040062099695205688 | 0.040062099695205688 | False |
| ORD001611 | Metro     | UPI              | 0.054282352328300476 | 0.054282352328300476 | 0.054282352328300476 | False |
| ORD003646 | Metro     | UPI              | 0.051092665642499924 | 0.051092665642499924 | 0.051092665642499924 | False |

```json
{
  "checks": {
    "twenty_rows": true,
    "both_city_tiers": true,
    "in_memory_atol_1e_9_rtol_0": true,
    "csv_atol_1e_6_rtol_0": true,
    "identical_flags": true,
    "stable_order": true
  },
  "max_in_memory_difference": 0.0,
  "max_csv_difference": 0.0
}
```

#### Warm benchmark

| mode          | orders | total_ms    | average_ms_per_order | csv_io_included |
| ------------- | ------ | ----------- | -------------------- | --------------- |
| predict_one   | 100    | 2150.282800 | 21.502828            | False           |
| predict_batch | 4000   | 100.479300  | 0.025120             | True            |

Captured the benchmark at `2026-12-13T16:09:20.681074+00:00` in the native client environment listed under F1. Both inference modes ran in that same native process, independently of HTTP and Docker serving.

#### Interpretation and care use cases

Matched all six parity checks. Both maximum probability differences were zero; four of the twenty orders were flagged at threshold 0.2. The batch averaged approximately 0.025120 ms per order, about 856 times lower than the single-call average in this run. Batch amortized feature construction and model-call overhead across rows. One warm run does not estimate timing variability or production performance.

Use immediate single-order prediction to support a live care conversation once actual delivery information is available.
Use batch prediction for a nightly proactive review list across completed orders.
Both modes flag cases for human review and cannot approve or reject refunds.

<!-- END F3 -->
