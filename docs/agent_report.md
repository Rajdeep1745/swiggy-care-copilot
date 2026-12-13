# Part E — Care agent with tools and memory

## Status

**E1: PASS.** Reviewed the four local tools and actual manual notebook outputs.
E2–E7 remain pending execution and review. The Part E gate is pending.

## E1 — Tool dictionaries

Reused the cleaned order CSV, Part A/B shared inference and Part D retrieval.
All tools are read-only. Order tools share an exact, case-sensitive
`ORD[0-9]{6}` full-match check and return an `error` dictionary for malformed or
missing IDs. Internal lookup calls are helpers, not separately traced tools.

| Tool                                 | Successful return keys                                                                                                            | Behaviour                                                                        |
| ------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- |
| `get_order_details(order_id)`        | `order_id`, `city`, `payment_mode`, `promised_eta_min`, `actual_delivery_min`, `delay_min`, `order_value_inr`, `membership_level` | Signed actual minus promised delay; no clipping                                  |
| `check_delay_compensation(order_id)` | `order_id`, `delay_min`, `compensation_inr`, `policy_id`                                                                          | P01: delay ≥60 gives INR 100; otherwise ≥30 gives INR 50; otherwise INR 0        |
| `predict_refund_risk(order_id)`      | `order_id`, `risk_probability`, `threshold`, `flag`                                                                               | Cached v2 inference; flag means probability ≥0.2                                 |
| `search_policy(query)`               | `results`, `min_score`, `sufficient`                                                                                              | Top three descending Part D entries, preserving IDs/text/scores; saved D6 cutoff |

Cached the cleaned order mapping and reused Part B's cached model/segment map.
Use `clear_tool_cache()` after intentionally replacing cleaned orders and
`clear_prediction_cache()` after intentionally replacing risk artifacts.
Policy retrieval validates its source store and saved calibration. Missing or
corrupt artifacts raise explicit configuration errors rather than fabricating
an ID error or successful result. Empty policy queries return an error dictionary.
No tool trains a model, issues a payment or approves/rejects a refund.

## Notebook results

<!-- E1_RESULTS_START -->

### E1 — Manual notebook results

Executed inference-only notebook actions. No training, raw-data regeneration or payment action occurred.

| delay_min | compensation_inr |
| --------- | ---------------- |
| -5        | 0                |
| 29        | 0                |
| 30        | 50               |
| 59        | 50               |
| 60        | 100              |

P01 boundary amounts describe synthetic eligibility, independently of model risk.

```json
{
  "normal": {
    "get_order_details": {
      "order_id": "ORD000266",
      "city": "Bengaluru",
      "payment_mode": "UPI",
      "promised_eta_min": 30,
      "actual_delivery_min": 134,
      "order_value_inr": 406,
      "membership_level": "Gold",
      "delay_min": 104
    },
    "check_delay_compensation": {
      "order_id": "ORD000266",
      "delay_min": 104,
      "compensation_inr": 100,
      "policy_id": "P01"
    },
    "predict_refund_risk": {
      "order_id": "ORD000266",
      "risk_probability": 0.6597716212272644,
      "threshold": 0.2,
      "flag": true
    }
  },
  "invalid": {
    "ORD00026": {
      "get_order_details": {
        "error": "Order ID must match ORD followed by exactly six digits."
      },
      "check_delay_compensation": {
        "error": "Order ID must match ORD followed by exactly six digits."
      },
      "predict_refund_risk": {
        "error": "Order ID must match ORD followed by exactly six digits."
      }
    },
    "ORD999999": {
      "get_order_details": {
        "error": "Order ORD999999 was not found."
      },
      "check_delay_compensation": {
        "error": "Order ORD999999 was not found."
      },
      "predict_refund_risk": {
        "error": "Order ORD999999 was not found."
      }
    },
    "None": {
      "get_order_details": {
        "error": "Order ID must match ORD followed by exactly six digits."
      },
      "check_delay_compensation": {
        "error": "Order ID must match ORD followed by exactly six digits."
      },
      "predict_refund_risk": {
        "error": "Order ID must match ORD followed by exactly six digits."
      }
    }
  },
  "search": {
    "results": [
      {
        "id": "P02",
        "text": "## P02 - Refund Timelines\nApproved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed.\n\n",
        "start": 329,
        "end": 607,
        "score": 0.7221833825128503
      },
      {
        "id": "P01",
        "text": "## P01 - Late Delivery Compensation\nWhen an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.\n\n",
        "start": 24,
        "end": 329,
        "score": 0.3789564937158865
      },
      {
        "id": "P05",
        "text": "## P05 - Failed Payments with Amount Deducted\nIf money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.\n\n",
        "start": 1095,
        "end": 1363,
        "score": 0.3723877040517075
      }
    ],
    "min_score": 0.13807457257385106,
    "sufficient": true
  },
  "boundaries": [
    {
      "delay_min": -5,
      "compensation_inr": 0
    },
    {
      "delay_min": 29,
      "compensation_inr": 0
    },
    {
      "delay_min": 30,
      "compensation_inr": 50
    },
    {
      "delay_min": 59,
      "compensation_inr": 50
    },
    {
      "delay_min": 60,
      "compensation_inr": 100
    }
  ],
  "limitations": "Synthetic eligibility only; risk flags require human review. No fitting or payments."
}
```

Confirmed `ORD000266`: promised 30 minutes, actual 134 minutes and signed delay
104 minutes; P01 produced INR 100 synthetic credit eligibility. The independent
risk score was `0.6597716212272644`; the `0.2` threshold set `flag=true`, requiring
human review rather than approving or rejecting a refund.

Confirmed negative delay and 29 minutes produced INR 0, 30 and 59 minutes produced
INR 50, and 60 minutes produced INR 100. All three order tools returned controlled
error dictionaries for malformed, absent and unknown IDs. The card-refund query
ranked P02 first (`0.7221833825128503`), followed by P01 and P05; its score exceeded
D6's saved cutoff `0.13807457257385106`. P02 states 5–7 business days after approval.
This checks retrieval and sufficiency, not the later agent's citation or refusal
behaviour. Preserved the full measured JSON, table and saved notebook graph.
<!-- E1_RESULTS_END -->

## Verification and limitations

### E1 review — 13 December 2026

**E1: PASS.** Verified all four dictionaries, real order details, exact P01
boundaries, malformed/missing-ID error contracts, saved v2 prediction parity and
sorted top-three policy results. Ran:

```powershell
docker compose run --rm care python -m pytest -q tests/test_care_tools.py
```

**33 passed in 2.43 s.** Independently reproduced the four tool outputs with cached
CPU inference and no downloads. Matched the pasted report JSON exactly to saved
notebook evidence; matched the unchanged final report-printer output to the new
independent E1 helper. Maximum numeric difference between native saved evidence
and Docker reproduction was `3.447626961694539e-08` (absolute tolerance `1e-6`);
kept the original recorded values. Risk probability agreed exactly with
`predict_one` on the same cleaned row. Protected data/model/generator hashes were
unchanged. No fitting or training occurred.

Verified an isolated export of exactly the staged E1 commit, excluding all later
untracked agent/memory code: **33 passed in 2.62 s**. The same offline evidence
audit passed against that export, including unchanged protected hashes and no
later-subpart imports. Local `.cache` audit/export files are excluded from Git;
the committed helper, tests and notebook provide the reusable E1 workflow.

Reviewed four executed action cells without saved errors and the boundary graph.
Preserved one extra empty notebook cell, all measured outputs and execution counts.
The saved `IProgress not found` warning did not interrupt execution; no extra
notebook dependency was installed. Separated E1's evidence helper from later
agent/memory imports, changing only that notebook import and adding a provenance
note. Reproduced the equivalent inference/report functions independently; did not
rerun or invent notebook execution. E2–E7 remain prepared and pending manual review.

Synthetic data and post-delivery risk features limit generalization. A risk
flag requires human review. Synthetic credit eligibility never issues payment.
Policy retrieval retains Part D's measured limitations; top-ranked source text
and sufficiency do not establish agent-level correctness on unseen queries.

## Next step and phase gate

Run `notebooks/25_e2_agent_routing.ipynb` after its separate preparation. Inspect
actual answers and ordered traces against the E2 rule table. Later agent, memory,
validation, transcript, scenario and rationale work is excluded from this E1-only
commit. Complete E2–E7 before assessing the Part E gate or beginning Part F.
