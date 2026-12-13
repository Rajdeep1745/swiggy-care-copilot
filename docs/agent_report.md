# Part E — Care agent with tools and memory

## Status

**E1–E3: PASS.** Reviewed the local tools, routing, validation and actual manual
notebook outputs. E4–E7 and the Part E gate remain pending execution and review.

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

### E2 — Routing and trace rule table

Applied these rules in precedence order. Extracted candidates from raw text
before cleaning, including malformed lengths, alphanumeric suffixes and lowercase
ID-like tokens. Kept ordinary words such as `order` distinct from ID candidates.
Validated every explicit candidate before any action tool. Ticket classification
provides category/confidence for text containing cleaned words; it cannot override
the explicit-ID rule. Empty or malformed messages bypass classification.

| Priority / condition                                    | Actual action order and response grounding                                                                                                                                      |
| ------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Empty/whitespace or any malformed explicit candidate    | Polite controlled refusal; zero action tools; preserved prior key facts                                                                                                         |
| Explicit well-formed order ID                           | `get_order_details` first; stopped immediately on not found; otherwise `check_delay_compensation`, `predict_refund_risk`; searched policy when policy-intent rules also matched |
| Several explicit well-formed IDs                        | Processed distinct IDs in appearance order with the same three-tool sequence; stopped at the first unknown ID; validated all candidates before starting                         |
| Lateness/compensation follow-up without explicit ID     | Used remembered `order_id` only for relevant follow-ups; applied the same lookup/compensation/risk sequence                                                                     |
| Asked remembered identity or order, without explicit ID | Read key facts with `.get()`; first chunk `[MEMORY]`; no action tools                                                                                                           |
| Asked about earlier discussion, without explicit ID     | Consumed session recall records; first chunk `[MEMORY]` included the returned turn number; real semantic indexing remains E4 work                                               |
| Policy topic without relevant order ID                  | `search_policy`; used D6 sufficiency and ranked first source; exact `No policy found for this question.` when insufficient                                                      |
| Introduction/greeting                                   | Grounded acknowledgement of supplied name/city in `[MEMORY]`                                                                                                                    |
| No supported intent or evidence                         | Passed insufficient/empty evidence to the deterministic mock for refusal                                                                                                        |

Detected policy topics through explicit topic patterns combined with a question
marker/question wording or a saved six-class ticket category. Declarative app and
account complaints therefore use policy retrieval. Fact/earlier-discussion rules
take precedence over generic policy topics when no explicit ID is present.
An unrelated remembered order does not force an ordinary policy question through
order tools. Proactively scored risk on every found order, independently of P01.

Each trace entry has exactly `thought`, `action`, `action_input`, `observation`.
The short `thought` states the deterministic routing rule. Logged each actual
external tool invocation once, with dictionary inputs and actual returned data.
`run_agent` returns `answer` and `trace`, plus JSON-serializable `perception` and
`memory` evidence for notebook review. Spies in focused tests verify actual calls.

Used `build_prompt` and `mock_llm` for every successful response and unsupported
policy refusal. Included exact tool observations in supporting Context and facts,
recent history and recall in prompt history. The first order chunk contains the
calculated order ID, signed delay, INR eligibility and P01 source text. The mock
copies only the first chunk and limits responses to fewer than 80 words; supporting
risk observations and additional retrieved policies remain inspectable in trace
and context. For mixed intents or multiple IDs, this first-source constraint can
leave secondary answers out of the text; it does not remove required tool calls.
Direct controlled refusals handle invalid text and unknown orders.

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

<!-- E2_RESULTS_START -->

### E2 — Manual notebook results

Executed inference-only notebook actions. No training, raw-data regeneration or payment action occurred.

| turn | message                                      | tools                                                            | history_words | older_messages_omitted |
| ---- | -------------------------------------------- | ---------------------------------------------------------------- | ------------- | ---------------------- |
| 1    | ORD000002 was fine, just checking the status | get_order_details, check_delay_compensation, predict_refund_risk | 0             | False                  |
| 2    | How long does a card refund take?            | search_policy                                                    | 0             | False                  |
| 3    | What is my name?                             |                                                                  | 0             | False                  |
| 4    | Hello, my name is Mira from Jaipur.          |                                                                  | 0             | False                  |
| 5    | Explain lunar geology.                       |                                                                  | 0             | False                  |

History words measure the prior-turn view; omitted messages remain in full memory. Empty traces mean no action tool ran.

```json
[
  {
    "turn": 1,
    "message": "ORD000002 was fine, just checking the status",
    "tools_called": [
      "get_order_details",
      "check_delay_compensation",
      "predict_refund_risk"
    ],
    "answer": "Order ORD000002 had a delay of 8 minutes. Calculated synthetic wallet credit eligibility: INR 0. This calculation does not issue a payment. When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request. [P01]",
    "trace": [
      {
        "thought": "Validate order existence before other actions.",
        "action": "get_order_details",
        "action_input": {
          "order_id": "ORD000002"
        },
        "observation": {
          "order_id": "ORD000002",
          "city": "Hyderabad",
          "payment_mode": "UPI",
          "promised_eta_min": 29,
          "actual_delivery_min": 37,
          "order_value_inr": 688,
          "membership_level": "Silver",
          "delay_min": 8
        }
      },
      {
        "thought": "Apply P01 regardless of ticket category.",
        "action": "check_delay_compensation",
        "action_input": {
          "order_id": "ORD000002"
        },
        "observation": {
          "order_id": "ORD000002",
          "delay_min": 8,
          "compensation_inr": 0,
          "policy_id": "P01"
        }
      },
      {
        "thought": "Provide proactive risk review separately from compensation.",
        "action": "predict_refund_risk",
        "action_input": {
          "order_id": "ORD000002"
        },
        "observation": {
          "order_id": "ORD000002",
          "risk_probability": 0.08586622029542923,
          "threshold": 0.2,
          "flag": false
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
      "raw_text": "ORD000002 was fine, just checking the status",
      "order_candidates": ["ORD000002"],
      "category": "late_delivery",
      "confidence": 0.9537574648857117
    }
  },
  {
    "turn": 1,
    "message": "How long does a card refund take?",
    "tools_called": ["search_policy"],
    "answer": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]",
    "trace": [
      {
        "thought": "Answer policy questions through D6 retrieval and sufficiency.",
        "action": "search_policy",
        "action_input": {
          "query": "How long does a card refund take?"
        },
        "observation": {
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
            },
            {
              "id": "MEMORY",
              "text": "{\"tool_results\": [{\"thought\": \"Answer policy questions through D6 retrieval and sufficiency.\", \"action\": \"search_policy\", \"action_input\": {\"query\": \"How long does a card refund take?\"}, \"observation\": {\"results\": [{\"id\": \"P02\", \"text\": \"## P02 - Refund Timelines\\nApproved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed.\\n\\n\", \"start\": 329, \"end\": 607, \"score\": 0.7221833825128503}, {\"id\": \"P01\", \"text\": \"## P01 - Late Delivery Compensation\\nWhen an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.\\n\\n\", \"start\": 24, \"end\": 329, \"score\": 0.3789564937158865}, {\"id\": \"P05\", \"text\": \"## P05 - Failed Payments with Amount Deducted\\nIf money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.\\n\\n\", \"start\": 1095, \"end\": 1363, \"score\": 0.3723877040517075}], \"min_score\": 0.13807457257385106, \"sufficient\": true}}]}"
            }
          ],
          "min_score": 0.13807457257385106,
          "sufficient": true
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
      "raw_text": "How long does a card refund take?",
      "order_candidates": [],
      "category": "refund_status",
      "confidence": 0.9906283020973206
    }
  },
  {
    "turn": 1,
    "message": "What is my name?",
    "tools_called": [],
    "answer": "Recorded name: not supplied. Recorded order: not supplied. Recorded city: not supplied. [MEMORY]",
    "trace": [],
    "memory": {
      "history": [],
      "history_words": 0,
      "older_messages_omitted": false,
      "history_measurement": "prior-turn view passed to prompt",
      "recalled": [],
      "prompt_used": true
    },
    "perception": {
      "raw_text": "What is my name?",
      "order_candidates": [],
      "category": "late_delivery",
      "confidence": 0.34954050183296204
    }
  },
  {
    "turn": 1,
    "message": "Hello, my name is Mira from Jaipur.",
    "tools_called": [],
    "answer": "Recorded name: Mira. Recorded order: not supplied. Recorded city: Jaipur. [MEMORY]",
    "trace": [],
    "memory": {
      "history": [],
      "history_words": 0,
      "older_messages_omitted": false,
      "history_measurement": "prior-turn view passed to prompt",
      "recalled": [],
      "prompt_used": true
    },
    "perception": {
      "raw_text": "Hello, my name is Mira from Jaipur.",
      "order_candidates": [],
      "category": "late_delivery",
      "confidence": 0.8483814001083374
    }
  },
  {
    "turn": 1,
    "message": "Explain lunar geology.",
    "tools_called": [],
    "answer": "No policy found for this question.",
    "trace": [],
    "memory": {
      "history": [],
      "history_words": 0,
      "older_messages_omitted": false,
      "history_measurement": "prior-turn view passed to prompt",
      "recalled": [],
      "prompt_used": true
    },
    "perception": {
      "raw_text": "Explain lunar geology.",
      "order_candidates": [],
      "category": "app_or_account",
      "confidence": 0.41274020075798035
    }
  }
]
```

Review failed checks or unexpected answers before declaring this sub-part complete. Policy source citations do not establish policy applicability.
Reviewed five independent examples; the summary table's `turn` column indexes
examples 1–5, while every JSON `turn` is 1 because each session was new. The zero
history graph and `older_messages_omitted=false` values therefore do not test
context-window truncation or multi-turn recall.

The status query for `ORD000002` used lookup → compensation → risk: 29 promised,
37 actual, 8 minutes late and INR 0. Its risk score `0.08586622029542923` was below
`0.2`; the risk flag was false. Ticket classification still labelled the message
`late_delivery` with confidence `0.9537574648857117`. Explicit-ID rules ensured
required order tools ran regardless of that label. The card-refund question used
only `search_policy` and returned P02's 5–7 business-day timeline after approval.
The missing-name query reported absent facts, the introduction recorded Mira and
Jaipur, and the unrelated geology query returned the exact refusal without tools.
These five answers contained 72, 45, 13, 11 and 6 words, respectively.

### Correction during E2 review

Preserved the original pasted JSON and saved notebook output above. Review found
that the policy-only branch reused the tool's result list as prompt Context.
Appending a supporting `[MEMORY]` chunk consequently appended a fourth entry to
that trace observation. Corrected the branch to copy the list before adding
Context. A new regression test reproduced the mutation before the fix and passed
after it. No ticket, policy, model, numerical output or saved execution count was
edited to conceal the issue. Answers, tool order and the three genuine retrieval
results were unchanged; the corrected trace contains exactly three policy results.

A fresh offline inference audit reproduced all five routes, compared actual tool
invocations with the recorded traces, and verified the correction. For comparison
with the preserved original run, removed only the precisely checked extra support
entry from an in-memory copy of its evidence. Retained all original report values.
The largest native/Docker numerical difference was `3.8743019104003906e-07`, in
the unrelated query's classifier confidence (absolute tolerance `1e-6`). Every
answer remained identical and under 80 words. Protected data, model and generator
hashes were unchanged. The fresh corrected policy trace is recorded below.

```json
{
  "turn": 1,
  "message": "How long does a card refund take?",
  "tools_called": ["search_policy"],
  "answer": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]",
  "trace": [
    {
      "thought": "Answer policy questions through D6 retrieval and sufficiency.",
      "action": "search_policy",
      "action_input": {
        "query": "How long does a card refund take?"
      },
      "observation": {
        "results": [
          {
            "id": "P02",
            "text": "## P02 - Refund Timelines\nApproved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed.\n\n",
            "start": 329,
            "end": 607,
            "score": 0.7221834169891199
          },
          {
            "id": "P01",
            "text": "## P01 - Late Delivery Compensation\nWhen an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.\n\n",
            "start": 24,
            "end": 329,
            "score": 0.37895647611635547
          },
          {
            "id": "P05",
            "text": "## P05 - Failed Payments with Amount Deducted\nIf money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.\n\n",
            "start": 1095,
            "end": 1363,
            "score": 0.3723877199490565
          }
        ],
        "min_score": 0.13807457257385106,
        "sufficient": true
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
    "raw_text": "How long does a card refund take?",
    "order_candidates": [],
    "category": "refund_status",
    "confidence": 0.9906283020973206
  }
}
```

<!-- E2_RESULTS_END -->

<!-- E3_RESULTS_START -->

### E3 — Manual notebook results

Executed inference-only notebook actions. No training, raw-data regeneration or payment action occurred.

| turn | message                    | tools                                                            | history_words | older_messages_omitted |
| ---- | -------------------------- | ---------------------------------------------------------------- | ------------- | ---------------------- |
| 1    | Where is ORD00026?         |                                                                  | 0             | False                  |
| 2    |                            |                                                                  | 0             | False                  |
| 3    |                            |                                                                  | 0             | False                  |
| 4    | ORD999999 never reached me | get_order_details                                                | 0             | False                  |
| 5    | Check (ORD000002).         | get_order_details, check_delay_compensation, predict_refund_risk | 0             | False                  |
| 6    | ORD000002 and ORD00026     |                                                                  | 0             | False                  |
| 7    | ORD0000027                 |                                                                  | 0             | False                  |
| 8    | ORDABC123                  |                                                                  | 0             | False                  |
| 9    | ord000002                  |                                                                  | 0             | False                  |
| 10   | Where is ORD00026?         |                                                                  | 77            | False                  |

History words measure the prior-turn view; omitted messages remain in full memory. Empty traces mean no action tool ran.

```json
[
  {
    "turn": 1,
    "message": "Where is ORD00026?",
    "tools_called": [],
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
      "order_candidates": ["ORD00026"],
      "category": null,
      "confidence": null
    }
  },
  {
    "turn": 1,
    "message": "",
    "tools_called": [],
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
      "raw_text": "",
      "order_candidates": [],
      "category": null,
      "confidence": null
    }
  },
  {
    "turn": 1,
    "message": "   ",
    "tools_called": [],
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
      "raw_text": "   ",
      "order_candidates": [],
      "category": null,
      "confidence": null
    }
  },
  {
    "turn": 1,
    "message": "ORD999999 never reached me",
    "tools_called": ["get_order_details"],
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
      "order_candidates": ["ORD999999"],
      "category": "late_delivery",
      "confidence": 0.9998095631599426
    }
  },
  {
    "turn": 1,
    "message": "Check (ORD000002).",
    "tools_called": [
      "get_order_details",
      "check_delay_compensation",
      "predict_refund_risk"
    ],
    "answer": "Order ORD000002 had a delay of 8 minutes. Calculated synthetic wallet credit eligibility: INR 0. This calculation does not issue a payment. When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request. [P01]",
    "trace": [
      {
        "thought": "Validate order existence before other actions.",
        "action": "get_order_details",
        "action_input": {
          "order_id": "ORD000002"
        },
        "observation": {
          "order_id": "ORD000002",
          "city": "Hyderabad",
          "payment_mode": "UPI",
          "promised_eta_min": 29,
          "actual_delivery_min": 37,
          "order_value_inr": 688,
          "membership_level": "Silver",
          "delay_min": 8
        }
      },
      {
        "thought": "Apply P01 regardless of ticket category.",
        "action": "check_delay_compensation",
        "action_input": {
          "order_id": "ORD000002"
        },
        "observation": {
          "order_id": "ORD000002",
          "delay_min": 8,
          "compensation_inr": 0,
          "policy_id": "P01"
        }
      },
      {
        "thought": "Provide proactive risk review separately from compensation.",
        "action": "predict_refund_risk",
        "action_input": {
          "order_id": "ORD000002"
        },
        "observation": {
          "order_id": "ORD000002",
          "risk_probability": 0.08586622029542923,
          "threshold": 0.2,
          "flag": false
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
      "raw_text": "Check (ORD000002).",
      "order_candidates": ["ORD000002"],
      "category": "wrong_or_missing_item",
      "confidence": 0.4930219054222107
    }
  },
  {
    "turn": 1,
    "message": "ORD000002 and ORD00026",
    "tools_called": [],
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
      "raw_text": "ORD000002 and ORD00026",
      "order_candidates": ["ORD000002", "ORD00026"],
      "category": null,
      "confidence": null
    }
  },
  {
    "turn": 1,
    "message": "ORD0000027",
    "tools_called": [],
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
      "raw_text": "ORD0000027",
      "order_candidates": ["ORD0000027"],
      "category": null,
      "confidence": null
    }
  },
  {
    "turn": 1,
    "message": "ORDABC123",
    "tools_called": [],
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
      "raw_text": "ORDABC123",
      "order_candidates": ["ORDABC123"],
      "category": null,
      "confidence": null
    }
  },
  {
    "turn": 1,
    "message": "ord000002",
    "tools_called": [],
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
      "raw_text": "ord000002",
      "order_candidates": ["ord000002"],
      "category": null,
      "confidence": null
    }
  },
  {
    "turn": 2,
    "message": "Where is ORD00026?",
    "tools_called": [],
    "answer": "Please provide a nonempty message and an order ID in the format ORD followed by six digits.",
    "trace": [],
    "memory": {
      "history": [
        {
          "role": "user",
          "text": "My order ORD000266 was late."
        },
        {
          "role": "AI",
          "text": "Order ORD000266 had a delay of 104 minutes. Calculated synthetic wallet credit eligibility: INR 100. This calculation does not issue a payment. When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request. [P01]"
        }
      ],
      "history_words": 77,
      "older_messages_omitted": false,
      "history_measurement": "available view; no prompt used",
      "recalled": [],
      "prompt_used": false
    },
    "perception": {
      "raw_text": "Where is ORD00026?",
      "order_candidates": ["ORD00026"],
      "category": null,
      "confidence": null
    }
  }
]
```

Confirmed all ten displayed validation examples. Malformed `ORD00026`, empty
text and whitespace-only text produced polite refusals with zero tools. Unknown
`ORD999999` called `get_order_details` exactly once, returned its not-found error
and stopped before compensation, risk or policy search. The valid punctuated
`(ORD000002)` control called lookup → compensation → risk and reported its actual
8-minute delay and INR 0 eligibility.

Rejected the mixed valid/malformed pair before acting, the seven-digit suffix,
alphanumeric ID and lowercase ID. In the final case, a preceding real turn had
stored `ORD000266`; the explicit malformed `ORD00026` still produced zero tools
and left that remembered ID intact. The setup turn itself used the three normal
order tools; those are not calls made by the displayed refusal.

The summary `turn` column indexes examples, not one continuous conversation.
The first nine examples started fresh sessions; the last displayed result is
user turn 2 after setup. Its 77 words count the available prior history, while
`prompt_used=false` confirms that history was not passed into a refusal prompt.
The graph therefore shows an available view for refusals, not proof of semantic
recall or full context-window testing. Every available view stayed within 150 words.
Preserved the full original JSON, table, saved graph and execution counts.
<!-- E3_RESULTS_END -->

## Verification and limitations

### E3 review — 13 December 2026

**E3: PASS.** Reproduced all ten pasted results with actual local tools and the
saved classifier. Compared spies around every tool invocation with the returned
trace for all eleven executed turns, including the separate setup turn. Verified
zero actual actions for malformed/empty input, lookup-only short circuiting for
the unknown order, punctuation handling and remembered-ID precedence. Direct order
tools returned error dictionaries for `None`, empty, malformed and unknown IDs.
No routing code change was required; E3 formalized validation already in the E2
core. Ran the focused tests:

```powershell
docker compose run --rm care python -m pytest -q tests/test_care_agent.py -k 'invalid_input or unknown_order'
```

**8 passed, 12 deselected in 2.84 s.** Deselected tests belong to other prepared
sub-parts. The offline inference audit matched pasted JSON exactly with saved
notebook evidence, reproduced the report-printer output and found a maximum
native/Docker numerical difference of `3.5762786865234375e-07` (absolute tolerance
`1e-6`). Kept original measured values. Protected data, model and generator hashes
were unchanged. Reviewed four executed action cells without saved errors and the
saved graph; no notebook cell was rerun or its outputs replaced. No training,
fitting, downloads or external action occurred.

Verified the exact staged E3 snapshot, excluding full semantic memory and later
uncommitted files, with the entire available suite:

```powershell
docker compose run --rm care sh -c 'cd .cache/e3_commit_export_20261213 && python -m pytest -q -o cache_dir=/tmp/care-e3-pytest'
```

**428 passed in 15.69 s.** The temporary container cache avoided the prior export
cache-write warning without skipping tests. The offline call-spy/evidence audit
also passed against the same snapshot and basic committed session interface.
Local `.cache` audit/export helpers remain excluded; the committed tests, helper
functions and executed notebook provide the reusable validation workflow.

The E3 commit includes only validation evidence helpers, validation tests, the
executed notebook and this report update. Full vector memory, its tests and
E4–E7 evaluations remain outside this commit. The committed basic E2 session
interface is sufficient for these checks; semantic memory remains an E4 task.

### E2 review — 13 December 2026

**E2: PASS — routing and trace review.** Confirmed five fresh-session routes,
controlled unknown facts, exact unsupported-query refusal, grounded source tags,
JSON-serializable four-field trace entries and answers below 80 words. Verified
Part C's actual category/confidence, E1 order tools and Part D prompt/mock reuse.
The policy-observation regression initially failed as expected, then passed after
copying the Context list. Ran E2 routing tests after correction:

```powershell
docker compose run --rm care python -m pytest -q tests/test_care_agent.py -k 'not invalid_input and not unknown_order and not compensation_followup'
```

**11 passed, 9 deselected in 2.21 s.** Deselected tests belong to later validation
or multi-turn memory evidence; no test was skipped or weakened to obtain a pass.
Preserved four executed E2 action cells and the zero-history graph. Notebook code
was not rerun or its saved results replaced during review. Documented the trace
correction separately using actual offline inference output. No fitting, training,
download or network LLM action occurred.

Verified the isolated export of exactly the six E2 commit files with the entire
available suite:

```powershell
docker compose run --rm care sh -c 'cd .cache/e2_commit_export_20261213 && python -m pytest -q'
```

**420 passed in 18.75 s**, with one pytest cache-write permission warning in the
isolated export; it did not affect test execution. The offline inference audit
also passed against that same export and its basic E2 session interface. Actual
tool calls matched trace actions, inputs and observations; the corrected policy
observation contained exactly three entries. Cached MiniLM inference used the
existing shared model and offline settings. Local `.cache` review helpers and
export copies are excluded from the commit.

The E2 commit includes the routing core, E2-only evaluation functions, executed
notebook, focused routing tests and the minimal `Memory` session interface needed
by `run_agent`. That interface retains supplied facts and the conversation buffer,
bounds the prompt view and exposes `recall`; it returns no semantic matches until
E4 adds the vector index. Tested recalled-turn formatting with supplied records,
not a claim of measured semantic recall. Full vector-memory code, E3-specific
validation evidence and E4–E7 evaluations remain uncommitted working preparation.
This separation follows the plan's instruction to implement routing now and
complete memory at E4. The Part E gate remains pending.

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

Run `notebooks/27_e4_three_part_memory.ipynb` after its separate preparation.
Inspect the conversation buffer, retained name/city/order facts and ranked semantic
recall, including bounded views and session isolation. Full vector-memory code,
its tests and E4–E7 evidence are excluded from the E3 commit. Complete E4–E7 before
assessing the Part E gate or beginning Part F.
