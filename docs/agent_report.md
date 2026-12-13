# Part E — Care agent with tools and memory

## Status

**Gate: PASS — Part E.** Completed and reviewed E1–E7, including all five original
acceptance criteria. Preserved seven executed notebooks, complete numerical
outputs, the twelve-turn transcript, eight scenarios and the single-agent
rationale. Earlier dated reviews retain their original scope/pending notes;
this completed gate supersedes those notes.

Stopped after the Part E gate. Part F implementation, new Part F tests,
publication and deployment remain outside the completed scope.

## Implementation contracts

### E1 — Tool dictionaries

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
| Asked about earlier discussion, without explicit ID     | Used manual-cosine semantic recall; first chunk `[MEMORY]` included the highest-ranked prior user turn and its actual turn number                                               |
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

### E4 — Memory semantics and limits

Kept one process-local `Memory` object per session. `buffer` retains all user/AI
messages in chronological order. `key_facts` retains supplied name, city and last
valid mentioned ID without replacing missing facts with empty strings. The name
parser stops before `from`, separating name and city in an introduction.
Unknown but well-formed mentioned IDs can replace the last mentioned ID; a later
lookup still validates existence. Malformed-ID turns never change key facts.

`history_for_prompt()` returns the newest contiguous suffix of whole messages
within `MAX_CONTEXT_TOKENS=150`, counting whitespace-separated words. It stops at
the first message that would exceed the limit. An oversized newest message gives
an empty view, while all full messages, facts and vectors survive. This is a
history-view budget, not a limit on total prompt size including tool/policy data.

Measured notebook `history_words` on the actual prior-turn view passed into the
prompt, before storing the current user/AI pair. `older_messages_omitted` compares
that view with the full prior buffer. For direct refusals, labelled it as the
available view because no prompt was used. Current query text reaches the prompt
separately. Stored refused turns on completion; whitespace-only messages have no
semantic vector because the shared encoder rejects empty input. User-turn numbers
remain one-based across every recorded turn.

Embedded original nonempty user text with the shared cached 384-dimensional
MiniLM revision recorded in Part C. `recall(query,k=2)` scores every earlier stored
user vector with the existing manual cosine implementation, returning actual
similarities with ties resolved by earlier turn number. Performed recall before
storing the current query. Never deleted older vectors when shortening the prompt
view, and never selected a prescribed turn number in production code. No database,
network LLM, live care action or multi-agent architecture was introduced.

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

<!-- E4_RESULTS_START -->

### E4 — Manual notebook results

Executed inference-only notebook actions. No training, raw-data regeneration or payment action occurred.

| turn | text                                    | score              |
| ---- | --------------------------------------- | ------------------ |
| 2    | My order ORD000266 was late.            | 0.6986770396277133 |
| 4    | What is my name and which order was it? | 0.4782230039158466 |

Recall scores rank prior user turns; full-message and vector counts describe retention, not prompt-view size.

```json
{
  "turns": [
    {
      "turn": 1,
      "message": "Hi, I am Leela from Kochi.",
      "tools_called": [],
      "answer": "Hello. Recorded name: Leela. Recorded city: Kochi. [MEMORY]",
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
        "raw_text": "Hi, I am Leela from Kochi.",
        "order_candidates": [],
        "category": "late_delivery",
        "confidence": 0.7487627863883972
      }
    },
    {
      "turn": 2,
      "message": "My order ORD000266 was late.",
      "tools_called": [
        "get_order_details",
        "check_delay_compensation",
        "predict_refund_risk"
      ],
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
            "text": "Hi, I am Leela from Kochi."
          },
          {
            "role": "AI",
            "text": "Hello. Recorded name: Leela. Recorded city: Kochi. [MEMORY]"
          }
        ],
        "history_words": 14,
        "older_messages_omitted": false,
        "history_measurement": "prior-turn view passed to prompt",
        "recalled": [
          {
            "turn": 1,
            "text": "Hi, I am Leela from Kochi.",
            "score": 0.1686294263097241
          }
        ],
        "prompt_used": true
      },
      "perception": {
        "raw_text": "My order ORD000266 was late.",
        "order_candidates": ["ORD000266"],
        "category": "late_delivery",
        "confidence": 0.9966631531715393
      }
    },
    {
      "turn": 3,
      "message": "Will I get compensation?",
      "tools_called": [
        "get_order_details",
        "check_delay_compensation",
        "predict_refund_risk"
      ],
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
            "text": "Hi, I am Leela from Kochi."
          },
          {
            "role": "AI",
            "text": "Hello. Recorded name: Leela. Recorded city: Kochi. [MEMORY]"
          },
          {
            "role": "user",
            "text": "My order ORD000266 was late."
          },
          {
            "role": "AI",
            "text": "Order ORD000266 had a delay of 104 minutes. Calculated synthetic wallet credit eligibility: INR 100. This calculation does not issue a payment. When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request. [P01]"
          }
        ],
        "history_words": 91,
        "older_messages_omitted": false,
        "history_measurement": "prior-turn view passed to prompt",
        "recalled": [
          {
            "turn": 1,
            "text": "Hi, I am Leela from Kochi.",
            "score": 0.09201736582950613
          },
          {
            "turn": 2,
            "text": "My order ORD000266 was late.",
            "score": 0.08015900523188796
          }
        ],
        "prompt_used": true
      },
      "perception": {
        "raw_text": "Will I get compensation?",
        "order_candidates": [],
        "category": "refund_status",
        "confidence": 0.5972380638122559
      }
    },
    {
      "turn": 4,
      "message": "What is my name and which order was it?",
      "tools_called": [],
      "answer": "Recorded name: Leela. Recorded order: ORD000266. Recorded city: Kochi. [MEMORY]",
      "trace": [],
      "memory": {
        "history": [
          {
            "role": "AI",
            "text": "Order ORD000266 had a delay of 104 minutes. Calculated synthetic wallet credit eligibility: INR 100. This calculation does not issue a payment. When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request. [P01]"
          },
          {
            "role": "user",
            "text": "Will I get compensation?"
          },
          {
            "role": "AI",
            "text": "Order ORD000266 had a delay of 104 minutes. Calculated synthetic wallet credit eligibility: INR 100. This calculation does not issue a payment. When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request. [P01]"
          }
        ],
        "history_words": 148,
        "older_messages_omitted": true,
        "history_measurement": "prior-turn view passed to prompt",
        "recalled": [
          {
            "turn": 2,
            "text": "My order ORD000266 was late.",
            "score": 0.47187195777841145
          },
          {
            "turn": 1,
            "text": "Hi, I am Leela from Kochi.",
            "score": 0.2504186516319256
          }
        ],
        "prompt_used": true
      },
      "perception": {
        "raw_text": "What is my name and which order was it?",
        "order_candidates": [],
        "category": "wrong_or_missing_item",
        "confidence": 0.7276021242141724
      }
    }
  ],
  "key_facts": {
    "name": "Leela",
    "city": "Kochi",
    "order_id": "ORD000266"
  },
  "recall_after_four_turns": [
    {
      "turn": 2,
      "text": "My order ORD000266 was late.",
      "score": 0.6986770396277133
    },
    {
      "turn": 4,
      "text": "What is my name and which order was it?",
      "score": 0.4782230039158466
    }
  ],
  "full_messages": 8,
  "vectors": 4,
  "oversized_newest_view_words": 0,
  "view_after_short_reply": [
    {
      "role": "AI",
      "text": "A recent reply."
    }
  ],
  "fresh_session_facts": {},
  "refusal_storage": "Recorded both sides; whitespace-only turns have no vector. Malformed IDs do not update facts."
}
```

Confirmed the three memory components served different purposes. Key facts
retained Leela, Kochi and `ORD000266`; the compensation follow-up used the stored
order ID and fresh order tools to reproduce 104 minutes and INR 100. On that turn,
semantic recall ranked the introduction (`0.09201736582950613`) above the late-order
message (`0.08015900523188796`), so the correct compensation response depended on
the explicit remembered-ID rule rather than the highest semantic match.

Recorded prompt-history sizes of 0, 14, 91 and 148 whitespace-separated words.
Turn 4 omitted older messages from its view while still naming Leela and
`ORD000266` from key facts. Preserved all 8 chronological messages and all 4 user
vectors. The first omitted introduction and its embedding were not deleted.
The post-session recall query ranked late-order turn 2 first
(`0.6986770396277133`) and identity/order turn 4 second (`0.4782230039158466`),
matching the table and saved graph. Cosine scores rank relevance; they are not
calibrated confidence or proof of policy correctness.

The 151-word newest-message guard returned an empty view, then returned only
`A recent reply.` when that short reply was appended. It never truncated or
removed the stored oversized message. A fresh session had no inherited facts.
Refused turns are retained; whitespace-only input has no semantic vector.
These checks demonstrate the E4 four-turn example and invariants, not the separate
prescribed 12-turn E5 conversation. Preserved original measured values, notebook
outputs and execution counts.
<!-- E4_RESULTS_END -->

<!-- E5_RESULTS_START -->

### E5 — Manual notebook results

Executed inference-only notebook actions. No training, raw-data regeneration or payment action occurred.

| turn | message                                                       | tools                                                            | history_words | older_messages_omitted |
| ---- | ------------------------------------------------------------- | ---------------------------------------------------------------- | ------------- | ---------------------- |
| 1    | Hi, I am Aarav from Pune.                                     |                                                                  | 0             | False                  |
| 2    | My order ORD000266 was very late.                             | get_order_details, check_delay_compensation, predict_refund_risk | 14            | False                  |
| 3    | Will I get any compensation for it?                           | get_order_details, check_delay_compensation, predict_refund_risk | 92            | False                  |
| 4    | Also what is the refund timeline for UPI?                     | search_policy                                                    | 79            | True                   |
| 5    | Can I use two promo codes next time?                          | search_policy                                                    | 132           | True                   |
| 6    | How do I change my registered mobile number?                  | search_policy                                                    | 88            | True                   |
| 7    | Do Gold members get free delivery?                            | search_policy                                                    | 130           | True                   |
| 8    | The app freezes on the cart page.                             | search_policy                                                    | 115           | True                   |
| 9    | What is the cancellation fee after the restaurant accepts?    | search_policy                                                    | 148           | True                   |
| 10   | Is Cash on Delivery allowed for a 2500 rupee order?           | search_policy                                                    | 131           | True                   |
| 11   | Remind me which order I complained about and what is my name? |                                                                  | 134           | True                   |
| 12   | What did I ask earlier about changing my number?              |                                                                  | 149           | True                   |

History words measure the prior-turn view; omitted messages remain in full memory. Empty traces mean no action tool ran.

Recorded 6/6 scripted checks as passing. Turn 3 uses the remembered ID followed by current tools; turn 11 uses key facts; turn 12 uses scored vector recall. These are separate memory outcomes.

```json
{
  "turns": [
    {
      "turn": 1,
      "message": "Hi, I am Aarav from Pune.",
      "tools_called": [],
      "answer": "Hello. Recorded name: Aarav. Recorded city: Pune. [MEMORY]",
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
        "raw_text": "Hi, I am Aarav from Pune.",
        "order_candidates": [],
        "category": "late_delivery",
        "confidence": 0.9363924264907837
      }
    },
    {
      "turn": 2,
      "message": "My order ORD000266 was very late.",
      "tools_called": [
        "get_order_details",
        "check_delay_compensation",
        "predict_refund_risk"
      ],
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
            "text": "Hi, I am Aarav from Pune."
          },
          {
            "role": "AI",
            "text": "Hello. Recorded name: Aarav. Recorded city: Pune. [MEMORY]"
          }
        ],
        "history_words": 14,
        "older_messages_omitted": false,
        "history_measurement": "prior-turn view passed to prompt",
        "recalled": [
          {
            "turn": 1,
            "text": "Hi, I am Aarav from Pune.",
            "score": 0.1523505583368502
          }
        ],
        "prompt_used": true
      },
      "perception": {
        "raw_text": "My order ORD000266 was very late.",
        "order_candidates": ["ORD000266"],
        "category": "late_delivery",
        "confidence": 0.9988226294517517
      }
    },
    {
      "turn": 3,
      "message": "Will I get any compensation for it?",
      "tools_called": [
        "get_order_details",
        "check_delay_compensation",
        "predict_refund_risk"
      ],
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
            "text": "Hi, I am Aarav from Pune."
          },
          {
            "role": "AI",
            "text": "Hello. Recorded name: Aarav. Recorded city: Pune. [MEMORY]"
          },
          {
            "role": "user",
            "text": "My order ORD000266 was very late."
          },
          {
            "role": "AI",
            "text": "Order ORD000266 had a delay of 104 minutes. Calculated synthetic wallet credit eligibility: INR 100. This calculation does not issue a payment. When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request. [P01]"
          }
        ],
        "history_words": 92,
        "older_messages_omitted": false,
        "history_measurement": "prior-turn view passed to prompt",
        "recalled": [
          {
            "turn": 2,
            "text": "My order ORD000266 was very late.",
            "score": 0.1131613409901101
          },
          {
            "turn": 1,
            "text": "Hi, I am Aarav from Pune.",
            "score": 0.045135776929809655
          }
        ],
        "prompt_used": true
      },
      "perception": {
        "raw_text": "Will I get any compensation for it?",
        "order_candidates": [],
        "category": "refund_status",
        "confidence": 0.9064348936080933
      }
    },
    {
      "turn": 4,
      "message": "Also what is the refund timeline for UPI?",
      "tools_called": ["search_policy"],
      "answer": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]",
      "trace": [
        {
          "thought": "Answer policy questions through D6 retrieval and sufficiency.",
          "action": "search_policy",
          "action_input": {
            "query": "Also what is the refund timeline for UPI?"
          },
          "observation": {
            "results": [
              {
                "id": "P02",
                "text": "## P02 - Refund Timelines\nApproved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed.\n\n",
                "start": 329,
                "end": 607,
                "score": 0.5638975818937165
              },
              {
                "id": "P12",
                "text": "## P12 - Escalation\nA ticket that stays unresolved for 48 hours is escalated to a senior care executive, who must respond within 24 hours. Orders flagged as high refund risk are reviewed by a human before any automatic rejection.\n",
                "start": 2746,
                "end": 2976,
                "score": 0.3720736101581453
              },
              {
                "id": "P05",
                "text": "## P05 - Failed Payments with Amount Deducted\nIf money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.\n\n",
                "start": 1095,
                "end": 1363,
                "score": 0.34256515999981335
              }
            ],
            "min_score": 0.13807457257385106,
            "sufficient": true
          }
        }
      ],
      "memory": {
        "history": [
          {
            "role": "user",
            "text": "Will I get any compensation for it?"
          },
          {
            "role": "AI",
            "text": "Order ORD000266 had a delay of 104 minutes. Calculated synthetic wallet credit eligibility: INR 100. This calculation does not issue a payment. When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request. [P01]"
          }
        ],
        "history_words": 79,
        "older_messages_omitted": true,
        "history_measurement": "prior-turn view passed to prompt",
        "recalled": [
          {
            "turn": 2,
            "text": "My order ORD000266 was very late.",
            "score": 0.2706967785682383
          },
          {
            "turn": 3,
            "text": "Will I get any compensation for it?",
            "score": 0.2177877387194072
          }
        ],
        "prompt_used": true
      },
      "perception": {
        "raw_text": "Also what is the refund timeline for UPI?",
        "order_candidates": [],
        "category": "refund_status",
        "confidence": 0.9889153838157654
      }
    },
    {
      "turn": 5,
      "message": "Can I use two promo codes next time?",
      "tools_called": ["search_policy"],
      "answer": "Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]",
      "trace": [
        {
          "thought": "Answer policy questions through D6 retrieval and sufficiency.",
          "action": "search_policy",
          "action_input": {
            "query": "Can I use two promo codes next time?"
          },
          "observation": {
            "results": [
              {
                "id": "P08",
                "text": "## P08 - Promo Codes and Discounts\nOnly one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers.\n\n",
                "start": 1832,
                "end": 2039,
                "score": 0.6415666206225732
              },
              {
                "id": "P06",
                "text": "## P06 - Cash on Delivery Rules\nCash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option.\n\n",
                "start": 1363,
                "end": 1570,
                "score": 0.2859124721786176
              },
              {
                "id": "P09",
                "text": "## P09 - Account and Mobile Number Changes\nThe registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification.\n\n",
                "start": 2039,
                "end": 2315,
                "score": 0.2817064388441583
              }
            ],
            "min_score": 0.13807457257385106,
            "sufficient": true
          }
        }
      ],
      "memory": {
        "history": [
          {
            "role": "user",
            "text": "Will I get any compensation for it?"
          },
          {
            "role": "AI",
            "text": "Order ORD000266 had a delay of 104 minutes. Calculated synthetic wallet credit eligibility: INR 100. This calculation does not issue a payment. When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request. [P01]"
          },
          {
            "role": "user",
            "text": "Also what is the refund timeline for UPI?"
          },
          {
            "role": "AI",
            "text": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]"
          }
        ],
        "history_words": 132,
        "older_messages_omitted": true,
        "history_measurement": "prior-turn view passed to prompt",
        "recalled": [
          {
            "turn": 2,
            "text": "My order ORD000266 was very late.",
            "score": 0.23985996923037933
          },
          {
            "turn": 3,
            "text": "Will I get any compensation for it?",
            "score": 0.15326202699934338
          }
        ],
        "prompt_used": true
      },
      "perception": {
        "raw_text": "Can I use two promo codes next time?",
        "order_candidates": [],
        "category": "app_or_account",
        "confidence": 0.7613286375999451
      }
    },
    {
      "turn": 6,
      "message": "How do I change my registered mobile number?",
      "tools_called": ["search_policy"],
      "answer": "The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]",
      "trace": [
        {
          "thought": "Answer policy questions through D6 retrieval and sufficiency.",
          "action": "search_policy",
          "action_input": {
            "query": "How do I change my registered mobile number?"
          },
          "observation": {
            "results": [
              {
                "id": "P09",
                "text": "## P09 - Account and Mobile Number Changes\nThe registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification.\n\n",
                "start": 2039,
                "end": 2315,
                "score": 0.6367611098107745
              },
              {
                "id": "P08",
                "text": "## P08 - Promo Codes and Discounts\nOnly one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers.\n\n",
                "start": 1832,
                "end": 2039,
                "score": 0.10508760132685997
              },
              {
                "id": "P10",
                "text": "## P10 - App Problems\nFor crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number.\n\n",
                "start": 2315,
                "end": 2538,
                "score": 0.0950444610149479
              }
            ],
            "min_score": 0.13807457257385106,
            "sufficient": true
          }
        }
      ],
      "memory": {
        "history": [
          {
            "role": "user",
            "text": "Also what is the refund timeline for UPI?"
          },
          {
            "role": "AI",
            "text": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]"
          },
          {
            "role": "user",
            "text": "Can I use two promo codes next time?"
          },
          {
            "role": "AI",
            "text": "Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]"
          }
        ],
        "history_words": 88,
        "older_messages_omitted": true,
        "history_measurement": "prior-turn view passed to prompt",
        "recalled": [
          {
            "turn": 5,
            "text": "Can I use two promo codes next time?",
            "score": 0.22029806289927892
          },
          {
            "turn": 2,
            "text": "My order ORD000266 was very late.",
            "score": 0.13472767682334466
          }
        ],
        "prompt_used": true
      },
      "perception": {
        "raw_text": "How do I change my registered mobile number?",
        "order_candidates": [],
        "category": "app_or_account",
        "confidence": 0.9997596144676208
      }
    },
    {
      "turn": 7,
      "message": "Do Gold members get free delivery?",
      "tools_called": ["search_policy"],
      "answer": "Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]",
      "trace": [
        {
          "thought": "Answer policy questions through D6 retrieval and sufficiency.",
          "action": "search_policy",
          "action_input": {
            "query": "Do Gold members get free delivery?"
          },
          "observation": {
            "results": [
              {
                "id": "P11",
                "text": "## P11 - Gold Membership Benefits\nGold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days.\n\n",
                "start": 2538,
                "end": 2746,
                "score": 0.7699940465473235
              },
              {
                "id": "P06",
                "text": "## P06 - Cash on Delivery Rules\nCash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option.\n\n",
                "start": 1363,
                "end": 1570,
                "score": 0.4506757979329539
              },
              {
                "id": "P01",
                "text": "## P01 - Late Delivery Compensation\nWhen an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.\n\n",
                "start": 24,
                "end": 329,
                "score": 0.3081282005560423
              }
            ],
            "min_score": 0.13807457257385106,
            "sufficient": true
          }
        }
      ],
      "memory": {
        "history": [
          {
            "role": "user",
            "text": "Also what is the refund timeline for UPI?"
          },
          {
            "role": "AI",
            "text": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]"
          },
          {
            "role": "user",
            "text": "Can I use two promo codes next time?"
          },
          {
            "role": "AI",
            "text": "Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]"
          },
          {
            "role": "user",
            "text": "How do I change my registered mobile number?"
          },
          {
            "role": "AI",
            "text": "The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]"
          }
        ],
        "history_words": 130,
        "older_messages_omitted": true,
        "history_measurement": "prior-turn view passed to prompt",
        "recalled": [
          {
            "turn": 2,
            "text": "My order ORD000266 was very late.",
            "score": 0.19211910785026345
          },
          {
            "turn": 3,
            "text": "Will I get any compensation for it?",
            "score": 0.1878726475856391
          }
        ],
        "prompt_used": true
      },
      "perception": {
        "raw_text": "Do Gold members get free delivery?",
        "order_candidates": [],
        "category": "wrong_or_missing_item",
        "confidence": 0.6424651741981506
      }
    },
    {
      "turn": 8,
      "message": "The app freezes on the cart page.",
      "tools_called": ["search_policy"],
      "answer": "For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]",
      "trace": [
        {
          "thought": "Answer policy questions through D6 retrieval and sufficiency.",
          "action": "search_policy",
          "action_input": {
            "query": "The app freezes on the cart page."
          },
          "observation": {
            "results": [
              {
                "id": "P10",
                "text": "## P10 - App Problems\nFor crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number.\n\n",
                "start": 2315,
                "end": 2538,
                "score": 0.5539033530485543
              },
              {
                "id": "P07",
                "text": "## P07 - Order Cancellation\nAn order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled.\n\n",
                "start": 1570,
                "end": 1832,
                "score": 0.15758171996107573
              },
              {
                "id": "P06",
                "text": "## P06 - Cash on Delivery Rules\nCash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option.\n\n",
                "start": 1363,
                "end": 1570,
                "score": 0.1484112145150808
              }
            ],
            "min_score": 0.13807457257385106,
            "sufficient": true
          }
        }
      ],
      "memory": {
        "history": [
          {
            "role": "user",
            "text": "Can I use two promo codes next time?"
          },
          {
            "role": "AI",
            "text": "Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]"
          },
          {
            "role": "user",
            "text": "How do I change my registered mobile number?"
          },
          {
            "role": "AI",
            "text": "The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]"
          },
          {
            "role": "user",
            "text": "Do Gold members get free delivery?"
          },
          {
            "role": "AI",
            "text": "Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]"
          }
        ],
        "history_words": 115,
        "older_messages_omitted": true,
        "history_measurement": "prior-turn view passed to prompt",
        "recalled": [
          {
            "turn": 2,
            "text": "My order ORD000266 was very late.",
            "score": 0.1881715838965493
          },
          {
            "turn": 7,
            "text": "Do Gold members get free delivery?",
            "score": 0.12960515042135692
          }
        ],
        "prompt_used": true
      },
      "perception": {
        "raw_text": "The app freezes on the cart page.",
        "order_candidates": [],
        "category": "app_or_account",
        "confidence": 0.9997162222862244
      }
    },
    {
      "turn": 9,
      "message": "What is the cancellation fee after the restaurant accepts?",
      "tools_called": ["search_policy"],
      "answer": "An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]",
      "trace": [
        {
          "thought": "Answer policy questions through D6 retrieval and sufficiency.",
          "action": "search_policy",
          "action_input": {
            "query": "What is the cancellation fee after the restaurant accepts?"
          },
          "observation": {
            "results": [
              {
                "id": "P07",
                "text": "## P07 - Order Cancellation\nAn order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled.\n\n",
                "start": 1570,
                "end": 1832,
                "score": 0.7850709043137464
              },
              {
                "id": "P05",
                "text": "## P05 - Failed Payments with Amount Deducted\nIf money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.\n\n",
                "start": 1095,
                "end": 1363,
                "score": 0.37015643425105893
              },
              {
                "id": "P04",
                "text": "## P04 - Food Quality Complaints\nComplaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review.\n\n",
                "start": 835,
                "end": 1095,
                "score": 0.3611246476764678
              }
            ],
            "min_score": 0.13807457257385106,
            "sufficient": true
          }
        }
      ],
      "memory": {
        "history": [
          {
            "role": "AI",
            "text": "Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]"
          },
          {
            "role": "user",
            "text": "How do I change my registered mobile number?"
          },
          {
            "role": "AI",
            "text": "The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]"
          },
          {
            "role": "user",
            "text": "Do Gold members get free delivery?"
          },
          {
            "role": "AI",
            "text": "Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]"
          },
          {
            "role": "user",
            "text": "The app freezes on the cart page."
          },
          {
            "role": "AI",
            "text": "For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]"
          }
        ],
        "history_words": 148,
        "older_messages_omitted": true,
        "history_measurement": "prior-turn view passed to prompt",
        "recalled": [
          {
            "turn": 4,
            "text": "Also what is the refund timeline for UPI?",
            "score": 0.3241251606600883
          },
          {
            "turn": 7,
            "text": "Do Gold members get free delivery?",
            "score": 0.30650819112304295
          }
        ],
        "prompt_used": true
      },
      "perception": {
        "raw_text": "What is the cancellation fee after the restaurant accepts?",
        "order_candidates": [],
        "category": "refund_status",
        "confidence": 0.6926946043968201
      }
    },
    {
      "turn": 10,
      "message": "Is Cash on Delivery allowed for a 2500 rupee order?",
      "tools_called": ["search_policy"],
      "answer": "Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]",
      "trace": [
        {
          "thought": "Answer policy questions through D6 retrieval and sufficiency.",
          "action": "search_policy",
          "action_input": {
            "query": "Is Cash on Delivery allowed for a 2500 rupee order?"
          },
          "observation": {
            "results": [
              {
                "id": "P06",
                "text": "## P06 - Cash on Delivery Rules\nCash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option.\n\n",
                "start": 1363,
                "end": 1570,
                "score": 0.7241320549299652
              },
              {
                "id": "P08",
                "text": "## P08 - Promo Codes and Discounts\nOnly one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers.\n\n",
                "start": 1832,
                "end": 2039,
                "score": 0.3245986500028903
              },
              {
                "id": "P11",
                "text": "## P11 - Gold Membership Benefits\nGold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days.\n\n",
                "start": 2538,
                "end": 2746,
                "score": 0.2580110467927632
              }
            ],
            "min_score": 0.13807457257385106,
            "sufficient": true
          }
        }
      ],
      "memory": {
        "history": [
          {
            "role": "user",
            "text": "Do Gold members get free delivery?"
          },
          {
            "role": "AI",
            "text": "Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]"
          },
          {
            "role": "user",
            "text": "The app freezes on the cart page."
          },
          {
            "role": "AI",
            "text": "For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]"
          },
          {
            "role": "user",
            "text": "What is the cancellation fee after the restaurant accepts?"
          },
          {
            "role": "AI",
            "text": "An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]"
          }
        ],
        "history_words": 131,
        "older_messages_omitted": true,
        "history_measurement": "prior-turn view passed to prompt",
        "recalled": [
          {
            "turn": 7,
            "text": "Do Gold members get free delivery?",
            "score": 0.419972185342117
          },
          {
            "turn": 9,
            "text": "What is the cancellation fee after the restaurant accepts?",
            "score": 0.23025018050878326
          }
        ],
        "prompt_used": true
      },
      "perception": {
        "raw_text": "Is Cash on Delivery allowed for a 2500 rupee order?",
        "order_candidates": [],
        "category": "payment_failure",
        "confidence": 0.9977467656135559
      }
    },
    {
      "turn": 11,
      "message": "Remind me which order I complained about and what is my name?",
      "tools_called": [],
      "answer": "Recorded name: Aarav. Recorded order: ORD000266. Recorded city: Pune. [MEMORY]",
      "trace": [],
      "memory": {
        "history": [
          {
            "role": "user",
            "text": "The app freezes on the cart page."
          },
          {
            "role": "AI",
            "text": "For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]"
          },
          {
            "role": "user",
            "text": "What is the cancellation fee after the restaurant accepts?"
          },
          {
            "role": "AI",
            "text": "An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]"
          },
          {
            "role": "user",
            "text": "Is Cash on Delivery allowed for a 2500 rupee order?"
          },
          {
            "role": "AI",
            "text": "Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]"
          }
        ],
        "history_words": 134,
        "older_messages_omitted": true,
        "history_measurement": "prior-turn view passed to prompt",
        "recalled": [
          {
            "turn": 2,
            "text": "My order ORD000266 was very late.",
            "score": 0.4921572769044754
          },
          {
            "turn": 3,
            "text": "Will I get any compensation for it?",
            "score": 0.188000571483621
          }
        ],
        "prompt_used": true
      },
      "perception": {
        "raw_text": "Remind me which order I complained about and what is my name?",
        "order_candidates": [],
        "category": "wrong_or_missing_item",
        "confidence": 0.9835207462310791
      }
    },
    {
      "turn": 12,
      "message": "What did I ask earlier about changing my number?",
      "tools_called": [],
      "answer": "Recalled turn 6: How do I change my registered mobile number? [MEMORY]",
      "trace": [],
      "memory": {
        "history": [
          {
            "role": "AI",
            "text": "For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]"
          },
          {
            "role": "user",
            "text": "What is the cancellation fee after the restaurant accepts?"
          },
          {
            "role": "AI",
            "text": "An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]"
          },
          {
            "role": "user",
            "text": "Is Cash on Delivery allowed for a 2500 rupee order?"
          },
          {
            "role": "AI",
            "text": "Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]"
          },
          {
            "role": "user",
            "text": "Remind me which order I complained about and what is my name?"
          },
          {
            "role": "AI",
            "text": "Recorded name: Aarav. Recorded order: ORD000266. Recorded city: Pune. [MEMORY]"
          }
        ],
        "history_words": 149,
        "older_messages_omitted": true,
        "history_measurement": "prior-turn view passed to prompt",
        "recalled": [
          {
            "turn": 6,
            "text": "How do I change my registered mobile number?",
            "score": 0.5552092335223526
          },
          {
            "turn": 11,
            "text": "Remind me which order I complained about and what is my name?",
            "score": 0.3058990264594898
          }
        ],
        "prompt_used": true
      },
      "perception": {
        "raw_text": "What did I ask earlier about changing my number?",
        "order_candidates": [],
        "category": "app_or_account",
        "confidence": 0.8733356595039368
      }
    }
  ],
  "checks": {
    "turn_3_remembered_order": true,
    "turn_11_key_facts": true,
    "turn_11_older_messages_omitted": true,
    "turn_12_top_recall_is_6": true,
    "turn_12_answer": true,
    "all_history_within_150": true
  },
  "full_messages": 24,
  "vectors": 12,
  "key_facts": {
    "name": "Aarav",
    "city": "Pune",
    "order_id": "ORD000266"
  },
  "memory_sources": {
    "turn_3": "key_facts.order_id then fresh order tools",
    "turn_11": "key_facts",
    "turn_12": "manual-cosine vector recall"
  }
}
```

Confirmed all six scripted checks in the exact twelve-message session. Turn 3
used `key_facts.order_id` to look up `ORD000266` again, calculated its 104-minute
delay and INR 100 synthetic eligibility, and kept refund-risk review separate.
Turn 11 named Aarav and `ORD000266` from key facts even though neither appeared
in its bounded history view. Turn 12 answered from semantic recall of turn 6:
`How do I change my registered mobile number?`, with cosine similarity
`0.5552092335223526`; the runner-up was turn 11 at `0.3058990264594898`. The original
turn-6 question was absent from the turn-12 history view. These outcomes verify
three different memory paths rather than treating every correct answer as recall.

The prompt-history views contained 0, 14, 92, 79, 132, 88, 130, 115, 148, 131, 134
and 149 words. Older messages were first omitted on turn 4 and remained omitted
through turn 12; the maximum was 149 against the 150-word limit. Omission affected
only the prompt view. Full storage retained all 24 user/AI messages, all 12 user
vectors and the Aarav/Pune/order facts.

Recorded exactly 13 action-tool calls: lookup → compensation → risk on each of
turns 2 and 3, then one policy search on each of turns 4–10. Introduction, key-fact
recall and earlier-question recall used no action tools. The seven policy answers
cited P02, P08, P09, P11, P10, P07 and P06 in order and matched the supplied
handbook conditions. Every answer stayed below 80 words. These are results on the
prescribed session, not an unseen-query accuracy claim or an actual credit action.
Preserved the complete transcript, all traces, recall scores, measured table,
saved history graph and execution counts. No routing or memory fix was required.
<!-- E5_RESULTS_END -->

<!-- E6_RESULTS_START -->

### E6 — Manual notebook results

Executed inference-only notebook actions. No training, raw-data regeneration or payment action occurred.

| scenario | message                                         | tools                                                            | promised | actual | delay_min | compensation_inr | policy_id | expected_delay | expected_inr | expected                           | match |
| -------- | ----------------------------------------------- | ---------------------------------------------------------------- | -------- | ------ | --------- | ---------------- | --------- | -------------- | ------------ | ---------------------------------- | ----- |
| 1        | ORD000266 was delivered so late, what do I get? | get_order_details, check_delay_compensation, predict_refund_risk | 30       | 134    | 104       | 100              | P01       | 104            | 100          | P01 order calculation              | True  |
| 2        | Order ORD000047 arrived late                    | get_order_details, check_delay_compensation, predict_refund_risk | 41       | 99     | 58        | 50               | P01       | 58             | 50           | P01 order calculation              | True  |
| 3        | ORD000009 reached after a long wait             | get_order_details, check_delay_compensation, predict_refund_risk | 37       | 67     | 30        | 50               | P01       | 30             | 50           | P01 order calculation              | True  |
| 4        | ORD000001 was a bit late                        | get_order_details, check_delay_compensation, predict_refund_risk | 31       | 60     | 29        | 0                | P01       | 29             | 0            | P01 order calculation              | True  |
| 5        | ORD000002 was fine, just checking the status    | get_order_details, check_delay_compensation, predict_refund_risk | 29       | 37     | 8         | 0                | P01       | 8              | 0            | P01 order calculation              | True  |
| 6        | ORD999999 never reached me                      | get_order_details                                                | None     | None   | None      | None             | None      | None           | None         | lookup only; not found             | True  |
| 7        | Where is ORD00026?                              |                                                                  | None     | None   | None      | None             | None      | None           | None         | zero tools; malformed              | True  |
| 8        | How long does a card refund take?               | search_policy                                                    | None     | None   | None      | None             | P02       | None           | None         | search only; P02 5–7 business days | True  |

Matched 8/8 prescribed scenarios. Order rows compare actual times and P01 amounts; refusal rows check action counts; the card-refund row checks P02 separately.

```json
{
  "table": [
    {
      "scenario": 1,
      "message": "ORD000266 was delivered so late, what do I get?",
      "tools": "get_order_details, check_delay_compensation, predict_refund_risk",
      "promised": 30,
      "actual": 134,
      "delay_min": 104,
      "compensation_inr": 100,
      "policy_id": "P01",
      "expected_delay": 104,
      "expected_inr": 100,
      "expected": "P01 order calculation",
      "match": true
    },
    {
      "scenario": 2,
      "message": "Order ORD000047 arrived late",
      "tools": "get_order_details, check_delay_compensation, predict_refund_risk",
      "promised": 41,
      "actual": 99,
      "delay_min": 58,
      "compensation_inr": 50,
      "policy_id": "P01",
      "expected_delay": 58,
      "expected_inr": 50,
      "expected": "P01 order calculation",
      "match": true
    },
    {
      "scenario": 3,
      "message": "ORD000009 reached after a long wait",
      "tools": "get_order_details, check_delay_compensation, predict_refund_risk",
      "promised": 37,
      "actual": 67,
      "delay_min": 30,
      "compensation_inr": 50,
      "policy_id": "P01",
      "expected_delay": 30,
      "expected_inr": 50,
      "expected": "P01 order calculation",
      "match": true
    },
    {
      "scenario": 4,
      "message": "ORD000001 was a bit late",
      "tools": "get_order_details, check_delay_compensation, predict_refund_risk",
      "promised": 31,
      "actual": 60,
      "delay_min": 29,
      "compensation_inr": 0,
      "policy_id": "P01",
      "expected_delay": 29,
      "expected_inr": 0,
      "expected": "P01 order calculation",
      "match": true
    },
    {
      "scenario": 5,
      "message": "ORD000002 was fine, just checking the status",
      "tools": "get_order_details, check_delay_compensation, predict_refund_risk",
      "promised": 29,
      "actual": 37,
      "delay_min": 8,
      "compensation_inr": 0,
      "policy_id": "P01",
      "expected_delay": 8,
      "expected_inr": 0,
      "expected": "P01 order calculation",
      "match": true
    },
    {
      "scenario": 6,
      "message": "ORD999999 never reached me",
      "tools": "get_order_details",
      "promised": null,
      "actual": null,
      "delay_min": null,
      "compensation_inr": null,
      "policy_id": null,
      "expected_delay": null,
      "expected_inr": null,
      "expected": "lookup only; not found",
      "match": true
    },
    {
      "scenario": 7,
      "message": "Where is ORD00026?",
      "tools": "",
      "promised": null,
      "actual": null,
      "delay_min": null,
      "compensation_inr": null,
      "policy_id": null,
      "expected_delay": null,
      "expected_inr": null,
      "expected": "zero tools; malformed",
      "match": true
    },
    {
      "scenario": 8,
      "message": "How long does a card refund take?",
      "tools": "search_policy",
      "promised": null,
      "actual": null,
      "delay_min": null,
      "compensation_inr": null,
      "policy_id": "P02",
      "expected_delay": null,
      "expected_inr": null,
      "expected": "search only; P02 5–7 business days",
      "match": true
    }
  ],
  "turns": [
    {
      "turn": 1,
      "message": "ORD000266 was delivered so late, what do I get?",
      "tools_called": [
        "get_order_details",
        "check_delay_compensation",
        "predict_refund_risk"
      ],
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
        "raw_text": "ORD000266 was delivered so late, what do I get?",
        "order_candidates": ["ORD000266"],
        "category": "wrong_or_missing_item",
        "confidence": 0.6918209195137024
      }
    },
    {
      "turn": 1,
      "message": "Order ORD000047 arrived late",
      "tools_called": [
        "get_order_details",
        "check_delay_compensation",
        "predict_refund_risk"
      ],
      "answer": "Order ORD000047 had a delay of 58 minutes. Calculated synthetic wallet credit eligibility: INR 50. This calculation does not issue a payment. When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request. [P01]",
      "trace": [
        {
          "thought": "Validate order existence before other actions.",
          "action": "get_order_details",
          "action_input": {
            "order_id": "ORD000047"
          },
          "observation": {
            "order_id": "ORD000047",
            "city": "Bengaluru",
            "payment_mode": "UPI",
            "promised_eta_min": 41,
            "actual_delivery_min": 99,
            "order_value_inr": 751,
            "membership_level": "Silver",
            "delay_min": 58
          }
        },
        {
          "thought": "Apply P01 regardless of ticket category.",
          "action": "check_delay_compensation",
          "action_input": {
            "order_id": "ORD000047"
          },
          "observation": {
            "order_id": "ORD000047",
            "delay_min": 58,
            "compensation_inr": 50,
            "policy_id": "P01"
          }
        },
        {
          "thought": "Provide proactive risk review separately from compensation.",
          "action": "predict_refund_risk",
          "action_input": {
            "order_id": "ORD000047"
          },
          "observation": {
            "order_id": "ORD000047",
            "risk_probability": 0.5568739771842957,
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
        "raw_text": "Order ORD000047 arrived late",
        "order_candidates": ["ORD000047"],
        "category": "late_delivery",
        "confidence": 0.9997898936271667
      }
    },
    {
      "turn": 1,
      "message": "ORD000009 reached after a long wait",
      "tools_called": [
        "get_order_details",
        "check_delay_compensation",
        "predict_refund_risk"
      ],
      "answer": "Order ORD000009 had a delay of 30 minutes. Calculated synthetic wallet credit eligibility: INR 50. This calculation does not issue a payment. When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request. [P01]",
      "trace": [
        {
          "thought": "Validate order existence before other actions.",
          "action": "get_order_details",
          "action_input": {
            "order_id": "ORD000009"
          },
          "observation": {
            "order_id": "ORD000009",
            "city": "Coimbatore",
            "payment_mode": "Card",
            "promised_eta_min": 37,
            "actual_delivery_min": 67,
            "order_value_inr": 204,
            "membership_level": "Gold",
            "delay_min": 30
          }
        },
        {
          "thought": "Apply P01 regardless of ticket category.",
          "action": "check_delay_compensation",
          "action_input": {
            "order_id": "ORD000009"
          },
          "observation": {
            "order_id": "ORD000009",
            "delay_min": 30,
            "compensation_inr": 50,
            "policy_id": "P01"
          }
        },
        {
          "thought": "Provide proactive risk review separately from compensation.",
          "action": "predict_refund_risk",
          "action_input": {
            "order_id": "ORD000009"
          },
          "observation": {
            "order_id": "ORD000009",
            "risk_probability": 0.3145766854286194,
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
        "raw_text": "ORD000009 reached after a long wait",
        "order_candidates": ["ORD000009"],
        "category": "late_delivery",
        "confidence": 0.999993085861206
      }
    },
    {
      "turn": 1,
      "message": "ORD000001 was a bit late",
      "tools_called": [
        "get_order_details",
        "check_delay_compensation",
        "predict_refund_risk"
      ],
      "answer": "Order ORD000001 had a delay of 29 minutes. Calculated synthetic wallet credit eligibility: INR 0. This calculation does not issue a payment. When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request. [P01]",
      "trace": [
        {
          "thought": "Validate order existence before other actions.",
          "action": "get_order_details",
          "action_input": {
            "order_id": "ORD000001"
          },
          "observation": {
            "order_id": "ORD000001",
            "city": "Bengaluru",
            "payment_mode": "UPI",
            "promised_eta_min": 31,
            "actual_delivery_min": 60,
            "order_value_inr": 334,
            "membership_level": "Gold",
            "delay_min": 29
          }
        },
        {
          "thought": "Apply P01 regardless of ticket category.",
          "action": "check_delay_compensation",
          "action_input": {
            "order_id": "ORD000001"
          },
          "observation": {
            "order_id": "ORD000001",
            "delay_min": 29,
            "compensation_inr": 0,
            "policy_id": "P01"
          }
        },
        {
          "thought": "Provide proactive risk review separately from compensation.",
          "action": "predict_refund_risk",
          "action_input": {
            "order_id": "ORD000001"
          },
          "observation": {
            "order_id": "ORD000001",
            "risk_probability": 0.12993603944778442,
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
        "raw_text": "ORD000001 was a bit late",
        "order_candidates": ["ORD000001"],
        "category": "late_delivery",
        "confidence": 0.9661998748779297
      }
    },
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
  ],
  "all_matched": true
}
```

Confirmed all eight prescribed scenarios in separate fresh sessions. The five
found orders reproduced promised/actual times of 30/134, 41/99, 37/67, 31/60 and
29/37 minutes. Their signed delays were 104, 58, 30, 29 and 8 minutes; P01 produced
INR 100, 50, 50, 0 and 0. The 30-minute and 29-minute rows verify the inclusive
eligibility boundary. Each found order used lookup → compensation → risk even
when the message only asked for status. Kept model risk separate from the P01
calculation; neither result approved/rejected a refund or issued a payment.

Unknown `ORD999999` triggered exactly one lookup and a polite not-found refusal.
Malformed `ORD00026` triggered no tools. Their null calculation fields mean no
compensation was computed, rather than an INR 0 eligibility result. The final
scenario used only `search_policy`, ranked P02 first and correctly stated that
card refunds take 5–7 business days after approval. Verified that complete wording
in addition to the source tag.

All eight results were user turn 1 with empty history and recall; runtime checks
confirmed eight distinct session objects. Recorded 17 action-tool calls: fifteen
for the five found orders, one for the unknown lookup and one for policy search.
The expected-versus-measured graph matched the five valid-order table rows.
Preserved all eight table rows, expected values, match flags, actual answers,
traces, saved figure and execution counts. The 8/8 result applies to the supplied
scenarios, not generalization to unseen requests. No agent/tool fix was required.
<!-- E6_RESULTS_END -->

<!-- E7_RESULTS_START -->

### E7 — Manual notebook results

Used one deterministic orchestrator for four tightly scoped, read-only tools.
Kept validation and tool ordering inspectable in one rule table.
Reused a small editable handbook and the existing trained classifiers.
Kept session facts, recent history and semantic recall within one local memory object.
Independent specialists would be useful for larger workflows with distinct ownership or access controls.
An intake specialist would validate IDs and hand off raw text, classification and confidence.
An order specialist would return validated order details, compensation eligibility and risk probability.
A policy specialist would return ranked source text, citation IDs and sufficiency to a response coordinator.
Handoffs would retain session identity and action traces; high-risk decisions would require human review.
These specialist roles remain hypothetical; no multi-agent architecture or live refund action was implemented.

Part E gate remains pending independent evidence review.

Reviewed the ten-line discussion against the final original task (numbered 3
again in the brief). Explained the single orchestrator's fit for four read-only
tools and a small handbook, the conditions for independent specialists and the
intake/order/policy responsibilities and handoff payloads. No specialist agents,
external actions or multi-agent architecture were implemented. The printed pending
note above preceded independent gate verification; the completed gate below
supersedes it. Preserved the saved notebook output and execution counts.
<!-- E7_RESULTS_END -->

## Verification and limitations

### E7 review — 13 December 2026

**E7: PASS.** Verified ten rationale lines against the required 6–10 lines.
Matched the pasted discussion exactly to the saved report-printing cell and the
`RATIONALE` constant. Checked named specialist responsibilities, classification,
validated order details, risk probability, policy citations, session identity and
trace handoffs. These remain hypothetical responsibilities, not implemented
agents. The notebook recorded all six preceding notebooks as 4/4 substantive
action cells executed; preserved extra empty cells without treating them as
missing actions.

Added eight focused report-output checks: all seven saved notebook/report blocks
retain their original measured evidence and printing contracts, and the final
discussion covers the required scope. Kept E1–E6 evaluation functions unchanged;
added only the rationale constant and E7 printer branch. Preserved the original
E2 trace output together with its already documented list-alias correction and
fresh corrected observation; no obsolete output was relabelled as a fresh run.

Ran the full available Docker suite after formatting:

```powershell
docker compose run --rm care python -m pytest -q
```

**451 passed in 19.49 s.** No notebook cells were rerun or saved outputs replaced.
No model/scaler fitting, CV/search, clustering, neural training or downloads
occurred. Part F remains unstarted by explicit scope decision.

### E6 review — 13 December 2026

**E6: PASS.** Verified every prescribed message, fresh-session isolation, real
order arithmetic, policy IDs, response text and exact action order. Added focused
saved-evidence tests for all eight messages/results, empty prior memory, trace
shape, compensation/risk separation, the two refusal paths, complete card-refund
wording and report/table/printer consistency. Added public
`check_delay_compensation` boundary tests using synthetic lookup stand-ins at
−5, 29, 30, 59 and 60 minutes; these preserved signed delay and returned INR
0, 0, 50, 50 and 100. No canonical order was changed. Ran:

```powershell
docker compose run --rm care python -m pytest -q tests/test_agent_scenarios.py
```

**8 passed in 2.57 s.** Independently reproduced all eight scenarios through real
cached inference and compared every actual call with trace action/input/output.
Confirmed eight distinct fresh sessions and all 17 expected calls. Rechecked the
five order rows directly against `orders_clean.csv`, independently calculated P01
amounts, and checked polite refusals plus P02's 5–7 business days after approval.
All eight match flags remained true. Pasted report JSON matched the saved notebook
exactly, and the report printer reproduced its saved final cell.

Verified the isolated export of exactly the four staged E6 files with the full
available suite:

```powershell
docker compose run --rm care sh -c 'cd .cache/e6_commit_export_20261213 && python -m pytest -q -o cache_dir=/tmp/care-e6-pytest'
```

**443 passed in 17.02 s.** The independent offline scenario audit also passed
against that same export: eight distinct fresh sessions, all eight matches, all
17 actual tool calls, canonical order arithmetic, both refusal contracts and
complete P02 card-refund wording. Protected hashes stayed unchanged. No E7 code
was needed. Local `.cache` review/export helpers are excluded; committed tests,
evidence functions and the executed notebook provide the reusable E6 workflow.

Maximum native/Docker numerical difference was `5.960464477539063e-08`, in scenario
1's classifier confidence (absolute tolerance `1e-6`). Kept original measured
values and identical answers. Protected data, models and generator hashes were
unchanged. Reviewed four executed action cells without saved errors and the
compensation graph; no notebook cell was rerun or its outputs replaced. No
fitting, training, downloads or external care action occurred. E7 and the Part E
gate remain pending; this review does not authorize Part F.

### E5 review — 13 December 2026

**E5: PASS.** Reviewed the exact twelve original messages in one uninterrupted
session. Verified required compensation, key-fact retention after history omission
and turn-6 semantic recall with its measured score. Added focused saved-evidence
tests for exact message order, chronological turns, buffer/vector counts, actual
history word counts, current-turn exclusion, required answers, trace/action order
and complete report/printer consistency. The tests use committed outputs and do
not train models or download embeddings. Ran:

```powershell
docker compose run --rm care python -m pytest -q tests/test_scripted_session.py
```

**3 passed in 2.55 s.** Separately reproduced the same twelve messages once in one
new session through cached CPU inference, without executing notebook cells or
replacing saved outputs. Compared all 13 actual tool calls with trace actions,
inputs and observations. Independently recomputed semantic ranks using float64
dot products/norms, agreeing with manual cosine within `1e-12`. Confirmed recall
used previous turns only, full storage reached 24 messages/12 vectors and no
prompt-history view exceeded 150 words. All six checks passed in reproduction.

Verified the isolated export of exactly the four staged E5 files with the full
available suite:

```powershell
docker compose run --rm care sh -c 'cd .cache/e5_commit_export_20261213 && python -m pytest -q -o cache_dir=/tmp/care-e5-pytest'
```

**435 passed in 17.03 s.** The independent offline session audit also passed
against that same snapshot: all six checks, all 13 actual tool calls, cosine
rankings, 24 retained messages, 12 vectors and the 149-word maximum history view.
Protected hashes remained unchanged. No later E6/E7 code was needed. Local
`.cache` review/export helpers are excluded; the committed evidence functions,
transcript tests and executed notebook provide the reusable E5 workflow.

Pasted JSON matched notebook evidence exactly, and the report-printer output
matched its saved final cell. Maximum native/Docker numerical difference was
`3.5762786865234375e-07`, in turn 9's classifier confidence (absolute tolerance
`1e-6`). Kept original measured values and answers. Protected data, model and
generator hashes were unchanged. Reviewed four executed action cells without
saved errors and the history graph. No fitting, training, downloads or external
care action occurred. E6–E7 and the Part E gate remain pending.

### E4 review — 13 December 2026

**E4: PASS.** Completed the three-part `Memory` implementation using the shared
cached 384-dimensional MiniLM model and existing manual cosine function. Kept
full storage separate from the bounded history view and retained the public
session interface used by the E2 routing core. Added the prepared memory tests
and remembered-order integration test; retained all committed routing and
validation tests. Synthetic-vector stand-ins keep unit tests independent of
encoder downloads or training. Ran:

```powershell
docker compose run --rm care python -m pytest -q tests/test_care_memory.py tests/test_care_agent.py -k 'facts_persist or budget_exact or recall_original or compensation_followup'
```

**4 passed, 19 deselected in 3.02 s.** These focused checks cover fact retention and
isolation, the exact 150-word boundary, oversized-message handling, vector
retention after history omission, current-query exclusion, stable cosine ties,
blank-turn recording and compensation follow-ups. Other tests were outside this
focused selection, not skipped or weakened.

Independently reproduced the saved notebook evidence offline with the real cached
encoder. Recomputed recall rankings directly using float64 dot products and norms,
agreeing with the production manual-cosine results within `1e-12`. Inspected the
actual pre-record vector store on each recall, confirming returned turn numbers
preceded the current turn. Checked prompt histories, role pairs, full buffer and
vector counts, fact persistence and fresh-session isolation. Pasted report JSON
matched saved evidence exactly; the report-printer output also matched. Maximum
native/Docker numerical difference was `5.364418029785156e-07` (absolute tolerance
`1e-6`). Protected data, models and generator hashes stayed unchanged.

Verified the isolated export of exactly the six staged E4 files with the entire
available suite:

```powershell
docker compose run --rm care sh -c 'cd .cache/e4_commit_export_20261213 && python -m pytest -q -o cache_dir=/tmp/care-e4-pytest'
```

**432 passed in 17.28 s.** The independent real-embedding/cosine audit also passed
against that same export, including history sizes 0/14/91/148, retained storage,
current-turn exclusion, fresh-session isolation and unchanged protected hashes.
Used only cached CPU MiniLM inference with offline settings. Local `.cache`
review helpers and export copies are excluded from Git; committed functions,
tests and the executed notebook provide the reusable E4 workflow.

Reviewed four executed notebook action cells without saved errors and the recall
graph. No notebook cell was rerun or its saved output replaced. No fitting,
training, downloads or external care action occurred. E5–E7 and the Part E gate
remain pending; this review does not establish the prescribed turn-6 recall in
E5 or the eight fresh-session E6 scenario results.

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

### Initial preparation verification — historical

These preparation results precede the completed E1–E7 reviews above.

Ran the focused Docker tests after the initial extractor correction: **53 passed
in 2.53 s**. The first run exposed ordinary `order` being parsed as an ID prefix;
corrected the shared extractor without relaxing the check. Added two further
checks for multiple IDs and the existing `app_or_account` category name, then ran
the full Docker suite: **431 passed in 16.22 s**. Final full verification after the
order-answer heading cleanup passed: **431 passed in 14.17 s**.

Validated Python source syntax and all 28 new notebook action cells without
executing notebook code. Confirmed four unexecuted action cells per notebook and
empty saved outputs. Used the existing Black and Prettier formatters. Checked
Docker CLI 29.10.1, Compose 5.8.1, Engine 29.10.1 and the existing `care` image;
no rebuild or dependency change was needed. Test commands:

```powershell
docker compose run --rm care python -m pytest -q tests/test_care_tools.py tests/test_care_memory.py tests/test_care_agent.py
docker compose run --rm care python -m pytest -q
```

Focused tests used real saved order data and v2 prediction parity, synthetic
vectors for memory invariants, and spies/stand-ins for agent actions and ticket
classification. These preparation checks alone did not establish real-encoder
recall or full scenario outcomes; the later E4–E6 reviews provide that evidence.
The E7 review and completed gate below supersede all initial pending notes. No real
model/scaler fitting, CV/search, clustering or neural training was executed.

Synthetic data, post-delivery risk features and
the small supplied policy benchmark limit generalization. Preserved Part D's
measured retrieval limitations: a real citation can still refer to an inapplicable
policy. One saved cutoff does not guarantee correct routing on unseen wording.
No training or embeddings download is required for verification; use existing
trusted artifacts and the cached model. No Part F implementation is authorized by
this preparation. The E1 commit scope excludes later agent, memory and scenario implementation. No push was authorized.

## Part E gate

**Gate: PASS — Part E. E1–E7 and all five original acceptance criteria passed
review.** This records the required local assignment contracts and supplied
scenarios, not unseen-query reliability or a guaranteed grade.

| Criterion ID                         | Requirement                                                                                                           | Observed evidence                                                                                                                                                                                                                                                      | Status | Action needed |
| ------------------------------------ | --------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------ | ------------- |
| E.1 / E-AC.1                         | Four documented tools, dictionary/error contracts, shared lookup and v2 inference                                     | `src/tools.py`; exact `ORD[0-9]{6}` validation; required detail/risk/compensation/retrieval fields; direct malformed/missing/unknown ID errors; real `predict_one` parity                                                                                              | PASS   | None          |
| E.2 / E-AC.2                         | Perceive → reason → act → observe, explicit routing rules and four trace fields                                       | `src/agent.py`; documented precedence table; raw ID extraction; classifier-independent order lookup/compensation; grounded `build_prompt`/`mock_llm`; JSON traces matched actual calls; corrected policy observations retain three results                             | PASS   | None          |
| E.3 / E-AC.3                         | Polite malformed/empty zero-tool refusal and unknown-order lookup-only short circuit                                  | E3 full output; current guarded audit confirmed zero actions for malformed/empty/whitespace and exactly one `get_order_details` for `ORD999999`, with no later tools                                                                                                   | PASS   | None          |
| E.4 / E-AC.4a                        | Full buffer, safe retained facts, shared 384-dimensional vectors/manual cosine, bounded history and session isolation | `src/memory.py`; k=2 recall; current turn excluded; exact 150/151-word tests; prior messages/vectors/facts preserved; independent dot-product/norm ranks within `1e-12`; fresh sessions isolated                                                                       | PASS   | None          |
| E.5 / E-AC.4b                        | Exact twelve-turn transcript and required turn 3/11/12 memory outcomes                                                | Complete E5 transcript and all six checks; turn 3: `ORD000266`, 104 minutes, INR 100; turn 11: Aarav/order from facts after omission; turn 12: turn 6 mobile-number recall at `0.5552092335223526`; 24 messages, 12 vectors, max history 149 words, 13 real tool calls | PASS   | None          |
| E.6 / E-AC.5                         | Eight fresh scenarios, correct real times/amounts, boundary calculations and P02 timeline                             | Complete eight-row E6 table and traces; 8/8 matched; delays 104/58/30/29/8 → INR 100/50/50/0/0; 17 actual calls; zero/one-tool refusals; P02 card refund 5–7 business days after approval; public-tool −5/29/30/59/60 boundaries checked                               | PASS   | None          |
| E.7 (original final task numbered 3) | 6–10 lines explaining one agent and hypothetical specialists/handoffs                                                 | Ten saved/pasted lines; intake/order/policy roles and response-coordinator handoffs; no multi-agent implementation                                                                                                                                                     | PASS   | None          |
| E-EVIDENCE                           | Complete reports, executed notebook evidence, actual tests and immutable source artifacts                             | Seven notebooks with 28 substantive executed action cells and no saved errors; all report printers/numerical blocks checked; full Docker suite 451 passed; generator text matched Appendix A; protected hashes unchanged                                               | PASS   | None          |

### Independent gate verification

Ran the current-scope audit using only the cached CPU MiniLM revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`:

```powershell
docker compose run --rm -e HF_HOME=/app/.cache/huggingface -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 care python .cache/e7_review/audit_part_e_gate.py /app
```

Blocked estimator/pipeline/scaler/clustering/search fits, backward passes,
optimizer updates, training-mode activation and socket connections during the
inference audit. Allowed inference evaluation mode. Reproduced E5 in one new
session and E6 in eight distinct sessions, checked all 30 corresponding actual
tool calls against trace inputs/observations, and independently recomputed
semantic ranks. Repeated direct blank/malformed/unknown refusal checks and public
P01 boundary checks. Verified required function signatures, docstrings, k=2,
`MAX_CONTEXT_TOKENS=150` and `RISK_THRESHOLD=0.2`.

Matched generator text to its original Appendix A code without regeneration.
Checked the five named order times in both canonical raw and cleaned data.
Preserved hashes of raw/processed data, model files, generator and all saved
notebooks through the guarded audit. E5/E6 maximum native/Docker differences were
`3.5762786865234375e-07` and `5.960464477539063e-08`, respectively (absolute tolerance
`1e-6`); kept original report values and identical answers. No notebook action
cells, fitting, downloads or canonical artifact replacement were performed.

Local `.cache` audit/export aids are excluded from Git. Their commands document
actual review runs; committed reusable functions, tests and executed notebooks
provide the reproduction route. The original brief's manual algorithms and the
deterministic mock remain in place. No production LLM, agent framework,
vector database, real refund action or new dependency was introduced.

Also verified an isolated export of exactly the staged E7 completion commit,
excluding ignored preparation/cache files:

```powershell
docker compose run --rm care sh -c 'cd .cache/e7_commit_export_20261213 && python -m pytest -q -o cache_dir=/tmp/care-e7-pytest'
docker compose run --rm -e HF_HOME=/app/.cache/huggingface -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 care python .cache/e7_review/audit_part_e_gate.py /app/.cache/e7_commit_export_20261213
```

**451 passed in 20.44 s.** The guarded audit passed against that same export,
including raw/cleaned reference-time checks and unchanged data/model/generator/
notebook hashes. This confirms the committed deliverables do not depend on
untracked implementation files. The local audit scripts themselves remain
review aids, not additional graded deliverables.

### Deliverables and commits

| Sub-part  | Main reviewed paths                                                           | Commit                                                    |
| --------- | ----------------------------------------------------------------------------- | --------------------------------------------------------- |
| E1        | Tools, independent tool evidence helper, notebook 24 and tool tests           | `b451f1a`                                                 |
| E2        | Agent routing, basic session interface, notebook 25 and routing tests         | `f73eb4a`                                                 |
| E3        | Validation evidence, notebook 26 and refusal/order tests                      | `d939638`                                                 |
| E4        | Complete memory, notebook 27 and memory/integration tests                     | `067a661`                                                 |
| E5        | Exact scripted session, notebook 28 and transcript tests                      | `689ea4e`                                                 |
| E6        | Fresh-session scenarios, notebook 29 and scenario/boundary tests              | `782defc`                                                 |
| E7 / gate | Rationale/printer, notebook 30, report-output tests and this completed report | Recorded by the completion commit containing this section |

The E7 completion scope contains `src/agent_evaluation.py`,
`notebooks/30_e7_single_agent_rationale.ipynb`, `tests/test_agent_report_output.py`
and `docs/agent_report.md`. Earlier source/data/model implementations remain
unchanged. No push or publication was authorized.

### Limitations and next scope

All data is synthetic; refund-risk features include post-delivery information.
A risk flag means human review, not refund approval/rejection. P01 amounts are
synthetic eligibility calculations, not issued credits. The supplied policy and
conversation benchmarks are small. Similarity scores are not calibrated
confidence; a real source tag alone does not establish policy applicability.
Retained Part D's documented retrieval mistakes and narrow saved cutoff margin;
passing the prescribed Part E cases does not establish unseen-query accuracy.
The first-context-only mock can leave secondary mixed-intent answers out of text
while preserving their required tool calls and observations. Session memory is
process-local and resets when the process ends.

**Stopped after the completed Part E gate.** Part F has not started. The next
planned sub-part is F1's local FastAPI interface, requiring separate authorization.
No Part F implementation/test approval, API serving, deployment or publication is
implied by this completion. No pending Part E blocker remains.
