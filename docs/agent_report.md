# Part E — Care agent with tools and memory

Combined order lookup, compensation, refund-risk scoring and policy retrieval in one deterministic agent. The following sections describe its rules, memory and measured conversation results.

## E1 — Tool results

### Method

Reused the cleaned order CSV, Part A/B shared inference and Part D retrieval. All tools are read-only. Order tools share an exact, case-sensitive `ORD[0-9]{6}` full-match check and return an `error` dictionary for malformed or missing IDs. Internal lookup calls are helpers, not separately traced tools.

| Tool                                 | Successful return keys                                                                                                            | Behaviour                                                                        |
| ------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- |
| `get_order_details(order_id)`        | `order_id`, `city`, `payment_mode`, `promised_eta_min`, `actual_delivery_min`, `delay_min`, `order_value_inr`, `membership_level` | Signed actual minus promised delay; no clipping                                  |
| `check_delay_compensation(order_id)` | `order_id`, `delay_min`, `compensation_inr`, `policy_id`                                                                          | P01: delay ≥60 gives INR 100; otherwise ≥30 gives INR 50; otherwise INR 0        |
| `predict_refund_risk(order_id)`      | `order_id`, `risk_probability`, `threshold`, `flag`                                                                               | Cached v2 inference; flag means probability ≥0.2                                 |
| `search_policy(query)`               | `results`, `min_score`, `sufficient`                                                                                              | Top three descending Part D entries, preserving IDs/text/scores; saved D6 cutoff |

Cached the cleaned order mapping and reused Part B's cached model/segment map. Use `clear_tool_cache()` after intentionally replacing cleaned orders and `clear_prediction_cache()` after intentionally replacing risk artifacts. Policy retrieval validates its source store and saved calibration. Missing or corrupt artifacts raise explicit configuration errors rather than fabricating an ID error or successful result. Empty policy queries return an error dictionary. No tool trains a model, issues a payment or approves/rejects a refund.

<!-- E1_RESULTS_START -->

### Results

Order `ORD000266` was 104 minutes late and qualified for INR 100 under P01. Its separate refund-risk score was `0.6597716212272644`, above the `0.2` human-review threshold.

```json
{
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
}
```

| delay_min | compensation_inr |
| --------- | ---------------- |
| -5        | 0                |
| 29        | 0                |
| 30        | 50               |
| 59        | 50               |
| 60        | 100              |

Malformed `ORD00026`, unknown `ORD999999` and `None` returned error dictionaries from all three order tools. The malformed-ID error required exactly six digits; the unknown-ID error stated that the order was not found.

The card-refund query retrieved:

| policy | cosine similarity  |
| ------ | ------------------ |
| P02    | 0.7221833825128503 |
| P01    | 0.3789564937158865 |
| P05    | 0.3723877040517075 |

The top score exceeded the saved cutoff `0.13807457257385106`. The eligibility calculation does not issue a payment.
<!-- E1_RESULTS_END -->

## E2 — Routing examples

### Method

Applied these rules in precedence order. Extracted candidates from raw text before cleaning, including malformed lengths, alphanumeric suffixes and lowercase ID-like tokens. Kept ordinary words such as `order` distinct from ID candidates. Validated every explicit candidate before any action tool. Ticket classification provides category/confidence for text containing cleaned words; it cannot override the explicit-ID rule. Empty or malformed messages bypass classification.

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

Detected policy topics through explicit topic patterns combined with a question marker/question wording or a saved six-class ticket category. Declarative app and account complaints therefore use policy retrieval. Fact/earlier-discussion rules take precedence over generic policy topics when no explicit ID is present. An unrelated remembered order does not force an ordinary policy question through order tools. Proactively scored risk on every found order, independently of P01.

Each trace entry contains `thought`, `action`, `action_input`, `observation`. The short `thought` states the deterministic routing rule. Logged each actual external tool invocation once, with dictionary inputs and actual returned data. `run_agent` returns `answer` and `trace`, plus JSON-serializable `perception` and `memory` metadata records the history view and recalled turns.

Used `build_prompt` and `mock_llm` for every successful response and unsupported policy refusal. Included exact tool observations in supporting Context and facts, recent history and recall in prompt history. The first order chunk contains the calculated order ID, signed delay, INR eligibility and P01 source text. The mock copies only the first chunk and limits responses to fewer than 80 words; supporting risk observations and additional retrieved policies remain inspectable in trace and context. For mixed intents or multiple IDs, this first-source constraint can leave secondary answers out of the text; it does not remove required tool calls. Direct controlled refusals handle invalid text and unknown orders.

<!-- E2_RESULTS_START -->

### Results

| message                                      | category       | confidence          | tools                                                            | answer                                                                                                                                                                                                                                                                                                                                                                                                                        |
| -------------------------------------------- | -------------- | ------------------- | ---------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| ORD000002 was fine, just checking the status | late_delivery  | 0.9537574648857117  | get_order_details, check_delay_compensation, predict_refund_risk | Order ORD000002 had a delay of 8 minutes. Calculated synthetic wallet credit eligibility: INR 0. This calculation does not issue a payment. When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request. [P01] |
| How long does a card refund take?            | refund_status  | 0.9906283020973206  | search_policy                                                    | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]                                                                                                                                                              |
| What is my name?                             | late_delivery  | 0.34954050183296204 | None                                                             | Recorded name: not supplied. Recorded order: not supplied. Recorded city: not supplied. [MEMORY]                                                                                                                                                                                                                                                                                                                              |
| Hello, my name is Mira from Jaipur.          | late_delivery  | 0.8483814001083374  | None                                                             | Recorded name: Mira. Recorded order: not supplied. Recorded city: Jaipur. [MEMORY]                                                                                                                                                                                                                                                                                                                                            |
| Explain lunar geology.                       | app_or_account | 0.41274020075798035 | None                                                             | No policy found for this question.                                                                                                                                                                                                                                                                                                                                                                                            |

Each query used a fresh session. A real order ID triggers lookup and compensation independently of the predicted category. Policy observations contain the three retrieved chunks; supporting prompt context is stored separately.
<!-- E2_RESULTS_END -->

## E3 — Validation

<!-- E3_RESULTS_START -->

### Results

| message                      | tools                                                            | answer                                                                                                                                                                                                                                                                                                                                                                                                                        | available history words |
| ---------------------------- | ---------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------- |
| "Where is ORD00026?"         | None                                                             | Please provide a nonempty message and an order ID in the format ORD followed by six digits.                                                                                                                                                                                                                                                                                                                                   | 0                       |
| ""                           | None                                                             | Please provide a nonempty message and an order ID in the format ORD followed by six digits.                                                                                                                                                                                                                                                                                                                                   | 0                       |
| " "                          | None                                                             | Please provide a nonempty message and an order ID in the format ORD followed by six digits.                                                                                                                                                                                                                                                                                                                                   | 0                       |
| "ORD999999 never reached me" | get_order_details                                                | Sorry, Order ORD999999 was not found. Please check the order ID.                                                                                                                                                                                                                                                                                                                                                              | 0                       |
| "Check (ORD000002)."         | get_order_details, check_delay_compensation, predict_refund_risk | Order ORD000002 had a delay of 8 minutes. Calculated synthetic wallet credit eligibility: INR 0. This calculation does not issue a payment. When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request. [P01] | 0                       |
| "ORD000002 and ORD00026"     | None                                                             | Please provide a nonempty message and an order ID in the format ORD followed by six digits.                                                                                                                                                                                                                                                                                                                                   | 0                       |
| "ORD0000027"                 | None                                                             | Please provide a nonempty message and an order ID in the format ORD followed by six digits.                                                                                                                                                                                                                                                                                                                                   | 0                       |
| "ORDABC123"                  | None                                                             | Please provide a nonempty message and an order ID in the format ORD followed by six digits.                                                                                                                                                                                                                                                                                                                                   | 0                       |
| "ord000002"                  | None                                                             | Please provide a nonempty message and an order ID in the format ORD followed by six digits.                                                                                                                                                                                                                                                                                                                                   | 0                       |
| "Where is ORD00026?"         | None                                                             | Please provide a nonempty message and an order ID in the format ORD followed by six digits.                                                                                                                                                                                                                                                                                                                                   | 77                      |

The final malformed-ID query followed a valid complaint about `ORD000266`. It still called no tools and preserved the remembered ID. Its 77-word history was an available view only; refusals did not use a prompt. The valid punctuated ID served as a positive control.
<!-- E3_RESULTS_END -->

## E4 — Memory example

### Method

Kept one process-local `Memory` object per session. `buffer` retains all user/AI messages in chronological order. `key_facts` retains supplied name, city and last valid mentioned ID without replacing missing facts with empty strings. The name parser stops before `from`, separating name and city in an introduction. Unknown but well-formed mentioned IDs can replace the last mentioned ID; a later lookup still validates existence. Malformed-ID turns never change key facts.

`history_for_prompt()` returns the newest contiguous suffix of whole messages within `MAX_CONTEXT_TOKENS=150`, counting whitespace-separated words. It stops at the first message that would exceed the limit. An oversized newest message gives an empty view, while all full messages, facts and vectors survive. This is a history-view budget, not a limit on total prompt size including tool/policy data.

Counted `history_words` on the actual prior-turn view passed into the prompt, before storing the current user/AI pair. `older_messages_omitted` compares that view with the full prior buffer. For direct refusals, labelled it as the available view because no prompt was used. Current query text reaches the prompt separately. Stored refused turns on completion; whitespace-only messages have no semantic vector because the shared encoder rejects empty input. User-turn numbers remain one-based across every recorded turn.

Embedded original nonempty user text with the shared cached 384-dimensional MiniLM revision recorded in Part C. `recall(query,k=2)` scores every earlier stored user vector with the existing manual cosine implementation, returning actual similarities with ties resolved by earlier turn number. Performed recall before storing the current query. Never deleted older vectors when shortening the prompt view, and never selected a prescribed turn number in production code. No database, network LLM, live care action or multi-agent architecture was introduced.

<!-- E4_RESULTS_START -->

### Results

#### Turn 1

Message: Hi, I am Leela from Kochi.

Answer: Hello. Recorded name: Leela. Recorded city: Kochi. [MEMORY]

Tools: None.

History: 0 words; older messages omitted: false.

Recalled turns: None.

#### Turn 2

Message: My order ORD000266 was late.

Answer: Order ORD000266 had a delay of 104 minutes. Calculated synthetic wallet credit eligibility: INR 100. This calculation does not issue a payment. When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request. [P01]

Tools: get_order_details, check_delay_compensation, predict_refund_risk.

History: 14 words; older messages omitted: false.

| recalled turn | original message           | cosine similarity  |
| ------------- | -------------------------- | ------------------ |
| 1             | Hi, I am Leela from Kochi. | 0.1686294263097241 |

#### Turn 3

Message: Will I get compensation?

Answer: Order ORD000266 had a delay of 104 minutes. Calculated synthetic wallet credit eligibility: INR 100. This calculation does not issue a payment. When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request. [P01]

Tools: get_order_details, check_delay_compensation, predict_refund_risk.

History: 91 words; older messages omitted: false.

| recalled turn | original message             | cosine similarity   |
| ------------- | ---------------------------- | ------------------- |
| 1             | Hi, I am Leela from Kochi.   | 0.09201736582950613 |
| 2             | My order ORD000266 was late. | 0.08015900523188796 |

#### Turn 4

Message: What is my name and which order was it?

Answer: Recorded name: Leela. Recorded order: ORD000266. Recorded city: Kochi. [MEMORY]

Tools: None.

History: 148 words; older messages omitted: true.

| recalled turn | original message             | cosine similarity   |
| ------------- | ---------------------------- | ------------------- |
| 2             | My order ORD000266 was late. | 0.47187195777841145 |
| 1             | Hi, I am Leela from Kochi.   | 0.2504186516319256  |

The session retained Leela, Kochi and `ORD000266`, all 8 messages and all 4 user vectors. Turn 4 omitted older messages from its 148-word view while answering from key facts.

A separate recall query, `Which order was late?`, returned:

| turn | text                                    | score              |
| ---- | --------------------------------------- | ------------------ |
| 2    | My order ORD000266 was late.            | 0.6986770396277133 |
| 4    | What is my name and which order was it? | 0.4782230039158466 |

An oversized 151-word newest message produced an empty prompt view. Adding `A recent reply.` produced a three-word view without deleting the oversized message. A new session had no inherited facts.
<!-- E4_RESULTS_END -->

## E5 — Twelve-turn conversation

<!-- E5_RESULTS_START -->

### Results

#### Turn 1

Message: Hi, I am Aarav from Pune.

Answer: Hello. Recorded name: Aarav. Recorded city: Pune. [MEMORY]

Tools: None.

History: 0 words; older messages omitted: false.

Recalled turns: None.

#### Turn 2

Message: My order ORD000266 was very late.

Answer: Order ORD000266 had a delay of 104 minutes. Calculated synthetic wallet credit eligibility: INR 100. This calculation does not issue a payment. When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request. [P01]

Tools: get_order_details, check_delay_compensation, predict_refund_risk.

History: 14 words; older messages omitted: false.

| recalled turn | original message          | cosine similarity  |
| ------------- | ------------------------- | ------------------ |
| 1             | Hi, I am Aarav from Pune. | 0.1523505583368502 |

#### Turn 3

Message: Will I get any compensation for it?

Answer: Order ORD000266 had a delay of 104 minutes. Calculated synthetic wallet credit eligibility: INR 100. This calculation does not issue a payment. When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request. [P01]

Tools: get_order_details, check_delay_compensation, predict_refund_risk.

History: 92 words; older messages omitted: false.

| recalled turn | original message                  | cosine similarity    |
| ------------- | --------------------------------- | -------------------- |
| 2             | My order ORD000266 was very late. | 0.1131613409901101   |
| 1             | Hi, I am Aarav from Pune.         | 0.045135776929809655 |

#### Turn 4

Message: Also what is the refund timeline for UPI?

Answer: Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]

Tools: search_policy.

History: 79 words; older messages omitted: true.

| recalled turn | original message                    | cosine similarity  |
| ------------- | ----------------------------------- | ------------------ |
| 2             | My order ORD000266 was very late.   | 0.2706967785682383 |
| 3             | Will I get any compensation for it? | 0.2177877387194072 |

#### Turn 5

Message: Can I use two promo codes next time?

Answer: Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]

Tools: search_policy.

History: 132 words; older messages omitted: true.

| recalled turn | original message                    | cosine similarity   |
| ------------- | ----------------------------------- | ------------------- |
| 2             | My order ORD000266 was very late.   | 0.23985996923037933 |
| 3             | Will I get any compensation for it? | 0.15326202699934338 |

#### Turn 6

Message: How do I change my registered mobile number?

Answer: The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]

Tools: search_policy.

History: 88 words; older messages omitted: true.

| recalled turn | original message                     | cosine similarity   |
| ------------- | ------------------------------------ | ------------------- |
| 5             | Can I use two promo codes next time? | 0.22029806289927892 |
| 2             | My order ORD000266 was very late.    | 0.13472767682334466 |

#### Turn 7

Message: Do Gold members get free delivery?

Answer: Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]

Tools: search_policy.

History: 130 words; older messages omitted: true.

| recalled turn | original message                    | cosine similarity   |
| ------------- | ----------------------------------- | ------------------- |
| 2             | My order ORD000266 was very late.   | 0.19211910785026345 |
| 3             | Will I get any compensation for it? | 0.1878726475856391  |

#### Turn 8

Message: The app freezes on the cart page.

Answer: For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]

Tools: search_policy.

History: 115 words; older messages omitted: true.

| recalled turn | original message                   | cosine similarity   |
| ------------- | ---------------------------------- | ------------------- |
| 2             | My order ORD000266 was very late.  | 0.1881715838965493  |
| 7             | Do Gold members get free delivery? | 0.12960515042135692 |

#### Turn 9

Message: What is the cancellation fee after the restaurant accepts?

Answer: An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]

Tools: search_policy.

History: 148 words; older messages omitted: true.

| recalled turn | original message                          | cosine similarity   |
| ------------- | ----------------------------------------- | ------------------- |
| 4             | Also what is the refund timeline for UPI? | 0.3241251606600883  |
| 7             | Do Gold members get free delivery?        | 0.30650819112304295 |

#### Turn 10

Message: Is Cash on Delivery allowed for a 2500 rupee order?

Answer: Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]

Tools: search_policy.

History: 131 words; older messages omitted: true.

| recalled turn | original message                                           | cosine similarity   |
| ------------- | ---------------------------------------------------------- | ------------------- |
| 7             | Do Gold members get free delivery?                         | 0.419972185342117   |
| 9             | What is the cancellation fee after the restaurant accepts? | 0.23025018050878326 |

#### Turn 11

Message: Remind me which order I complained about and what is my name?

Answer: Recorded name: Aarav. Recorded order: ORD000266. Recorded city: Pune. [MEMORY]

Tools: None.

History: 134 words; older messages omitted: true.

| recalled turn | original message                    | cosine similarity  |
| ------------- | ----------------------------------- | ------------------ |
| 2             | My order ORD000266 was very late.   | 0.4921572769044754 |
| 3             | Will I get any compensation for it? | 0.188000571483621  |

#### Turn 12

Message: What did I ask earlier about changing my number?

Answer: Recalled turn 6: How do I change my registered mobile number? [MEMORY]

Tools: None.

History: 149 words; older messages omitted: true.

| recalled turn | original message                                              | cosine similarity  |
| ------------- | ------------------------------------------------------------- | ------------------ |
| 6             | How do I change my registered mobile number?                  | 0.5552092335223526 |
| 11            | Remind me which order I complained about and what is my name? | 0.3058990264594898 |

Stored 24 messages and 12 user vectors. The largest history view contained 149 words; older messages were first omitted on turn 4.

Turn 3 used the retained order ID followed by fresh order tools; turn 11 used key facts; turn 12 used semantic recall of turn 6 at similarity `0.5552092335223526`. The original turn-6 question was absent from the turn-12 prompt history. All six scripted checks passed.
<!-- E5_RESULTS_END -->

## E6 — Independent scenarios

<!-- E6_RESULTS_START -->

### Results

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

All eight scenarios matched. The 30- and 29-minute rows verify the inclusive compensation boundary. Null calculation fields in the refusal rows mean no calculation was performed.

**Scenario 1 answer:** Order ORD000266 had a delay of 104 minutes. Calculated synthetic wallet credit eligibility: INR 100. This calculation does not issue a payment. When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request. [P01]

**Scenario 2 answer:** Order ORD000047 had a delay of 58 minutes. Calculated synthetic wallet credit eligibility: INR 50. This calculation does not issue a payment. When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request. [P01]

**Scenario 3 answer:** Order ORD000009 had a delay of 30 minutes. Calculated synthetic wallet credit eligibility: INR 50. This calculation does not issue a payment. When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request. [P01]

**Scenario 4 answer:** Order ORD000001 had a delay of 29 minutes. Calculated synthetic wallet credit eligibility: INR 0. This calculation does not issue a payment. When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request. [P01]

**Scenario 5 answer:** Order ORD000002 had a delay of 8 minutes. Calculated synthetic wallet credit eligibility: INR 0. This calculation does not issue a payment. When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request. [P01]

**Scenario 6 answer:** Sorry, Order ORD999999 was not found. Please check the order ID.

**Scenario 7 answer:** Please provide a nonempty message and an order ID in the format ORD followed by six digits.

**Scenario 8 answer:** Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]

Each scenario used a distinct new session with empty history and recall. Recorded 17 tool calls: three for each found order, one for the unknown-order lookup and one for policy search. The card-refund response stated 5–7 business days after approval.

A complete order trace illustrates the required four fields:

```json
[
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
]
```

<!-- E6_RESULTS_END -->

## E7 — Single-agent design

<!-- E7_RESULTS_START -->

### Results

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
<!-- E7_RESULTS_END -->

## Limitations

The data and credit rules are synthetic. Refund-risk features include post-delivery information; flags require human review. The agent does not approve refunds or issue payments. The supplied conversation and scenario sets are small, and their results do not establish accuracy on unseen requests. Similarity scores are not calibrated confidence. A valid citation can still identify an inapplicable policy. The first-context-only mock may omit secondary mixed-intent answers while retaining their tool calls. Session memory is process-local and resets after restart.
