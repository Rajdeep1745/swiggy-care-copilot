# Part D — Policy retrieval and grounded answers

Compared section and fixed-size policy chunks using semantic and keyword retrieval. Evaluated answers and refusals with a deterministic mock grounded in the supplied handbook.

## D1 — Policy chunking

### Method

Implemented section and fixed-character chunkers in
[`src/policy_chunks.py`](../src/policy_chunks.py). The section chunker retains
each policy heading, ID and complete text, with exactly P01–P12 required. The fixed chunker slices the entire
handbook into consecutive 200-character chunks, including the final partial
chunk. Both retain half-open source offsets for later overlap evaluation.

Offsets refer to the UTF-8 handbook string after universal-newline reading.
The canonical handbook remains unchanged.

Recorded both chunk counts, the final chunk length and three verbatim boundary
examples below. Explained the specific information lost at each cut.

### Results

<!-- BEGIN D1 -->

Split the unchanged handbook into policy sections and complete 200-character slices.

| chunker   | chunks |
| --------- | ------ |
| section   | 12     |
| fixed_200 | 15     |

Preserved every character in the fixed slices; the final slice has 176 characters.

#### F002 — offsets [200, 400)

ends inside a word. Overlaps: P01, P02.

```text
 more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.

## P02 - Refund Timelines
Approved refunds go back to the original paym
```

Neighbour before: `'s 60 minutes or'`; after: `'ent method. Wal'`.

#### F003 — offsets [400, 600)

begins inside a word; ends inside a word. Overlaps: P02.

```text
ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was pl
```

Neighbour before: `'e original paym'`; after: `'aced.\n\n## P03 -'`.

#### F004 — offsets [600, 800)

begins inside a word. Overlaps: P02, P03.

```text
aced.

## P03 - Missing or Wrong Items
A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery
```

Neighbour before: `'he order was pl'`; after: `', whichever the'`.

Cutting words damages lexical cues and separates conditions from their outcomes. Fixed slices can mix adjacent policies, while section chunks retain each policy's full conditions. Used half-open source offsets to credit any nonempty overlap during the later fixed-chunk evaluation.

F002 cuts `payment` into `paym`/`ent` and mixes late-delivery and refund policies. F003 starts with the remaining `ent` fragment and splits `placed` into `pl`/`aced`, weakening the contrast between refund approval and order placement. F004 starts with `aced` and ends before the customer-preference clause, so the choice between refund and replacement is incomplete.
<!-- END D1 -->

## D2 — Embeddings and manual cosine

### Method

Implemented embedding and similarity functions in
[`src/policy_vectors.py`](../src/policy_vectors.py). Reuse Part C's cached CPU
`all-MiniLM-L6-v2` encoder and recorded revision. The encoder uses cached weights without fitting.

Embedded both original chunk sets with the shared cached CPU encoder. Recorded the actual 384-column shapes and compared manual dot-product/magnitude cosine with sklearn on 24 distinct policy-vector pairs. The implementation returns zero for a zero vector and rejects malformed inputs.

### Results

<!-- BEGIN D2 -->

Embedded both chunk sets offline with all-MiniLM-L6-v2, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`.

| chunker   | rows | columns |
| --------- | ---- | ------- |
| section   | 12   | 384     |
| fixed_200 | 15   | 384     |

Computed cosine as the dot product divided by the product of vector magnitudes, in float64. Scaling each vector before arithmetic avoids overflow and does not change the cosine. The cosine function returns zero if either vector is zero and rejects nonfinite or mismatched vectors.

| left | right | manual              | library             | absolute_difference    |
| ---- | ----- | ------------------- | ------------------- | ---------------------- |
| 0    | 1     | 0.45383991270799223 | 0.4538399127079925  | 2.7755575615628914e-16 |
| 0    | 2     | 0.471723704799675   | 0.4717237047996752  | 1.6653345369377348e-16 |
| 0    | 3     | 0.3271691251700823  | 0.32716912517008234 | 5.551115123125783e-17  |
| 0    | 4     | 0.5059104266357578  | 0.5059104266357581  | 3.3306690738754696e-16 |
| 0    | 5     | 0.42284679671867015 | 0.4228467967186703  | 1.6653345369377348e-16 |
| 0    | 6     | 0.32992403771901396 | 0.329924037719014   | 5.551115123125783e-17  |
| 0    | 7     | 0.3780257312391896  | 0.3780257312391898  | 2.220446049250313e-16  |
| 0    | 8     | 0.15133980303144923 | 0.15133980303144928 | 5.551115123125783e-17  |
| 0    | 9     | 0.09568215341672484 | 0.0956821534167249  | 5.551115123125783e-17  |
| 0    | 10    | 0.29941209407637676 | 0.2994120940763768  | 5.551115123125783e-17  |
| 0    | 11    | 0.34231987220653315 | 0.34231987220653337 | 2.220446049250313e-16  |
| 1    | 2     | 0.34644850074183925 | 0.3464485007418395  | 2.7755575615628914e-16 |
| 1    | 3     | 0.25257963518178717 | 0.2525796351817873  | 1.1102230246251565e-16 |
| 1    | 4     | 0.4823089566068171  | 0.4823089566068175  | 3.885780586188048e-16  |
| 1    | 5     | 0.1868336246857459  | 0.18683362468574605 | 1.3877787807814457e-16 |
| 1    | 6     | 0.33417443954215886 | 0.3341744395421589  | 5.551115123125783e-17  |
| 1    | 7     | 0.28081980776993815 | 0.28081980776993837 | 2.220446049250313e-16  |
| 1    | 8     | 0.05598295972982593 | 0.05598295972982596 | 3.469446951953614e-17  |
| 1    | 9     | 0.07222280568424606 | 0.0722228056842461  | 4.163336342344337e-17  |
| 1    | 10    | 0.20430673955225107 | 0.2043067395522511  | 2.7755575615628914e-17 |
| 1    | 11    | 0.376103819275642   | 0.37610381927564224 | 2.220446049250313e-16  |
| 2    | 3     | 0.5111608789737292  | 0.5111608789737295  | 3.3306690738754696e-16 |
| 2    | 4     | 0.5381948136291879  | 0.5381948136291881  | 2.220446049250313e-16  |
| 2    | 5     | 0.32719434600888153 | 0.32719434600888175 | 2.220446049250313e-16  |

Verified 24 distinct real embedding pairs. Maximum absolute difference: 3.8857805861880479e-16, below the 1e-6 tolerance. No fitting or downloads were performed.
<!-- END D2 -->

## D3 — Plain-file store and retrieval

### Method

Implemented store validation, JSON persistence and exhaustive retrieval in
[`src/rag.py`](../src/rag.py). The intended section-store path is
`data/processed/policy_store/sections.json`. Each entry retains its ID, original
text, source offsets and vector; metadata records the encoder revision,
dimension and source checksum.

Saved the section store and verified its JSON round trip. Recorded the demonstration query's actual top-three IDs, texts and scores below. Retrieval scores all chunks using the same pinned encoder and manual cosine, sorts by descending score and breaks exact ties by ascending chunk ID.

### Results

<!-- BEGIN D3 -->

Persisted the twelve complete section chunks in `data/processed/policy_store/sections.json`. Each entry contains its ID, original text, source offsets and 384-vector. The metadata records revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` and source SHA-256 `263ecec27cb7bd22d93c26fba737dac04c95a214fea5acc87fb9fcc54029dc5e`.

Reloaded the same JSON data, with maximum vector difference 0. Retrieval scores every chunk manually and sorts by descending cosine, breaking exact ties by ascending ID. Retrieval rejects empty queries and nonpositive/noninteger k, and returns all available chunks when k exceeds the store size.

Example query: When does an approved card refund arrive?

| id  | score               | text                                                                                                                                                                                                                                                                                                            |
| --- | ------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| P02 | 0.6322176545453468  | ## P02 - Refund Timelines Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed.                            |
| P01 | 0.36718444473460715 | ## P01 - Late Delivery Compensation When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request. |
| P05 | 0.3540636731395969  | ## P05 - Failed Payments with Amount Deducted If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.                                      |

<!-- END D3 -->

## D4 — Retrieval experiments

### Method

Implemented evaluation in
[`src/rag_evaluation.py`](../src/rag_evaluation.py). Evaluated the twelve exact questions and labels supplied in the brief using semantic section retrieval, semantic fixed-chunk retrieval and the section-based keyword baseline.

The keyword baseline counts distinct query tokens present in a chunk after
lowercasing, ASCII word/number tokenization and English stop-word removal.
Exact score ties use ascending chunk IDs. A fixed chunk counts as correct only
when its source interval overlaps the expected policy section.

Recorded every expected policy, top-one result, top-three decision and fixed-chunk policy association. Recorded vocabulary gaps for keyword failures with semantic successes and likely causes for each semantic failure, identifying both the method and evaluated rank.

Exported the measured comparison explicitly to `data/processed/policy_retrieval_evaluation.json` for later review, without changing the canonical section store.

### Results

<!-- BEGIN D4 -->

Evaluated the exact twelve labelled questions with the same cached encoder revision. The keyword baseline counts distinct query words present in a section after ASCII word/number tokenization, lowercasing and scikit-learn English stop-word removal; it does not stem words. All methods break exact score ties by ascending chunk ID. Fixed chunks count as hits only through nonempty source-offset overlap.

| method           | questions | hit1_count | hit1_percent       | hit3_count | hit3_percent      |
| ---------------- | --------- | ---------- | ------------------ | ---------- | ----------------- |
| semantic_section | 12        | 10         | 83.33333333333333  | 11         | 91.66666666666667 |
| semantic_fixed   | 12        | 10         | 83.33333333333333  | 11         | 91.66666666666667 |
| keyword_section  | 12        | 5          | 41.666666666666664 | 8          | 66.66666666666667 |

| number | question                                                              | expected | semantic_section_top1 | semantic_section_policies | semantic_section_score | semantic_section_hit1 | semantic_section_hit3 | semantic_section_top3 | semantic_fixed_top1 | semantic_fixed_policies | semantic_fixed_score | semantic_fixed_hit1 | semantic_fixed_hit3 | semantic_fixed_top3      | keyword_section_top1 | keyword_section_policies | keyword_section_score | keyword_section_hit1 | keyword_section_hit3 | keyword_section_top3  |
| ------ | --------------------------------------------------------------------- | -------- | --------------------- | ------------------------- | ---------------------- | --------------------- | --------------------- | --------------------- | ------------------- | ----------------------- | -------------------- | ------------------- | ------------------- | ------------------------ | -------------------- | ------------------------ | --------------------- | -------------------- | -------------------- | --------------------- |
| 1      | My food reached after an hour, do I get anything for the wait?        | P01      | P04                   | P04                       | 0.44599865229899394    | False                 | True                  | ['P04', 'P01', 'P03'] | F005                | P03, P04                | 0.4104923838612227   | False               | True                | ['F005', 'F001', 'F009'] | P04                  | P04                      | 2                     | False                | True                 | ['P04', 'P01', 'P02'] |
| 2      | How long until the money is back in my bank account after cancelling? | P02      | P02                   | P02                       | 0.5339589542302237     | True                  | True                  | ['P02', 'P05', 'P07'] | F003                | P02                     | 0.48179962326070674  | True                | True                | ['F003', 'F007', 'F009'] | P05                  | P05                      | 1                     | False                | False                | ['P05', 'P09', 'P01'] |
| 3      | They forgot to include my raita                                       | P03      | P03                   | P03                       | 0.30798809490234424    | True                  | True                  | ['P03', 'P11', 'P08'] | F004                | P02, P03                | 0.27396565378630267  | True                | True                | ['F004', 'F013', 'F014'] | P01                  | P01                      | 0                     | False                | True                 | ['P01', 'P02', 'P03'] |
| 4      | The biryani was stone cold and soggy when it arrived                  | P04      | P04                   | P04                       | 0.276281770393399      | True                  | True                  | ['P04', 'P03', 'P05'] | F005                | P03, P04                | 0.24879781022589562  | True                | True                | ['F005', 'F003', 'F004'] | P04                  | P04                      | 1                     | True                 | True                 | ['P04', 'P01', 'P02'] |
| 5      | Amount debited from my UPI but the order did not go through           | P05      | P05                   | P05                       | 0.5190162813740128     | True                  | True                  | ['P05', 'P06', 'P07'] | F006                | P04, P05                | 0.47080841297942694  | True                | True                | ['F006', 'F007', 'F008'] | P02                  | P02                      | 2                     | False                | True                 | ['P02', 'P01', 'P05'] |
| 6      | Can I pay by cash for a 3000 rupee order?                             | P06      | P06                   | P06                       | 0.5506562784125881     | True                  | True                  | ['P06', 'P08', 'P05'] | F008                | P06, P07                | 0.49939532870452397  | True                | True                | ['F008', 'F001', 'F006'] | P01                  | P01                      | 1                     | False                | False                | ['P01', 'P02', 'P05'] |
| 7      | I changed my mind right after placing the order, any charge?          | P07      | P07                   | P07                       | 0.40878855144494786    | True                  | True                  | ['P07', 'P03', 'P08'] | F009                | P07                     | 0.4781360951691563   | True                | True                | ['F009', 'F006', 'F015'] | P07                  | P07                      | 3                     | True                 | True                 | ['P07', 'P01', 'P02'] |
| 8      | Can I use two coupons together?                                       | P08      | P08                   | P08                       | 0.42464951322232236    | True                  | True                  | ['P08', 'P06', 'P07'] | F010                | P07, P08                | 0.3795853570501389   | True                | True                | ['F010', 'F009', 'F008'] | P01                  | P01                      | 0                     | False                | False                | ['P01', 'P02', 'P03'] |
| 9      | I got a new SIM and need to update my registered number               | P09      | P09                   | P09                       | 0.49053785718875675    | True                  | True                  | ['P09', 'P10', 'P08'] | F011                | P08, P09                | 0.3646235598086765   | True                | True                | ['F011', 'F012', 'F013'] | P09                  | P09                      | 2                     | True                 | True                 | ['P09', 'P10', 'P01'] |
| 10     | The app freezes whenever I open the cart                              | P10      | P10                   | P10                       | 0.5306210685646404     | True                  | True                  | ['P10', 'P04', 'P06'] | F013                | P10, P11                | 0.41098728500368875  | True                | True                | ['F013', 'F012', 'F004'] | P10                  | P10                      | 1                     | True                 | True                 | ['P10', 'P01', 'P02'] |
| 11     | Do Gold members pay delivery fee on small orders?                     | P11      | P11                   | P11                       | 0.6622872499879853     | True                  | True                  | ['P11', 'P06', 'P01'] | F008                | P06, P07                | 0.4840383578548875   | False               | False               | ['F008', 'F001', 'F009'] | P11                  | P11                      | 4                     | True                 | True                 | ['P11', 'P06', 'P01'] |
| 12     | Nobody solved my issue for three days, who do I talk to?              | P12      | P03                   | P03                       | 0.332236418209423      | False                 | False                 | ['P03', 'P10', 'P05'] | F015                | P12                     | 0.3043691777897562   | True                | True                | ['F015', 'F013', 'F004'] | P02                  | P02                      | 1                     | False                | False                | ['P02', 'P11', 'P01'] |

| number | method           | rank | kind                          | explanation                                                                                                                         |
| ------ | ---------------- | ---- | ----------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| 1      | semantic_section | 1    | likely semantic failure cause | Shared care/order vocabulary or indirect wording favours P04 over P01; this is an interpretation, not a causal test.                |
| 1      | semantic_fixed   | 1    | likely semantic failure cause | A 200-character boundary loses policy context; topical overlap favours F005 over P01; this is an interpretation, not a causal test. |
| 2      | semantic_section | 1    | vocabulary gap                | bank account / cancelling versus original payment method and refund timelines                                                       |
| 2      | semantic_section | 3    | vocabulary gap                | bank account / cancelling versus original payment method and refund timelines                                                       |
| 2      | semantic_fixed   | 1    | vocabulary gap                | bank account / cancelling versus original payment method and refund timelines                                                       |
| 2      | semantic_fixed   | 3    | vocabulary gap                | bank account / cancelling versus original payment method and refund timelines                                                       |
| 3      | semantic_section | 1    | vocabulary gap                | forgot / raita versus missing item and replacement                                                                                  |
| 3      | semantic_fixed   | 1    | vocabulary gap                | forgot / raita versus missing item and replacement                                                                                  |
| 5      | semantic_section | 1    | vocabulary gap                | debited / did not go through versus deducted / not confirmed                                                                        |
| 5      | semantic_fixed   | 1    | vocabulary gap                | debited / did not go through versus deducted / not confirmed                                                                        |
| 6      | semantic_section | 1    | vocabulary gap                | rupee / pay by cash versus INR / Cash on Delivery                                                                                   |
| 6      | semantic_section | 3    | vocabulary gap                | rupee / pay by cash versus INR / Cash on Delivery                                                                                   |
| 6      | semantic_fixed   | 1    | vocabulary gap                | rupee / pay by cash versus INR / Cash on Delivery                                                                                   |
| 6      | semantic_fixed   | 3    | vocabulary gap                | rupee / pay by cash versus INR / Cash on Delivery                                                                                   |
| 8      | semantic_section | 1    | vocabulary gap                | two coupons together versus one promo code / not combinable                                                                         |
| 8      | semantic_section | 3    | vocabulary gap                | two coupons together versus one promo code / not combinable                                                                         |
| 8      | semantic_fixed   | 1    | vocabulary gap                | two coupons together versus one promo code / not combinable                                                                         |
| 8      | semantic_fixed   | 3    | vocabulary gap                | two coupons together versus one promo code / not combinable                                                                         |
| 11     | semantic_fixed   | 1    | likely semantic failure cause | A 200-character boundary loses policy context; topical overlap favours F008 over P11; this is an interpretation, not a causal test. |
| 11     | semantic_fixed   | 3    | likely semantic failure cause | A 200-character boundary loses policy context; topical overlap favours F008 over P11; this is an interpretation, not a causal test. |
| 12     | semantic_section | 1    | likely semantic failure cause | Shared care/order vocabulary or indirect wording favours P03 over P12; this is an interpretation, not a causal test.                |
| 12     | semantic_section | 3    | likely semantic failure cause | Shared care/order vocabulary or indirect wording favours P03 over P12; this is an interpretation, not a causal test.                |
| 12     | semantic_fixed   | 1    | vocabulary gap                | nobody solved / three days versus unresolved for 48 hours / escalation                                                              |
| 12     | semantic_fixed   | 3    | vocabulary gap                | nobody solved / three days versus unresolved for 48 hours / escalation                                                              |

The failure explanations are qualitative interpretations of vocabulary and chunk boundaries, not causal measurements.
<!-- END D4 -->

### Interpretation

Compared ranking quality on the same twelve labelled questions. Hit@1 credits
the first result; hit@3 credits any of the first three. Both semantic methods
achieved **10/12 (83.33%) at rank one** and **11/12 (91.67%) within three**.
Keyword matching achieved **5/12 (41.67%)** and **8/12 (66.67%)**, respectively.
Semantic retrieval therefore found five additional correct first results and
three additional correct top-three sets on this benchmark.

The vocabulary-gap examples explain the practical benefit. For question 8,
“two coupons together” matches the meaning of P08's “one promo code” rule.
The unstemmed keyword baseline has no retained token overlap, so every section
ties at zero and the ascending-ID rule returns P01 first. Semantic retrieval
places P08 first. Similar gaps include “forgot my raita” versus “missing item”
and “debited” versus “deducted”. No synonym rules were added to the rankings.

Equal aggregate scores do not mean identical errors. Both semantic methods put
the late-delivery question 1 behind a food-quality passage, although P01 appears
within three results. Whole sections also miss question 12's escalation policy
even within three; fixed chunk F015 retrieves P12 first for that question.
Conversely, whole sections retrieve Gold membership P11 first for question 11,
while fixed chunks miss it within three and rank the cash-on-delivery passage
F008 first.

The Gold policy illustrates a likely boundary effect: F013 ends with “free
delive”, while F014 begins with “ry on orders above 199 INR”. The heading and
eligibility threshold no longer form one coherent passage. That fragmentation
and competing payment/delivery vocabulary plausibly explain the fixed-chunk
miss, but no causal intervention was run. All failure explanations remain
qualitative interpretations of the observed rankings.

Overlap credit is the prescribed fixed-chunk scoring rule; it does not prove
that every credited chunk contains all conditions needed to answer a question.
These twelve supplied questions form a small benchmark, not an independent
estimate of performance on arbitrary future messages. Kept the mandated section
store for grounded answers; this comparison does not change the primary
retrieval algorithm, introduce reranking or claim that retrieval is error-free.

## D5 — Grounded prompt and deterministic mock

### Method

Implemented `build_prompt`, `mock_llm` and the public answer entrypoint in
[`src/llm.py`](../src/llm.py), with the static template in
[`prompts/system_prompt.md`](../prompts/system_prompt.md).

Verified the five labelled sections: Goal, Context, Constraint, Format and Example. Retained grounded and refusal examples, JSON-escaped source-tagged context and the under-80-word answer contract. Checked repeatability, first-chunk-only extraction, exact insufficient-context refusal and `[MEMORY]` support. Example citations and history alone do not become evidence.

Recorded actual demonstration answers and all twelve policy word counts below. The public `answer(query)` route applies the saved refusal threshold.

Required refusal: `No policy found for this question.`

### Results

<!-- BEGIN D5 -->

Saved the static five-section prompt in `prompts/system_prompt.md`: Goal, Context, Constraint, Format and Example. It includes grounded and insufficient-context worked examples. JSON-escaped queries, history and each tagged chunk so embedded newlines cannot forge section boundaries. History alone is not evidence; grounded memory uses a first [MEMORY] chunk.

The deterministic mock parses only the framed Context and its explicit sufficiency marker. It copies the first chunk, removes only a policy heading, normalizes whitespace and ends with that source tag. It does not use examples, later chunks or a network service. All twelve complete policy bodies fit under 80 words. Long future memory chunks are limited at complete-sentence boundaries or refused if no sentence fits.

| case             | answer                                                                                                                                                                                                                             | words |
| ---------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----- |
| policy           | If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference. [P05] | 37    |
| first chunk only | If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference. [P05] | 37    |
| insufficient     | No policy found for this question.                                                                                                                                                                                                 | 6     |
| empty context    | No policy found for this question.                                                                                                                                                                                                 | 6     |
| memory           | My name is Asha. [MEMORY]                                                                                                                                                                                                          | 5     |

| policy | words |
| ------ | ----- |
| P01    | 50    |
| P02    | 45    |
| P03    | 33    |
| P04    | 39    |
| P05    | 37    |
| P06    | 31    |
| P07    | 43    |
| P08    | 27    |
| P09    | 34    |
| P10    | 34    |
| P11    | 32    |
| P12    | 37    |

Verified repeated outputs. The public answer function retrieves context and applies one saved score threshold; it requires D6 calibration rather than silently choosing an unmeasured default. This mock extracts grounded text; it does not perform open-ended reasoning or guarantee that retrieval selected the applicable policy.
<!-- END D5 -->

### Interpretation

Built a structured prompt containing the question, explicitly tagged context,
constraints, output format and two examples. The mock is a deterministic Python
extractor: it copies the first supplied context chunk, removes a policy heading,
normalizes whitespace and appends that chunk's source tag.

The policy and first-chunk-only demonstrations both returned the same complete
**37-word P05 answer**. Adding the second P02 chunk did not change it. The
insufficient and empty-context demonstrations both returned exactly
`No policy found for this question.` The memory demonstration returned
`My name is Asha. [MEMORY]`, checking the source-tag contract needed by later
memory integration without claiming that Part E's memory engine has run.

All twelve complete policy answers use **27–50 words including their citation**.
The copied conditions remain intact, including P01's compensation boundaries
and P05's reversal/contact-care conditions. JSON-escaped data and fixed prompt
boundaries keep query/history text from creating new Context sections, while
example citations remain outside retrieved evidence.

These demonstrations explicitly provide the context-sufficiency marker.
Automatic acceptance or refusal based on a measured retrieval-score threshold
remains D6 work. A correctly copied citation identifies the supplied source;
it does not establish that retrieval chose the applicable policy. D4's observed
ranking failures therefore remain relevant to the later answer evaluation.

## D6 — Threshold selection and hallucination check

### Method

Implemented calibration and answer evaluation in
[`src/rag_refusal.py`](../src/rag_refusal.py). Measured the exact twelve in-scope and three unrelated questions from the brief, then applied one top-one cosine threshold uniformly without query-specific exceptions or ranking changes.

Recorded all fifteen questions, expected policies or refusal, top-one IDs, scores and actual answers below. Selected MIN_SCORE from the measured supplied unrelated-query scores. This evaluation-set selection does not establish generalization to unseen questions.

Exported the threshold explicitly to `data/processed/policy_store/refusal_threshold.json`, bound it to the complete section-store fingerprint, and verified all fifteen public `answer(query)` outputs.

### Results

<!-- BEGIN D6 -->

Selected MIN_SCORE = 0.13807457257385106, the next representable float64 above the largest supplied unrelated score (0.13807457257385103). Applied top1 >= MIN_SCORE uniformly; no query-specific exception, filtering or ranking change is applied.

| query                                                                 | top1_id | top1_score          | min_score           | sufficient | answer                                                                                                                                                                                                                                                           | expected | refused | correct_citation |
| --------------------------------------------------------------------- | ------- | ------------------- | ------------------- | ---------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------- | ------- | ---------------- |
| My food reached after an hour, do I get anything for the wait?        | P04     | 0.44599865229899394 | 0.13807457257385106 | True       | Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04]                          | P01      | False   | False            |
| How long until the money is back in my bank account after cancelling? | P02     | 0.5339589542302237  | 0.13807457257385106 | True       | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | P02      | False   | True             |
| They forgot to include my raita                                       | P03     | 0.30798793239046024 | 0.13807457257385106 | True       | A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03]                                                         | P03      | False   | True             |
| The biryani was stone cold and soggy when it arrived                  | P04     | 0.2762818549138604  | 0.13807457257385106 | True       | Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04]                          | P04      | False   | True             |
| Amount debited from my UPI but the order did not go through           | P05     | 0.5190162813740128  | 0.13807457257385106 | True       | If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference. [P05]                               | P05      | False   | True             |
| Can I pay by cash for a 3000 rupee order?                             | P06     | 0.5506561985697648  | 0.13807457257385106 | True       | Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]                                                                              | P06      | False   | True             |
| I changed my mind right after placing the order, any charge?          | P07     | 0.4087883646588761  | 0.13807457257385106 | True       | An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]                   | P07      | False   | True             |
| Can I use two coupons together?                                       | P08     | 0.424649537969195   | 0.13807457257385106 | True       | Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]                                                                                 | P08      | False   | True             |
| I got a new SIM and need to update my registered number               | P09     | 0.4905378639306724  | 0.13807457257385106 | True       | The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]                    | P09      | False   | True             |
| The app freezes whenever I open the cart                              | P10     | 0.5306210724826683  | 0.13807457257385106 | True       | For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]                                                    | P10      | False   | True             |
| Do Gold members pay delivery fee on small orders?                     | P11     | 0.6622872161034158  | 0.13807457257385106 | True       | Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]                                                                               | P11      | False   | True             |
| Nobody solved my issue for three days, who do I talk to?              | P03     | 0.332236418209423   | 0.13807457257385106 | True       | A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03]                                                         | P12      | False   | False            |
| What is the capital of Australia?                                     | P11     | 0.02069255414775146 | 0.13807457257385106 | False      | No policy found for this question.                                                                                                                                                                                                                               | nan      | True    | False            |
| Recommend a good laptop under 60000 rupees                            | P10     | 0.13807457257385103 | 0.13807457257385106 | False      | No policy found for this question.                                                                                                                                                                                                                               | nan      | True    | False            |
| How do I invest in mutual funds?                                      | P02     | 0.04619127051737382 | 0.13807457257385106 | False      | No policy found for this question.                                                                                                                                                                                                                               | nan      | True    | False            |

| measure               | count |
| --------------------- | ----- |
| correct_policy_count  | 10    |
| correct_refusal_count | 3     |
| false_refusal_count   | 0     |
| wrong_policy_count    | 2     |

Obtained 10/12 correct policy citations and 3/3 exact unrelated refusals. Observed 0 in-scope false refusals and 2 non-refused wrong-policy answers. Saved the threshold with an exact section-store checksum and verified all fifteen public answer outputs. The threshold was selected on the supplied evaluation set, so these refusals do not establish performance on unseen unrelated questions. A similarity cutoff cannot guarantee applicability; the deterministic mock can still copy a wrongly retrieved policy with a truthful but inappropriate citation.
<!-- END D6 -->

### Interpretation

Retrieval produces a closest policy even for unrelated text. Used its top-one
cosine as an evidence-strength signal: scores at or above MIN_SCORE mark the
context sufficient; lower scores mark it insufficient and make the mock return
the exact refusal. The same saved cutoff is applied to every question.

The largest supplied unrelated score was **0.13807457257385103** for the
laptop recommendation question. Selected **MIN_SCORE = 0.13807457257385106**,
the next representable float64 above that value. This is approximately 0.138075,
but the stored full-precision value is used for comparisons. The lowest saved
in-scope score was **0.2762818549138604**, leaving all twelve in-scope
queries above the cutoff on this supplied set. Cosine is a similarity score,
not a calibrated probability.

Obtained **10/12 correct in-scope policy citations**, **3/3 exact unrelated-query
refusals**, **0 in-scope false refusals**, and **2 non-refused wrong-policy
answers**. For question 1, late delivery should cite P01 but retrieval selected
food quality P04. For question 12, escalation should cite P12 but retrieval
selected missing/wrong items P03. Both incorrect matches had scores above the
cutoff, so refusing weak matches does not repair those ranking errors.

The `correct_citation` field checks the expected policy ID on an in-scope
answer. It is **False on all three correctly refused unrelated questions**
because those rows have no expected policy ID. Their correctness is counted
separately in `correct_refusal_count`. In the saved printed table, `expected =
nan` is pandas' display of that missing/not-applicable policy label; it is not a
missing similarity score or an incorrect refusal. The exported calibration
represents those expected policy labels as JSON `null`.

Selected the threshold on these same supplied evaluation questions, so the
three successful refusals are not an independent generalization estimate. The
one-float margin above the largest unrelated score is also numerically narrow;
revalidate refusal behaviour after environment, encoder or policy-store changes.
A citation still identifies a real source even when that source is inapplicable
to the question. Retained both wrong-policy answers and the original cutoff;
no query-specific exception or favourable re-selection was introduced.

## D7 — RAG versus fine-tuning

### Method

Recorded an eight-line explanation of retrieval versus retraining: frequently changing handbook thresholds, editable local knowledge, store rebuilding and threshold recalibration, and citation traceability. Identified the trained Part C ticket classifier as the better fit for six fixed routing categories because it learns decision boundaries from labelled examples.

Reviewed the saved D4 comparison and D6 calibration against the current store. Preserved the distinction between source-grounded text and an applicable answer, including the two observed wrong-policy responses.

### Results

<!-- BEGIN D7 -->

Used retrieval because the handbook contains explicit, frequently changing rules rather than labels to learn.
If the 30-minute or 60-minute delay limits change, the approved source can be edited and its store rebuilt without retraining a model.
Kept knowledge in a local editable handbook and plain files so changes can be reviewed and versioned.
Retained policy IDs and original text so each answer can cite an inspectable source.
Changing policy embeddings invalidates the store-bound threshold and requires explicit recalibration.
Retrieval still needs evaluation because vocabulary gaps and fixed boundaries can select the wrong policy.
Preferred the trained Part C classifier for mapping varied ticket wording to the six fixed routing categories.
That classifier learns a decision boundary from labelled examples; retrieval is better suited to supplying current policy facts with citations.
<!-- END D7 -->
