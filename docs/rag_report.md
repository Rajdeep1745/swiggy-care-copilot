# Policy retrieval and grounded answers report

**Part D status: Complete — D1–D7 reviewed; completion gate PASS.**

Completed policy chunking, shared cached embeddings, manual cosine, plain-file retrieval, the prescribed retrieval comparison, grounded prompt/mock answers, single-threshold refusal evaluation and the retrieval-versus-training discussion. Reviewed all seven executed notebooks and verified their measured evidence without fitting or retraining models. Part E has not started.

## Completed sub-parts and notebook evidence

| Sub-part | Scope                                      | Completion status | Notebook                                                                        |
| -------- | ------------------------------------------ | ----------------- | ------------------------------------------------------------------------------- |
| D1       | Section and fixed-character chunking       | Complete          | [17 — Policy chunking](../notebooks/17_d1_policy_chunking.ipynb)                |
| D2       | Embeddings and manual cosine               | Complete          | [18 — Embeddings and cosine](../notebooks/18_d2_embeddings_and_cosine.ipynb)    |
| D3       | Plain-file store and top-k retrieval       | Complete          | [19 — Store and retrieval](../notebooks/19_d3_policy_store_and_retrieval.ipynb) |
| D4       | Semantic and keyword retrieval experiments | Complete          | [20 — Retrieval experiments](../notebooks/20_d4_retrieval_experiments.ipynb)    |
| D5       | Grounded prompt and deterministic mock     | Complete          | [21 — Prompt and mock](../notebooks/21_d5_grounded_prompt_and_mock.ipynb)       |
| D6       | Score threshold and refusal evaluation     | Complete          | [22 — Refusal calibration](../notebooks/22_d6_refusal_calibration.ipynb)        |
| D7       | Retrieval tradeoffs and final review       | Complete          | [23 — Tradeoffs and review](../notebooks/23_d7_rag_tradeoffs_and_review.ipynb)  |

### Evidence layout

Each sub-part retains preparation/method notes, its complete measured BEGIN/END report block and a completion review. All seven blocks now contain reviewed notebook output. The notebook report printers and their regression checks preserve source text inside fenced examples and fit these exact slots. Any later reviewed rerun can replace its matching block while retaining the surrounding method and review sections.

## D1 — Policy chunking

### Preparation and method

Prepared section and fixed-character chunkers in
[`src/policy_chunks.py`](../src/policy_chunks.py). The section chunker retains
each policy heading, ID and complete text, with exactly P01–P12 required. The fixed chunker slices the entire
handbook into consecutive 200-character chunks, including the final partial
chunk. Both retain half-open source offsets for later overlap evaluation.

Offsets refer to the UTF-8 handbook string after universal-newline reading.
The canonical handbook remains unchanged.

Recorded both chunk counts, the final chunk length and three verbatim boundary
examples below. Retained the count table, source-offset table and count graph
in the executed notebook. Explained the specific information lost at each cut.

### Notebook results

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

### Completion review

**Gate: PASS — D1.**

| Criterion ID | Requirement                                               | Verified evidence                                                                                             | Status | Action needed |
| ------------ | --------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- | ------ | ------------- |
| D1.1         | Exactly twelve complete policy chunks with IDs            | P01–P12; original text matches source intervals                                                               | PASS   | None          |
| D1.2         | Consecutive 200-character chunks, including final partial | 2,976 source characters; 15 chunks; final length 176; exact full-text reconstruction                          | PASS   | None          |
| D1.3         | Three real boundary examples and meaning analysis         | F002 [200, 400), F003 [400, 600), F004 [600, 800); pasted text, neighbours and overlaps independently matched | PASS   | None          |
| D1.4         | Saved notebook evidence and graph                         | Four executed action cells, no saved errors; inspected 12-versus-15 count graph and recorded tables           | PASS   | None          |
| D1.5         | Focused input, offset and chunking checks                 | Existing `tests/test_policy_chunks.py`: 11 passed in 1.43 s                                                   | PASS   | None          |

Ran `docker compose run --rm care python -m pytest -q tests/test_policy_chunks.py`:
**11 passed in 1.43 s**. Ran the read-only evidence audit with
`docker compose run --rm -e PYTHONPATH=/app care python .cache/audit_d1_completion.py`.
The temporary audit aid is ignored; the reusable notebook, chunking functions
and focused tests provide the tracked verification route.

Matched the pasted counts and all three original example texts, offsets,
neighbours and policy associations against the unchanged handbook. Inspected
the saved graph. Hashes of all data, models and the generator remained unchanged.
No fitting or notebook action cell was executed during verification.

Preserved the manual notebook's execution counts, outputs and metadata. Updated
only report-printing presentation and boundary explanations in its source;
the saved historical printout predates those presentation changes. The report
retains the measured values and original chunk text. D1 was committed as `21ab42a`.

Also ran
`docker compose run --rm care python -m pytest -q tests/test_policy_chunks.py tests/test_policy_report_output.py`:
**25 passed in 1.40 s**. The fourteen presentation checks exercise all seven
isolated report printers, verify complete-block replacement in this document,
preserve handbook headings inside fenced examples and reject extra final-cell
prints. No notebook action cells or later sub-part experiments were run.

**D1 commit:** `21ab42a`. D2 completion evidence is recorded below.

## D2 — Embeddings and manual cosine

### Preparation and method

Prepared embedding and similarity functions in
[`src/policy_vectors.py`](../src/policy_vectors.py). Reuse Part C's cached CPU
`all-MiniLM-L6-v2` encoder and recorded revision. No fitting or download is
required by the prepared notebook.

Embedded both original chunk sets with the shared cached CPU encoder. Recorded the actual 384-column shapes and compared manual dot-product/magnitude cosine with sklearn on 24 distinct policy-vector pairs. Retained the complete numerical table below and the difference graph in the executed notebook. The implementation returns zero for a zero vector and rejects malformed inputs.

### Notebook results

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

### Completion review

**Gate: PASS — D2.**

| Criterion ID | Requirement                                                           | Verified evidence                                                                                              | Status | Action needed |
| ------------ | --------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- | ------ | ------------- |
| D2.1         | Shared cached MiniLM and 384 columns for both chunkers                | Section matrix 12 × 384; fixed matrix 15 × 384; Part C revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`     | PASS   | None          |
| D2.2         | Manual dot-product/magnitude cosine and defined zero-vector behaviour | Float64 NumPy arithmetic; zero-vector result 0; invalid vectors rejected; no sklearn call inside manual cosine | PASS   | None          |
| D2.3         | At least 20 real pairs within 1e-6, with maximum reported             | 24 distinct pairs; recorded maximum 3.8857805861880479e-16; offline Docker maximum 4.4408920985006262e-16      | PASS   | None          |
| D2.4         | Complete measured table and notebook graph                            | All 24 pasted rows match saved outputs; four executed action cells, no saved errors; graph inspected           | PASS   | None          |
| D2.5         | Focused arithmetic and encoder-contract verification                  | D1/D2 suite: 19 passed in 5.49 s; D2 contributes 8 checks                                                      | PASS   | None          |

Ran
`docker compose run --rm care python -m pytest -q tests/test_policy_chunks.py tests/test_policy_vectors.py`:
**19 passed in 5.49 s**. Checked zero and antiparallel vectors, large finite
inputs, nonfinite/mismatched inputs, original-text encoder calls, revision
forwarding and distinct-pair comparison counts without fitting a model.

Ran the read-only offline evidence audit:

```powershell
docker compose run --rm -e PYTHONPATH=/app -e HF_HOME=/app/.cache/huggingface -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 care python .cache/audit_d2_completion.py
```

The temporary audit aid is ignored; reusable verification remains in
`src/policy_vectors.py`, the executed D2 notebook and its focused tests.
Matched both embedding-shape rows, every index and numeric value in the 24-row
pasted table, its maximum-difference arithmetic and the saved encoder revision
against the notebook outputs. Inspected the saved difference graph.

Re-encoded the unchanged policy chunks using only the cached CPU MiniLM revision.
Both embedding shapes reproduced. The maximum saved-versus-offline cosine-score
difference was **1.9148518370926126e-07**, within 1e-6.
The regenerated manual-versus-sklearn maximum was
**4.4408920985006262e-16**. These cross-environment floating-point
differences are recorded separately; the original measured table and its
**3.8857805861880479e-16** maximum remain unchanged.

Guarded fitting, backward passes, optimizer steps and network connections during
the audit. Verified encoder reuse and the resolved revision. Preserved every
data/model/generator hash and the D2 notebook's original bytes, outputs,
execution counts and metadata. No training, download, notebook action-cell
execution or policy-store export occurred during verification.

**D2 commit:** `0c9dfaa`. D3 completion evidence is recorded below.

## D3 — Plain-file store and retrieval

### Preparation and method

Prepared store validation, JSON persistence and exhaustive retrieval in
[`src/rag.py`](../src/rag.py). The intended section-store path is
`data/processed/policy_store/sections.json`. Each entry retains its ID, original
text, source offsets and vector; metadata records the encoder revision,
dimension and source checksum.

Exported the section store explicitly in the D3 notebook and verified its JSON round trip. Recorded the demonstration query's actual top-three IDs, texts and scores below. Retained the result table and graph in the executed notebook. Retrieval scores all chunks using the same pinned encoder and manual cosine, sorts by descending score and breaks exact ties by ascending chunk ID.

### Notebook results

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

### Completion review

**Gate: PASS — D3.**

| Criterion ID | Requirement                                                       | Verified evidence                                                                                                         | Status | Action needed |
| ------------ | ----------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- | ------ | ------------- |
| D3.1         | Persist every section ID, original text and vector as plain files | `data/processed/policy_store/sections.json`: P01–P12, source offsets and a finite nonzero 12 × 384 matrix                 | PASS   | None          |
| D3.2         | Record source and encoder provenance; verify round trip           | Source checksum and Part C revision matched; exact JSON reload; maximum vector difference 0                               | PASS   | None          |
| D3.3         | Same-model query embedding and exhaustive manual scoring          | All twelve scores checked; top-three IDs P02 → P01 → P05 reproduced; manual-versus-sklearn maximum 1.3877787807814457e-16 | PASS   | None          |
| D3.4         | Descending order, stable ties and clear input behaviour           | Ascending-ID ties; empty/blank query and invalid k rejected; k above store size returns all twelve                        | PASS   | None          |
| D3.5         | Actual notebook evidence and focused checks                       | Four executed action cells, no saved errors; pasted result table and saved graph reviewed; 31 D1–D3 tests passed          | PASS   | None          |

Ran
`docker compose run --rm care python -m pytest -q tests/test_policy_chunks.py tests/test_policy_vectors.py tests/test_policy_store.py`:
**31 passed in 3.21 s**, including twelve D3 checks. Covered plain-file round
trips, overwrite rejection, exact query/revision forwarding, result ordering,
ties, invalid input and corrupt store metadata, source offsets and vectors.

Ran the read-only offline evidence audit:

```powershell
docker compose run --rm -e PYTHONPATH=/app -e HF_HOME=/app/.cache/huggingface -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 care python .cache/audit_d3_completion.py
```

The temporary audit aid is ignored; reusable verification remains in `src/rag.py`,
the executed D3 notebook and `tests/test_policy_store.py`. Verified each stored
ID, complete text and source interval against the canonical handbook; checked
all 384 values per policy for finiteness and a nonzero vector. Confirmed revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41` and source SHA-256
`263ecec27cb7bd22d93c26fba737dac04c95a214fea5acc87fb9fcc54029dc5e`. The exported store's byte SHA-256 is
`cd929f3d6c77abbec91d52ef7773a9023678fabf96e343aa8d960cdd318ba0b8`.

Saved and reloaded the real store in a temporary directory with exact equality
and maximum vector difference **0**. Confirmed overwrite rejection without
changing the canonical export. Matched all three pasted IDs, original texts and
scores to the saved notebook output and inspected the top-three score graph.

Offline CPU inference reproduced the P02 → P01 → P05 ranking. The maximum
saved-versus-offline score difference was **1.073524218964117e-07**.
All twelve manual scores agreed with sklearn within
**1.3877787807814457e-16**. Re-encoded policy vectors differed from the
saved export by at most **1.5646219253540039e-07**. These small
cross-environment floating-point differences are below 1e-6; the original store
and measured notebook/report scores remain unchanged.

Guarded fitting, backward passes, optimizer steps and network connections during
verification. Preserved all data/model/generator hashes and the D3 notebook's
original bytes, execution counts, outputs and metadata. No training, download,
notebook action-cell execution or canonical artifact replacement occurred.

**D3 commit:** `3f9c6ca`. D4 completion evidence is recorded below.

## D4 — Retrieval experiments

### Preparation and method

Prepared evaluation in
[`src/rag_evaluation.py`](../src/rag_evaluation.py). Evaluated the twelve exact questions and labels supplied in the brief using semantic section retrieval, semantic fixed-chunk retrieval and the section-based keyword baseline.

The keyword baseline counts distinct query tokens present in a chunk after
lowercasing, ASCII word/number tokenization and English stop-word removal.
Exact score ties use ascending chunk IDs. A fixed chunk counts as correct only
when its source interval overlaps the expected policy section.

Recorded every expected policy, top-one result, top-three decision and fixed-chunk policy association. Retained all measured numerical tables below and the comparison graph in the executed notebook. Recorded vocabulary gaps for keyword failures with semantic successes and likely causes for each semantic failure, identifying both the method and evaluated rank.

Exported the measured comparison explicitly to `data/processed/policy_retrieval_evaluation.json` for later review, without changing the canonical section store.

### Notebook results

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

Retained the full per-question decisions and the comparison graph in this notebook. The failure explanations are qualitative interpretations of vocabulary and chunk boundaries, not causal measurements.
<!-- END D4 -->

### Interpretation of the measured comparison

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

### Completion review

**Gate: PASS — D4.**

| Criterion ID | Requirement                                                               | Verified evidence                                                                                                  | Status | Action needed |
| ------------ | ------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ | ------ | ------------- |
| D4.1         | All twelve exact questions and policy labels from Appendix A              | Extracted question/label pairs match the code, export, notebook and pasted rows                                    | PASS   | None          |
| D4.2         | Both semantic chunkers plus a documented keyword baseline                 | Same cached revision; unique lowercase non-stopword token overlap; stable ascending-ID ties                        | PASS   | None          |
| D4.3         | Correct hit@1/hit@3 counts and percentages, including fixed overlap       | Independently reproduced 10/11 semantic section hits, 10/11 semantic fixed hits and 5/8 keyword hits out of 12     | PASS   | None          |
| D4.4         | Complete per-question top-one results and measured graph                  | Twelve rows with all three methods, policy associations and top-three decisions; saved graph inspected             | PASS   | None          |
| D4.5         | Explain every keyword failure/semantic success and every semantic failure | All 18 vocabulary-gap method/rank records and 6 semantic-failure method/rank records accounted for                 | PASS   | None          |
| D4.6         | Focused verification and saved evidence                                   | Four executed action cells, no saved errors; 33 D1–D4 tests passed; measured JSON export matches the pasted tables | PASS   | None          |

Ran
`docker compose run --rm care python -m pytest -q tests/test_policy_chunks.py tests/test_policy_vectors.py tests/test_policy_store.py tests/test_policy_retrieval_evaluation.py`:
**33 passed in 3.07 s**, including two D4 tests covering keyword token counts,
tie-breaking, exact question forwarding, full evaluation arithmetic and fixed
chunk overlap decisions with non-trained vector stand-ins.

Ran the read-only offline evidence audit:

```powershell
docker compose run --rm -e PYTHONPATH=/app -e HF_HOME=/app/.cache/huggingface -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 care python .cache/audit_d4_completion.py
```

The temporary audit aid is ignored. Reusable evaluation remains in
`src/rag_evaluation.py`, the executed D4 notebook and its focused tests.
Matched all three pasted tables to both saved notebook output and the JSON
export. Checked exact queries against Appendix A, then independently recomputed
rankings with sklearn cosine, keyword counts with explicit token sets, and hit
credit from source intervals. Checked the completeness of every required
vocabulary-gap and failure explanation. The graph agrees with the numerical table.

Offline CPU inference reproduced every top-one and top-three ID, policy
association, hit decision and summary count. The maximum saved-versus-offline
top-one score difference was **1.9357425279364904e-07**, below 1e-6.
Preserved the original measured values and export; recorded the small
cross-environment floating-point difference separately. The export's byte
SHA-256 is `2617ac37fea684511627ad001b8126ee22327b0791cc033751f00d4c9f0fecb3` for the local Windows CRLF export. The LF-normalized Git copy has SHA-256 `f027c715f98320cc5e1d5964e2201e29deb7f77672fd26b04e9844e29871a774`; only line endings differ, with identical parsed measurements.

Guarded fitting, backward passes, optimizer steps and network connections during
verification. Preserved all data/model/generator hashes and the D4 notebook's
original bytes, execution counts, outputs and metadata. No training, download,
notebook action-cell execution, source edit or canonical artifact replacement
occurred during the audit.

**D4 commit:** `bf9463c`. D5 completion evidence is recorded below.

## D5 — Grounded prompt and deterministic mock

### Preparation and method

Prepared `build_prompt`, `mock_llm` and the public answer entrypoint in
[`src/llm.py`](../src/llm.py), with the static template in
[`prompts/system_prompt.md`](../prompts/system_prompt.md).

Verified the five labelled sections: Goal, Context, Constraint, Format and Example. Retained grounded and refusal examples, JSON-escaped source-tagged context and the under-80-word answer contract. Checked repeatability, first-chunk-only extraction, exact insufficient-context refusal and `[MEMORY]` support. Example citations and history alone do not become evidence.

Recorded actual demonstration answers and all twelve policy word counts below. Preserved complete policy bodies and retained the word-count graph in the executed notebook. The public `answer(query)` route requires D6's measured threshold; D5 supplies context directly without inventing a cutoff.

Required refusal: `No policy found for this question.`

### Notebook results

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

### Interpretation of the demonstrations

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

### Completion review

**Gate: PASS — D5 prompt/mock contract and answer-entrypoint preparation.**
At D5 review, end-to-end score-based sufficiency and refusal evaluation were reserved for D6; those results are now recorded below.

| Criterion ID | Requirement                                                | Verified evidence                                                                                                           | Status | Action needed         |
| ------------ | ---------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- | ------ | --------------------- |
| D5.1         | Persist five prompt sections and two worked examples       | Goal, Context, Constraint, Format, Example; grounded and refusal examples in the static template                            | PASS   | None                  |
| D5.2         | Source-tagged, unambiguous context framing                 | JSON-escaped queries/history/chunks; P01–P12 and MEMORY validation; forged headings remain data                             | PASS   | None                  |
| D5.3         | Deterministic first-chunk-only mock and exact refusal      | All five saved demonstrations reproduced; later chunks, history-only input and examples cannot replace first-chunk evidence | PASS   | None                  |
| D5.4         | Answers under 80 words without losing canonical conditions | All twelve complete policy bodies reproduced with citations; minimum 27 words, maximum 50; graph inspected                  | PASS   | None                  |
| D5.5         | Prepare the answer route without an invented score cutoff  | Explicit missing-D6-calibration error; saved threshold binds to the complete store fingerprint; no D6 import dependency     | PASS   | Completed in D6 below |
| D5.6         | Saved notebook evidence and focused verification           | Four executed action cells, no saved errors; pasted tables match; 45 D1–D5 tests and 3 stand-in compatibility tests passed  | PASS   | None                  |

Ran
`docker compose run --rm care python -m pytest -q tests/test_policy_chunks.py tests/test_policy_vectors.py tests/test_policy_store.py tests/test_policy_retrieval_evaluation.py tests/test_policy_prompt.py`:
**45 passed in 4.42 s**, including twelve D5 checks after the standalone-loader
regression was added. Also ran
`docker compose run --rm care python -m pytest -q tests/test_policy_refusal.py`:
**3 passed in 3.60 s**, using stand-ins to check compatibility only. That run
does not constitute a D6 calibration experiment or completion review.

Ran the direct, read-only evidence audit:

```powershell
docker compose run --rm -e PYTHONPATH=/app -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 care python .cache/audit_d5_completion.py
```

The temporary audit aid is ignored. Reusable verification remains in
`tests/test_policy_prompt.py`, the executed D5 notebook and the public functions.
Matched every demonstration answer, word count and policy-length row to the
pasted report and saved notebook output. Verified all five prompt sections,
two worked examples, repeated outputs, policy/memory citations, exact refusals,
first-chunk isolation and original complete policy bodies. Inspected the saved
word-count graph.

An isolated export of the staged files, containing neither `src/rag_refusal.py`
nor a threshold artifact, also passed **45 tests in 3.15 s**. This verifies
that the D5 commit works independently of the locally prepared D6 files.

### Standalone dependency correction

During review, found that the threshold loader imported the complete-store
checksum helper from the future D6 module. Moved that unchanged helper to
`src/rag.py`, then reused it from `src/llm.py` and the locally prepared D6 code.
The public helper remains importable from the D6 module through its shared
import; the hashing algorithm and stored vectors are unchanged. The complete
store fingerprint reproduced as `c56fee1d126fa7f03f542488cbfcaca7249d72143c1e66e20e8da57ea15329aa`.

Added a focused regression with the D6 import explicitly blocked. Checked both
the loader and public answer entrypoint's clear missing-calibration error,
temporary fixture loading, and stale-fingerprint rejection. The temporary
fixture cutoff is test data, not an experimental MIN_SCORE. No actual
calibration or canonical threshold artifact was created during D5 verification;
the D6 completion and export are recorded below.

During the evidence audit, blocked embedding, retrieval and network calls and
the D6 module import. All direct prompt/mock checks still passed. Preserved
every data/model/generator hash, static prompt bytes and the D5 notebook's
original bytes, execution counts, outputs and metadata. No fitting, training,
download, notebook action-cell execution or canonical artifact replacement
occurred during verification. The helper correction did not change any saved
demonstration answer.

**D5 commit:** `5dc41cd`. D6 completion evidence is recorded below.

## D6 — Threshold selection and hallucination check

### Preparation and method

Prepared calibration and answer evaluation in
[`src/rag_refusal.py`](../src/rag_refusal.py). Measured the exact twelve in-scope and three unrelated questions from the brief, then applied one top-one cosine threshold uniformly without query-specific exceptions or ranking changes.

Recorded all fifteen questions, expected policies or refusal, top-one IDs, scores and actual answers below. Selected MIN_SCORE from the measured supplied unrelated-query scores. This evaluation-set selection does not establish generalization to unseen questions.

Exported the threshold explicitly to `data/processed/policy_store/refusal_threshold.json`, bound it to the complete section-store fingerprint, and verified all fifteen public `answer(query)` outputs. Retained the full score table and threshold graph in the executed notebook.

### Notebook results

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

### Interpretation of the measured threshold and outcomes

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

### Completion review

**Gate: PASS — D6 required evaluation contract.** The two wrong-policy answers
remain disclosed limitations, not successful in-scope answers.

| Criterion ID | Requirement                                                 | Verified evidence                                                                                                                    | Status | Action needed |
| ------------ | ----------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ | ------ | ------------- |
| D6.1         | Exact twelve in-scope and three unrelated questions         | Code, saved calibration, notebook and pasted table match all fifteen Appendix A queries and labels                                   | PASS   | None          |
| D6.2         | Single evidence-selected threshold applied uniformly        | MIN_SCORE 0.13807457257385106; next float64 above maximum supplied unrelated score; unchanged cutoff on all fifteen public answers   | PASS   | None          |
| D6.3         | Report every top-one score and all outcome counts           | 10 correct policy citations, 3 exact unrelated refusals, 0 in-scope false refusals, 2 wrong-policy answers                           | PASS   | None          |
| D6.4         | Verify the canonical answer route and deterministic outputs | All fifteen public outputs reproduce the saved answers with the original threshold; repeated calls agree; all answers under 80 words | PASS   | None          |
| D6.5         | Persist and bind calibration to the actual section store    | Exact JSON round trip; shared store fingerprint matched; overwrite and stale-store guards checked                                    | PASS   | None          |
| D6.6         | Complete notebook evidence and non-training checks          | Four executed action cells, no saved errors; graph inspected; 48 D1–D6 tests passed                                                  | PASS   | None          |

Ran
`docker compose run --rm care python -m pytest -q tests/test_policy_chunks.py tests/test_policy_vectors.py tests/test_policy_store.py tests/test_policy_retrieval_evaluation.py tests/test_policy_prompt.py tests/test_policy_refusal.py`:
**48 passed in 3.33 s**. The three D6 checks cover boundary-score overlap and
honest false-refusal counting, calibration export/reload and public answers with
stand-ins, stale-store rejection, overwrite protection and missing-calibration
errors without fitting real models.

An isolated export of the staged D1–D6 files also passed **48 tests in
3.07 s**, without the remaining D7 notebook or report-format tests.

Ran the read-only offline evidence audit:

```powershell
docker compose run --rm -e PYTHONPATH=/app -e HF_HOME=/app/.cache/huggingface -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 care python .cache/audit_d6_completion.py
```

The temporary audit aid is ignored. Reusable verification remains in
`src/rag_refusal.py`, the executed D6 notebook and its focused tests. Matched
both pasted tables to the saved notebook output, checked all fifteen exact
queries against Appendix A, verified every sufficiency/refusal/citation flag,
recomputed the outcome counts, and verified the one-float threshold arithmetic.
Inspected the score-and-threshold graph.

Applied the original saved **0.13807457257385106** cutoff during offline public
answer verification. Every one of the fifteen saved answers reproduced, and
repeated public calls agreed. The maximum saved-versus-offline score difference
was **8.8348753812805825e-08**, below 1e-6. Independently regenerating
calibration in Docker produced **0.13807448878219164** because of small
cross-environment floating-point differences. Recorded that check separately;
the original saved cutoff and measured notebook/report values were not replaced.

Verified the calibration's complete-store fingerprint
`c56fee1d126fa7f03f542488cbfcaca7249d72143c1e66e20e8da57ea15329aa`. Its exported file SHA-256 is
`2c7d0662e01140346efedc74e28d8cd1109458f1dc74d3cd2aec9d3e94604a19`. A temporary export/reload reproduced the
calibration exactly and rejected a second write to the same output path.

Guarded fitting, backward passes, optimizer steps and network connections during
verification. Preserved all data/model/generator hashes, the original threshold
artifact and the D6 notebook's bytes, execution counts, outputs and metadata.
No training, download, notebook action-cell execution or canonical artifact
replacement occurred during verification.

**D6 commit:** `28a399d`. D7 completion and the full Part D gate are recorded below.

## D7 — RAG versus fine-tuning

### Preparation and method

Recorded an eight-line explanation of retrieval versus retraining: frequently changing handbook thresholds, editable local knowledge, store rebuilding and threshold recalibration, and citation traceability. Identified the trained Part C ticket classifier as the better fit for six fixed routing categories because it learns decision boundaries from labelled examples.

Reviewed the saved D4 comparison and D6 calibration against the current store. Preserved the distinction between source-grounded text and an applicable answer, including the two observed wrong-policy responses.

### Notebook results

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

### Completion review

**Gate: PASS — D7.**

| Criterion ID | Requirement                                                              | Verified evidence                                                                                                                                            | Status | Action needed |
| ------------ | ------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------ | ------------- |
| D7.1         | Six to ten authored lines explaining retrieval for changing policies     | Eight pasted lines exactly match the saved final-cell output; 30/60-minute changes, local editing, rebuilding and citations are covered                      | PASS   | None          |
| D7.2         | Identify a project task better suited to a trained model and explain why | Part C ticket classification maps varied wording to six fixed categories using labelled examples                                                             | PASS   | None          |
| D7.3         | Review saved retrieval/refusal evidence against the current store        | D4 source checksum/revision and D6 full-store fingerprint agree; saved counts remain 10 citations, 3 correct refusals, 0 false refusals and 2 wrong policies | PASS   | None          |
| D7.4         | Preserve actual notebook execution and verify the complete report format | Three executed action cells, no saved errors; all fourteen report-printer regression checks pass within the full suite                                       | PASS   | None          |

Matched the eight-line report block verbatim with the saved D7 output and checked
the first action cell's recorded review counts against the current artifacts.
No new training experiment or model comparison was performed in D7. The
discussion explains the design choice; its first cell performs inference-only
consistency checks on the existing saved results.

Included `tests/test_policy_report_output.py` with this final integration review.
Its fourteen checks exercise all seven isolated report printers, validate
whole-block pasting into the document, preserve policy headings inside fenced
examples and reject extra final-cell printing. They do not execute notebooks.

The D7 notebook's bytes, execution counts, outputs and metadata remain unchanged.
Full-suite results, the complete acceptance audit and remaining limitations are
recorded in the Part D gate below.

## Part D completion gate

**Gate: PASS — Part D. D1–D7 and all five original acceptance criteria passed review.**
This gate verifies the assignment contracts and complete disclosure of measured
errors; it does not imply that every in-scope answer is correct.

| Criterion ID  | Required evidence                                                                                                               | Observed evidence                                                                                                                                                                          | Status | Action needed |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------ | ------------- |
| D.1 / D-AC.1  | Both chunkers, exactly twelve policy IDs, measured fixed count and three real boundary examples                                 | P01–P12; 15 fixed chunks covering all 2,976 characters; final chunk 176 characters; F002/F003/F004 source cuts reproduced                                                                  | PASS   | None          |
| D.2 / D-AC.2  | Both embedding matrices have 384 columns; manual cosine matches sklearn on at least 20 real pairs within 1e-6                   | 12 × 384 and 15 × 384; 24 distinct pairs; recorded maximum 3.8857805861880479e-16; final offline maximum 4.4408920985006262e-16                                                            | PASS   | None          |
| D.3 / D-AC.3a | Plain-file ID/text/vector store and descending exhaustive top-k retrieval                                                       | Twelve original policy entries with vectors and provenance; exact JSON round trip; scores, ties and validation contracts independently checked                                             | PASS   | None          |
| D.4 / D-AC.3b | All twelve labelled questions, both semantic chunkers, keyword baseline, correct hit counts and failure analysis                | Semantic sections 10/12 hit@1 and 11/12 hit@3; semantic fixed 10/12 and 11/12; keywords 5/12 and 8/12; all top-one/top-three records and required explanations verified                    | PASS   | None          |
| D.5 / D-AC.4  | Five prompt sections, two examples, source tags, deterministic first-context-only mock and no network service                   | Five sections and two worked examples verified; exact refusal; MEMORY supported; all twelve complete policy answers 27–50 words; direct mock checks passed with retrieval/encoding blocked | PASS   | None          |
| D.6 / D-AC.5  | One evidence-selected cutoff on all fifteen queries; all three exact unrelated refusals and honest in-scope false-refusal count | Original MIN_SCORE 0.13807457257385106; 10/12 correct citations, 3/3 exact unrelated refusals, 0 in-scope false refusals and 2 wrong-policy answers; all public answers reproduced         | PASS   | None          |
| D.7           | Six to ten lines explaining RAG tradeoffs and one task better suited to a trained model                                         | Eight saved/pasted lines; editable policy facts and citations contrasted with the trained Part C six-class router                                                                          | PASS   | None          |
| D-EVIDENCE    | Complete measured report, actual notebook evidence and appropriate checks                                                       | Seven executed notebooks, no saved errors, reviewed numerical tables/graphs, preserved artifacts and full Docker suite: 376 passed                                                         | PASS   | None          |

### Executed phase verification

Ran the complete existing suite in the approved Docker service:

```powershell
docker compose run --rm care python -m pytest -q
```

**376 passed in 16.76 s**, including all Part A–D tests and the fourteen report
presentation checks. Training/fitting paths use guards or stand-ins in the
existing tests. No real model/scaler fitting, CV, search/refit or neural training
was run.

Also ran the complete suite against an isolated export of exactly the staged
repository: **376 passed in 16.84 s**. The export contains the reviewed
tracked/staged files and excludes ignored audit/cache helpers. Its result
confirms that the final commit does not depend on untracked preparation.

Ran the final read-only evidence audit:

```powershell
docker compose run --rm -e PYTHONPATH=/app -e HF_HOME=/app/.cache/huggingface -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 care python .cache/audit_part_d_gate.py
```

The audit command documents the actual verification run. Its local helper and
sub-part audit aids remain ignored under `.cache/`; committed reusable functions,
tests and executed notebooks provide the reproduction route. Initial audit-only
checks needed Windows/Linux manifest-path normalization and Markdown divider
normalization after report formatting. Corrected those local comparison details
and reran successfully; all numeric, data-row, ranking and hash checks remained
in place. No implementation or measured result was changed to pass the audit.

Rechecked chunk text and offsets, real cached embeddings, 24-pair cosine
arithmetic, actual store persistence, all prescribed retrieval rankings and hit
counts, prompt/memory/refusal contracts and all fifteen public answers. Compared
the D4 and D6 results with saved notebook output and exported artifacts, and
matched D7's discussion and review counts. Verified callable public interfaces
through `src/rag.py` and `src/llm.py`.

Used only the existing cached CPU MiniLM revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Guarded fitting, backward passes,
optimizer steps and network connections in the inference audit. Preserved all
raw/processed data, models, generator and seven Part D notebook hashes from
before the full suite through the final audit. No notebook action cells,
downloads or canonical artifact replacements were performed during verification.
Previously recorded sub-part graph reviews and the unchanged saved figures are
retained; D7 adds a conceptual discussion, not a new model-comparison graph.

### Verified deliverables and commit scope

| Sub-part        | Main implementation/evidence                                                  | Commit                                                    |
| --------------- | ----------------------------------------------------------------------------- | --------------------------------------------------------- |
| D1              | Policy chunkers, executed notebook and source-boundary evidence               | `21ab42a`                                                 |
| D2              | Shared offline embeddings, manual cosine and 24-pair evidence                 | `0c9dfaa`                                                 |
| D3              | Plain JSON section store and exhaustive top-k retrieval                       | `3f9c6ca`                                                 |
| D4              | Three-method comparison, measured export and failure analysis                 | `bf9463c`                                                 |
| D5              | Static prompt, deterministic mock and standalone threshold-loader preparation | `5dc41cd`                                                 |
| D6              | Saved cutoff, fifteen-question evaluation and public answer verification      | `28a399d`                                                 |
| D7 / phase gate | Executed tradeoff notebook, report-printer regressions and completed report   | Recorded by the completion commit containing this section |

The final completion commit contains only `docs/rag_report.md`,
`notebooks/23_d7_rag_tradeoffs_and_review.ipynb` and
`tests/test_policy_report_output.py`. Cache files, audit scripts and downloaded
embedding weights are excluded. No push or publication was performed.

### Remaining limitations and next scope

The twelve supplied policy questions and three unrelated questions are a small
benchmark. Threshold selection used those same unrelated examples; the measured
3/3 refusal result is not unseen-query generalization evidence. The one-float
cutoff margin is narrow and requires revalidation after environment or policy
changes. Small native/Docker floating-point differences were measured separately
and did not change the checked rankings or saved-threshold answers.

Two in-scope questions still receive inapplicable policies: late delivery maps
to food-quality P04 instead of P01, and escalation maps to missing-items P03
instead of P12. The mock faithfully copies supplied source text, so a real
citation does not by itself establish applicability. Fixed-chunk overlap credit
also does not guarantee that a chunk preserves every policy condition. No
query-specific ranking fix, unseen-data claim or live care/refund action is
introduced by passing this gate.

**Part E has not started.** The next planned sub-part is E1's four local tools,
subject to separate authorization. This review adds no agent, memory engine,
API serving, new dependency or deployment work.
