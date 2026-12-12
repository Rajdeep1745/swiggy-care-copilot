# Policy retrieval and grounded answers report

**Part D status: In progress — D1–D2 complete; D3–D7 pending.**

Completed and reviewed D1 policy chunking and D2 embeddings/manual cosine. Recorded the measured tables, notebook evidence and non-training verification below. D3–D7 and the full Part D gate remain pending.

D1 notebook: [17 — Policy chunking](../notebooks/17_d1_policy_chunking.ipynb).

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
retains the measured values and original chunk text.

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

**Next sub-part: D3 — plain-file store and retrieval.** Run its four action cells
in order. Set `EXPORT_STORE = True` in action 2 to save the canonical section
store before finishing D3. D3 completion and retrieval results remain pending the notebook run and review.

## Part D completion gate

**Gate: Pending.** D1 and D2 passed their completion reviews. Policy-store persistence, retrieval experiments, grounded answers, refusal evaluation and the retrieval-versus-training discussion remain pending their own reviews.
