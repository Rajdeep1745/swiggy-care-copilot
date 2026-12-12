# Policy retrieval and grounded answers report

**Part D status: In progress — D1 complete; D2–D7 pending.**

Completed and reviewed D1 policy chunking. Recorded the measured counts,
three source-boundary examples and focused verification below. The remaining
Part D sub-parts and the full Part D gate remain pending.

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

**Next sub-part: D2.** Embedding and cosine evidence remains pending its notebook
run and review. Later prepared files are outside this D1 commit.

## Part D completion gate

**Gate: Pending.** D1 passed its completion review. Embeddings, similarity,
persistence, retrieval experiments, grounded answers, refusal evaluation and
the retrieval-versus-training discussion remain pending their own reviews.
