# Ticket text report

## C1 — Ticket preprocessing

### Implementation and method

Implemented `clean_text(s)` and `preprocess(s)` in `src/text.py`. Both return
lists of lowercase alphabetic tokens. Removed URLs, complete order references,
mentions and whole hashtags before punctuation and digits, then tokenized.
Normalized negative contractions during punctuation handling to preserve `not`.
Rejected non-string inputs and returned an empty list for blank or noise-only text.

Used the pinned scikit-learn English stop-word list, retaining `no`, `nor`,
`not`, `never`, `cannot`, `neither` and `without`, then NLTK Porter stemming in
`NLTK_EXTENSIONS` mode. Porter needs no downloaded corpus and groups related
word forms for routing; some stems are not dictionary words. Compared three
actual corpus words with manually specified contextual lemma forms, rather than
claiming an automatic lemmatizer run.

Retained `lightly_clean_text(s)` as an unstemmed string with stop words for later
embeddings. Kept original messages for future order-ID extraction because
all cleaned representations deliberately remove those references. English a-z
tokenization and removal of complete hashtags can lose information; retaining
negation does not guarantee complete preservation of meaning.

### C1 notebook results

Processed all 900 tickets in memory, preserving ticket IDs, order IDs,
labels and the canonical CSV. Did not fit a vectorizer or model.

#### Five original and cleaned examples

The cleaned column is the lowercase alphabetic token list joined with spaces;
the preprocessed column additionally removes stop words and applies Porter stemming.

| ticket_id | ticket_text                                                                                                        | cleaned                                                                                         | preprocessed                                 |
| --------- | ------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------- | -------------------------------------------- |
| T0545     | I was promised a refund but nothing has come back to my account, very disappointed!!!                              | i was promised a refund but nothing has come back to my account very disappointed               | promis refund come account disappoint        |
| T0261     | incomplete order delivered, the raita is absent https://help.example.com/t/6474                                    | incomplete order delivered the raita is absent                                                  | incomplet order deliv raita absent           |
| T0542     | how many more days will the refund take to reflect, also why is my dinner so delayed, please help order #ORD003456 | how many more days will the refund take to reflect also why is my dinner so delayed please help | day refund reflect dinner delay help         |
| T0814     | kyc verification is stuck and I cannot continue @support #worstservice                                             | kyc verification is stuck and i cannot continue                                                 | kyc verif stuck cannot continu               |
| T0137     | MY ORDER IS VERY LATE, IT WAS SUPPOSED TO ARRIVE 49 MINUTES AGO, VERY DISAPPOINTED order #ORD003975                | my order is very late it was supposed to arrive minutes ago very disappointed                   | order late suppos arriv minut ago disappoint |

#### Measured token retention

Raw counts use whitespace splitting; clean and routing counts use explicit token
lists. Compared these counts in the graph in this notebook.

| representation         | total_tokens | mean_tokens | empty_tickets |
| ---------------------- | ------------ | ----------- | ------------- |
| Raw whitespace tokens  | 12138        | 13.487      | 0             |
| Clean unstemmed tokens | 11721        | 13.023      | 0             |
| Routing tokens         | 6329         | 7.032       | 0             |

Retained unstemmed words and stop words for later embeddings. The routing
representation removes frequent function words while preserving no, nor, not,
never, cannot, neither and without; this helps retain complaint polarity.

#### Stemming versus contextual lemma forms

| corpus_word | porter_stem | contextual_lemma | lemma_method                       | tickets_containing_word | example_ticket_id |
| ----------- | ----------- | ---------------- | ---------------------------------- | ----------------------- | ----------------- |
| quality     | qualiti     | quality          | noun: singular dictionary headword | 39                      | T0390             |
| delivered   | deliv       | deliver          | verb: past tense to base form      | 43                      | T0161             |
| promised    | promis      | promise          | verb: past tense to base form      | 54                      | T0545             |

Chose NLTK Porter stemming in NLTK_EXTENSIONS mode because it groups related
routing terms deterministically without external corpora. Selected these words
from actual cleaned tickets and manually specified their contextual English
dictionary lemma forms and parts of speech; did not run a lemmatizer.
The table reports ticket frequency, not token frequency.
Porter can produce nonwords such as qualiti and promis.

#### Limits and next step

Used English a-z tokens. Removed entire hashtags and order references, and
punctuation removal loses some structure. Expanded negative contractions before
stripping apostrophes, but this cleaning is not a complete language parser.
Kept original messages for future order-ID extraction; cleaned text cannot
replace them. These deterministic rules use no learned corpus statistics.
Did not build BoW/TF-IDF matrices, split tickets or train classifiers in C1.

### Preparation verification

Verified preparation in the existing Docker `care` image on 11 December 2026.
Docker Engine/CLI were `29.10.1`, Compose was `5.8.1`, NLTK was `3.10.4`, and
scikit-learn was `1.9.1`, matching the applicable pinned NLP dependencies.

| Check                                                                 | Actual result                                                                                                       | Status |
| --------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- | ------ |
| `docker compose run --rm care python -m pytest -q tests/test_text.py` | 33 passed in 2.77 s                                                                                                 | PASS   |
| `docker compose run --rm care python -m pytest -q`                    | 176 passed in 9.23 s                                                                                                | PASS   |
| Read-only corpus check                                                | 900 tickets; zero empty clean or routing outputs                                                                    | PASS   |
| Notebook JSON and Python syntax check in Docker                       | Four action cells parsed; all outputs empty and execution counts unset; cells not executed                          | PASS   |
| Required corpus contrast availability                                 | quality → qualiti in 39 tickets; delivered → deliv in 43; promised → promis in 54                                   | PASS   |
| Canonical raw files, generator, processed files and saved models      | No tracked changes; raw provenance tests passed                                                                     | PASS   |
| Saved notebook execution, graph and report evidence review            | Action cells executed as 1–4 with no errors; printed evidence matches this report; graph matches the measured table | PASS   |

The focused tests cover ordered regex removal, punctuation/digits, blank and
invalid inputs, stop-word removal before stemming, negation and negative
contractions, unstemmed text, determinism, and every ticket in the 900-row corpus.
The raw ticket SHA-256 remained
`b9be97f6e4daed4700c75b1770515d15058afde1ff75042b4e86f2944ee3d2fe`.
Formatted Python with the existing Black installation and Markdown with
Prettier. During preparation, checked notebook syntax without executing its
cells or rendering its graph. Subsequently ran and saved the notebook manually,
and reviewed its saved outputs as recorded below. Did not fit any model,
scaler or vectorizer, run CV/tuning, or download any corpus/model.

### Saved notebook review

Reviewed the four saved action cells, executed in order as 1–4, with no error
outputs. The complete report block printed by the fourth cell exactly matched
the evidence already copied into this report before Markdown formatting. Retained all five ticket examples and all three contextual lemma comparisons.

Independently recomputed token retention in Docker without rerunning notebook
cells: 12,138 raw whitespace tokens, 11,721 clean unstemmed tokens and 6,329
routing tokens across 900 tickets, with zero empty tickets in every representation.
The means were 13.487, 13.023 and 7.032 respectively, matching the saved table.
Inspected the saved graph and confirmed its bar values and labels matched
that table. These counts describe text processing, not classifier performance.

Ran `docker compose run --rm care python -m pytest -q tests/test_text.py
tests/test_part_a_reproduction.py`: **37 passed in 4.66 s**. The provenance checks
verified canonical raw data and generator hashes and used temporary paths for
regeneration. Also ran `git diff --exit-code -- data/raw src/generate_data.py
models data/processed`: no tracked changes. Did not repeat the full suite;
the 176-test preparation result above remains the previously recorded run.
Before committing C1, reran the focused text suite with
`docker compose run --rm care python -m pytest -q tests/test_text.py`:
**33 passed in 3.07 s**, without fitting or changing canonical artifacts.

**Gate: PASS — C1 ticket preprocessing only.**

| Criterion ID | Requirement                                                             | Evidence                                                            | Status | Action needed |
| ------------ | ----------------------------------------------------------------------- | ------------------------------------------------------------------- | ------ | ------------- |
| C1.1         | Ordered regex cleaning, explicit tokenization, stop words then stemming | `src/text.py`; focused Docker tests                                 | PASS   | None          |
| C1.2         | Five real original/cleaned examples                                     | C1 notebook results: five ticket rows                               | PASS   | None          |
| C1.3         | Three corpus stemming/lemma contrasts and justified method              | Contextual lemma table and Porter explanation                       | PASS   | None          |
| C1.4         | All 900 outputs valid; unstemmed representation retained                | Corpus tests; zero empty outputs; `lightly_clean_text`              | PASS   | None          |
| C1.5         | Saved notebook evidence and comparison graph reviewed                   | Four executed action cells; matching table, printed block and graph | PASS   | None          |

### Scope and status

Completed C1, including the notebook run, saved outputs and evidence review.
Did not start C2–C6 or fit a vectorizer/model, download embeddings, change
dependencies or change raw data.
The next planned sub-part is C2 BoW/TF-IDF. Work on C2 was not authorized or
started as part of this C1 review. Did not push this work.

## C2 — BoW and TF-IDF

### Preparation and method

Prepared reusable C2 functions in `src/text.py` and a four-action-cell notebook,
`notebooks/12_part_c2_bow_and_tfidf.ipynb`. Reused C1 token lists without another
cleaning/tokenization pass. Added unfitted word-unigram vectorizer construction
and an explicit manual-fitting function for full-corpus descriptive matrices.
Kept all matrices sparse and all operations in memory; no artifacts are saved.

Reserved vectorizer fitting for manual execution in notebook action cell 2.
Full-corpus matrix summaries are descriptive only. Later classifier training
must learn a fresh vocabulary and IDF on training tickets only; these C2
vectorizers must not be reused for that classifier.

Implemented `tfidf_manual(corpus, doc_index, term)` for sequences of preprocessed
token lists. Used TF = count / document length and IDF = ln(N / df), with no
smoothing, added constant or vector normalization. Empty documents count in N.
Defined absent/empty-term, empty-document and empty-corpus-at-index-zero scores
as zero. Rejected malformed tokens, noninteger/out-of-range document indices
and multiword terms. Matched supplied terms exactly; no implicit stemming occurs
inside the manual calculation. Ranked unique terms by descending score, with
alphabetical ordering for exact ties.

Configured library TF-IDF with raw counts, smoothed IDF
`ln((1 + N) / (1 + df)) + 1`, and L2 normalization. These library weights are
not expected to equal the prescribed manual scores. Calculated matrix sparsity
from actual nonzero cells without densifying; zero-size shapes use 0.0% zeros.

### Notebook evidence

<!-- C2-RESULTS:START -->

### C2 notebook results

Built full-corpus BoW and TF-IDF matrices from 900 C1-preprocessed
token-list documents for descriptive analysis only. Retained ticket row order
and kept canonical raw data unchanged. No classifier was trained.

Environment: Python 3.11.9; pandas 3.1.1; scikit-learn 1.9.1; NLTK 3.10.4

#### Matrix comparison

Used word unigrams and a module-level callable analyzer that preserves the
supplied C1 tokens without additional tokenization. Counted actual nonzero
cells without converting sparse matrices to dense arrays.

| representation | shape      | rows | columns | vocabulary_size | nonzero_cells | zero_percentage |
| -------------- | ---------- | ---- | ------- | --------------- | ------------- | --------------- |
| BOW            | (900, 174) | 900  | 174     | 174             | 6288          | 95.984674       |
| TFIDF          | (900, 174) | 900  | 174     | 174             | 6288          | 95.984674       |

Calculated zero percentage as 100 * (1 - nonzero_cells / (rows * columns)).
Defined zero percentage as 0.0 for zero-size shapes. The paired notebook graph
shows vocabulary size and sparsity; these values do not measure routing quality.

#### Manual TF-IDF arithmetic

Selected ticket **T0545** at zero-based corpus index **0**:
I was promised a refund but nothing has come back to my account, very disappointed!!!

Preprocessed tokens: promis refund come account disappoint

For the exact preprocessed term **refund**:

- Term count = 1; total document tokens = 5.
- Corpus documents N = 900; documents containing the term df = 129.
- TF = 1 / 5 = 0.2000000000.
- IDF = ln(900 / 129) = 1.9425823590.
- TF-IDF = (1 / 5) * ln(900 / 129) = **0.3885164718**.

Used natural logarithms, with no smoothing, added IDF constant or normalization.
The result matches tfidf_manual(corpus, doc_index, term) using full precision.

#### Five highest-scoring manual terms

| term       | term_count | document_frequency | tf       | idf      | tfidf    |
| ---------- | ---------- | ------------------ | -------- | -------- | -------- |
| come       | 1          | 25                 | 0.200000 | 3.583519 | 0.716704 |
| promis     | 1          | 54                 | 0.200000 | 2.813411 | 0.562682 |
| account    | 1          | 66                 | 0.200000 | 2.612740 | 0.522548 |
| disappoint | 1          | 71                 | 0.200000 | 2.539715 | 0.507943 |
| refund     | 1          | 129                | 0.200000 | 1.942582 | 0.388516 |

Ranked unique terms by descending manual TF-IDF, then alphabetically for exact
ties. The notebook pairs this table with a horizontal bar chart.

#### Library distinction and limits

Configured library TF-IDF with raw counts, smooth_idf=True and L2 normalization:
IDF = ln((1 + N) / (1 + df)) + 1, followed by normalization of each document
vector. Library weights therefore need not equal the required manual scores.
BoW contains counts; neither representation uses labels or order identifiers.

Defined empty/absent-term scores, empty-document scores, and an empty-corpus
score at index zero as zero. Empty documents still count in N. Matched terms
exactly to supplied tokens; rejected malformed inputs and invalid indices.
Did not reuse the descriptive full-corpus vocabularies for classifier training.
C3 class balance and C4-C6 classification work remain outside this C2 task.

<!-- C2-RESULTS:END -->

### Historical preparation verification

Verified preparation in the existing Docker `care` image on 11 December 2026.
Docker Engine was `29.10.1`; the existing image was available without a rebuild.
No dependency changes or package/model downloads were needed.

| Check                                                                                             | Actual result                                                                                                    | Status  |
| ------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- | ------- |
| `docker compose run --rm care python -m pytest -q tests/test_text_features.py tests/test_text.py` | 74 passed in 3.33 s, including 41 C2 cases and 33 existing C1 cases                                              | PASS    |
| `docker compose run --rm care python -m pytest -q`                                                | 217 passed in 10.91 s                                                                                            | PASS    |
| Guarded module import and unfitted-vectorizer construction                                        | Both succeeded with CountVectorizer/TfidfVectorizer fit and fit_transform blocked                                | PASS    |
| Notebook syntax and execution-state inspection                                                    | Four action cells parsed; exactly one explicit manual fitting call; all execution counts unset and outputs empty | PASS    |
| Protected-file inspection                                                                         | No tracked changes to raw/processed data, saved models, generator, dependency pins or Docker configuration       | PASS    |
| Manual matrix fitting, measured vocabulary/sparsity and graph review                              | Reserved for the manual notebook run                                                                             | PENDING |

Used hand-calculated fixtures for the required TF and natural-log IDF formula,
document rather than occurrence frequency, empty/absent-term cases and stable
ranking. Checked real-ticket manual scores without vectorizer fitting. Used
stand-ins for fitting orchestration and sparse-matrix summaries; these checks
do not establish actual fitted matrix shapes or vocabulary sizes. Blocked real
vectorizer fitting in every C2 test. Did not execute notebook cells or claim
that its graphs were rendered. Formatted modified Python and notebook code
with the existing Black installation and Markdown with Prettier.

These preparation checks preceded the manual notebook run reviewed below.

### Completion review

Reviewed the saved notebook action cells, executed in order as 1–4 with no
error outputs. The complete block printed by action cell 4 matched the pasted
report evidence exactly before Markdown formatting. Inspected both saved
graphs: the vocabulary/sparsity comparison and the five-term manual-score chart
matched their measured tables.

Verified in Docker, with real vectorizer fitting blocked, that the 900
preprocessed documents contain 174 distinct tokens and 6,288 unique
document-token pairs. These read-only counts reproduce the saved **900 × 174**
matrix shapes and **95.984674%** zero cells for both representations. No
vectorizer was refitted and no fitted vectorizer was persisted or reloaded;
this audit checks saved structural evidence, not every library matrix weight.

Independently checked refund arithmetic for T0545: term count 1, document
length 5, N = 900 and df = 129, giving **0.3885164718**. Confirmed the ordered
top five terms as come, promis, account, disappoint and refund. Preserved the
distinction between manual unsmoothed scores and normalized library weights.

**Gate: PASS — C2 BoW and TF-IDF only.**

| Criterion ID | Requirement                                                              | Evidence                                                        | Status | Action needed |
| ------------ | ------------------------------------------------------------------------ | --------------------------------------------------------------- | ------ | ------------- |
| C2.1         | Sparse BoW/TF-IDF construction on preprocessed full corpus               | Saved manually executed notebook and matrix table               | PASS   | None          |
| C2.2         | Actual vocabulary sizes, matrix shapes and zero percentages              | Independent token-presence counts and saved graph/table agree   | PASS   | None          |
| C2.3         | Exact manual TF-IDF arithmetic, documented representation and zero cases | Hand-calculated and real-ticket non-fitting checks              | PASS   | None          |
| C2.4         | Real-ticket arithmetic, five top terms and complete report evidence      | Saved four-cell notebook, two inspected graphs and pasted block | PASS   | None          |

### Scope and status

Completed C2 after the manual notebook run and evidence review. No model or
vectorizer fitting was repeated during verification. Continued to C3 class
balance only; C4–C6 remain unstarted. No commit or push was performed.

## C3 — Class balance

### Method and verified counts

Added `ticket_class_balance(categories)` in `src/text.py` to count original
category labels in the six-label order specified by the brief. Rejected
missing, blank and unknown labels rather than silently dropping them. Kept
zero-count categories when inspecting subsets and defined zero percentages
for an empty input. Did not deduplicate, drop, relabel or resample ticket rows.

Verified directly from the canonical CSV in Docker: 900 tickets, with 150 in
each of six categories. Each category represents 16.666667% of the corpus.
The corpus is balanced by label; this does not establish classifier quality,
remove synthetic-template limitations or replace a stratified evaluation split.

### Notebook evidence

<!-- C3-RESULTS:START -->

### C3 notebook results

Counted the original category labels across 900 tickets without
deduplicating, dropping, relabelling or resampling rows. Retained the six labels
in the original brief's order.

| category              | count | percentage |
| --------------------- | ----- | ---------- |
| late_delivery         | 150   | 16.666667  |
| wrong_or_missing_item | 150   | 16.666667  |
| payment_failure       | 150   | 16.666667  |
| refund_status         | 150   | 16.666667  |
| food_quality          | 150   | 16.666667  |
| app_or_account        | 150   | 16.666667  |

Total tickets = 900.
Calculated each percentage as 100 * category count / total ticket count.

The six categories have equal corpus counts. No class resampling was performed.
Corpus balance alone does not establish predictive performance or remove
synthetic-template limitations. Later classifier work must retain the prescribed
stratified split; no ticket split or classifier fitting occurred in C3.
The notebook pairs the measured table with a horizontal bar chart.

<!-- C3-RESULTS:END -->

### Historical preparation verification

Ran `docker compose run --rm care python -m pytest -q`: **233 passed in
13.73 s**, including 16 new C3 cases. Checked stable category order, subset and
zero-count handling, invalid/missing/unknown labels, exact corpus counts and
preservation of inputs and raw-file bytes. Existing C2 cases continued to
forbid real vectorizer fitting and use stand-ins for fitting orchestration.

An inline Docker check parsed all three C3 notebook action cells, confirmed
unset execution counts and empty outputs, and independently reproduced the
six 150-ticket counts and 900-ticket total through the reusable helper. Did
not execute the notebook or render its graph. Protected-file inspection found
no tracked changes to raw/processed data, saved models, the generator,
dependencies or Docker configuration. No training or vectorizer fitting was
performed during this C2 review/C3 preparation.

### Completion review

Reviewed the saved C3 notebook action cells, executed in order as 1–3 with no
error outputs. The complete block printed by action cell 3 exactly matched the
pasted evidence before Markdown formatting. Inspected the saved horizontal
bar chart: all six labels and 150-ticket bars agree with the measured table.
Read-only Docker checks independently reproduced 900 total tickets and the
six equal category counts. No notebook cell, model fit or vectorizer fit was
rerun during this review.

Before the joint C2/C3 commit, ran
`docker compose run --rm care python -m pytest -q tests/test_text_features.py tests/test_text_balance.py`:
**57 passed in 2.48 s**. The previously recorded full suite remains
**233 passed in 13.73 s**; it was not rerun for this documentation-only review.

**Gate: PASS — C3 class balance only.**

| Criterion ID | Requirement                                     | Evidence                                                               | Status | Action needed |
| ------------ | ----------------------------------------------- | ---------------------------------------------------------------------- | ------ | ------------- |
| C3.1         | Actual counts for all six original categories   | Docker read-only count and reusable helper: 150 each, 900 total        | PASS   | None          |
| C3.2         | Complete class-balance table in the report      | Measured category/count/percentage table above                         | PASS   | None          |
| C3.3         | Runnable notebook and matching comparison graph | Three saved executed action cells, inspected graph and matching report | PASS   | None          |

Completed C3 numerical evidence, manual notebook execution and graph review.
Committed C2 and C3 together as `eee25aa`
(`feat(part-c): complete C2 text features and C3 class balance`). Prepared C4
separately after that commit; its vectorizer and model fitting remain manual.
No push was performed.

## C4 — TF-IDF + logistic regression

### Preparation and model contract

Prepared reusable C4 helpers in `src/text.py` and the four-action-cell notebook
`notebooks/14_part_c4_tfidf_classifier.ipynb`. Fixed the split at 80/20,
`random_state=42`, stratified on category and based on the canonical saved row
order. Retained ticket IDs for membership and validation only. The non-fitting
split contains 720 training tickets and 180 test tickets, with 120/30 tickets
per category and no shared ticket IDs.

Constructed a fresh sklearn pipeline with the importable C1 `preprocess`
tokenizer, word unigrams/bigrams, smoothed IDF and L2 normalization, followed by
logistic regression (`C=1.0`, `solver=lbfgs`, `max_iter=2000`, seed 42). These
initial settings were chosen before any C4 test results existed. Both vocabulary
and IDF are fitted inside the pipeline on training text only; no C2 full-corpus
vectorizer is reused. Pass only raw ticket text as model input and category as
the target. No scaler is required for these sparse normalized text features.

Reserved all vectorizer/classifier fitting for manual execution in notebook
action cell 2. The evaluator predicts without updating the pipeline, rejects
overlap with recorded training IDs, and returns per-class precision/recall/F1,
support, macro-F1, a full 6 × 6 confusion table in brief order, and row-aligned
predictions. The required test macro-F1 floor remains **0.85**; no measured C4
score has been claimed. If the floor is unmet, retain the actual result and
investigate training-only evidence rather than repeatedly tuning on the holdout.

### Explicit artifact export

Notebook action cell 4 defaults to `SAVE_ARTIFACTS=False`. After reviewing the
manual run, set it to `True` and rerun that cell to create:

- `models/ticket_tfidf_v1.pkl`: the fitted pipeline itself, with an importable
  tokenizer and recorded training IDs/content fingerprint.
- `data/processed/ticket_split.csv`: exact ticket ID membership for C4/C5.
- `data/processed/ticket_split_metadata.json`: source fingerprint, seed, test
  size, stratification field and fixed reporting-label order.

Export validates training IDs and contents against the fixed split and refuses
any existing destination. Reload checks verify saved membership and all held-out
predicted labels without fitting. The split loader rejects changed source data,
settings or membership; C5 must reuse this contract. Load only trusted local
joblib files. No canonical C4 model or split files have been created during
preparation.

### Notebook evidence

<!-- C4-RESULTS:START -->

### C4 notebook results

Fitted a fresh TF-IDF/logistic pipeline on 720 training tickets.
Used the seed-42 stratified 80/20 split; evaluated the same 180
held-out tickets without refitting or changing settings from their results.

Environment: Python 3.11.9; pandas 3.1.1; scikit-learn 1.9.1; NLTK 3.10.4

#### Fixed split counts

| category              | train | test |
| --------------------- | ----- | ---- |
| late_delivery         | 120   | 30   |
| wrong_or_missing_item | 120   | 30   |
| payment_failure       | 120   | 30   |
| refund_status         | 120   | 30   |
| food_quality          | 120   | 30   |
| app_or_account        | 120   | 30   |

Retained ticket IDs for membership only; passed raw ticket_text to the pipeline
and category as the training target. Applied the importable C1 preprocess
tokenizer inside a fresh vectorizer, with word unigrams/bigrams, smoothed IDF
and L2 normalization. Used logistic regression C=1.0, solver=lbfgs,
max_iter=2000 and random_state=42. No C2 descriptive vocabulary was reused.

Fitted vocabulary features = 791.
Logistic iterations = [21].
All vectorizer and model fitting was executed manually.

#### Held-out per-class metrics

| category              | precision | recall   | f1       | support |
| --------------------- | --------- | -------- | -------- | ------- |
| late_delivery         | 0.966667  | 0.966667 | 0.966667 | 30      |
| wrong_or_missing_item | 0.935484  | 0.966667 | 0.950820 | 30      |
| payment_failure       | 0.937500  | 1.000000 | 0.967742 | 30      |
| refund_status         | 0.964286  | 0.900000 | 0.931034 | 30      |
| food_quality          | 1.000000  | 0.900000 | 0.947368 | 30      |
| app_or_account        | 0.906250  | 0.966667 | 0.935484 | 30      |

Test macro-F1 = **0.9498525082**.
Required macro-F1 >= 0.85: **PASS**.

#### Full confusion matrix

| actual_category       | late_delivery | wrong_or_missing_item | payment_failure | refund_status | food_quality | app_or_account |
| --------------------- | ------------- | --------------------- | --------------- | ------------- | ------------ | -------------- |
| late_delivery         | 29            | 0                     | 0               | 0             | 0            | 1              |
| wrong_or_missing_item | 1             | 29                    | 0               | 0             | 0            | 0              |
| payment_failure       | 0             | 0                     | 30              | 0             | 0            | 0              |
| refund_status         | 0             | 1                     | 1               | 27            | 0            | 1              |
| food_quality          | 0             | 1                     | 0               | 1             | 27           | 1              |
| app_or_account        | 0             | 0                     | 1               | 0             | 0            | 29             |

Rows are actual categories; columns are predicted categories. Every row sum
matches its true test count. The notebook pairs the split/metric tables with
a split-count graph, per-class F1 graph and confusion heatmap.

#### Artifacts and limits

Saved models/ticket_tfidf_v1.pkl, data/processed/ticket_split.csv and data/processed/ticket_split_metadata.json. Reloaded split IDs and all held-out predicted labels match.

Saved split membership is intended for reuse by C5. Kept the original six-label
report order even when the estimator stores classes alphabetically. These data
are synthetic and templated, so repeated phrasing can make random holdout
performance optimistic. Did not tune against test results or implement the C6
router in C4. If the score floor is unmet, retain this result and investigate
training-only evidence before making another modelling choice.

<!-- C4-RESULTS:END -->

### Historical preparation verification

Ran `docker compose run --rm care python -m pytest -q`: **259 passed in
11.53 s**, including 26 C4 cases. Earlier focused C4 preparation checked
24 cases successfully before adding the final training-overlap/content guards;
the final full run includes those guards. No real fitting was performed.

Verified fixed membership, 720/180 sizes, 120/30 class counts, disjoint IDs,
fresh unfitted vectorizer construction and importable tokenization. Checked
training orchestration with a stand-in, exact six-class metric arithmetic,
undefined-score handling, confusion row totals, text-only evaluation and
rejection of training-row evaluation. Temporary-path stand-in artifacts checked
joblib round-trip prediction agreement, exact split reuse, changed-source and
tampered-contract rejection, and preservation of existing destination files.
Stand-in scores are fixture checks and are not measured classifier results.

An inline Docker check blocked CountVectorizer/TfidfVectorizer fitting,
LogisticRegression fitting and Pipeline fitting before importing `src.text`.
The import and unfitted factory succeeded. Parsed all four notebook action
cells, confirmed unset execution counts and empty outputs, found one explicit
manual training call, and confirmed export defaults to off. No canonical C4
artifact exists. Did not execute notebook cells, render their graphs or claim
an actual trained-model reload. Existing raw/processed data, saved risk models,
generator, dependencies and Docker configuration remained unchanged.

### Completion review

Loaded the trusted saved pipeline in a fresh Docker Python process with
vectorizer, logistic and Pipeline fitting blocked. Reloaded the exact saved
720/180 split and reproduced all reported per-class metrics and all 36 confusion
counts. Test macro-F1 was **0.9498525081767798**, passing the required 0.85 floor.
Each confusion row sums to 30; nine of 180 test tickets were misclassified.

Verified all 791 vocabulary features against C1-preprocessed training unigrams
and bigrams, and independently checked saved smoothed IDF against training-row
document frequencies within absolute tolerance 1e-12. The logistic model records
21 optimizer iterations. Saved training IDs agree with the fixed manifest.
The pipeline loads through importable project functions without retraining.

Reviewed saved notebook execution counts **1, 2, 3, 5**: action cell 4 was rerun
for explicit export after the initial run. No error outputs were present. The
final printed block exactly matched the pasted evidence before formatting.
Inspected the saved split-count figure, per-class F1 bars and confusion heatmap;
all agree with the report. Verified the model, split CSV and split JSON exist
and kept their hashes unchanged throughout the review.

Before the C4 commit, ran
`docker compose run --rm care python -m pytest -q tests/test_ticket_classifier.py`:
**26 passed in 2.27 s**. The full-suite preparation result remains **259 passed
in 11.53 s**; no full-suite rerun is implied by this saved-evidence review.
No model/scaler/vectorizer fitting, tuning or raw-data changes occurred.

The staged whitespace check identified native Windows line endings in the
derived split CSV, whose Git rule preserves bytes. Normalized only that CSV
to LF, verified all parsed records/membership unchanged, and made future split
exports use LF explicitly. The fitted model and raw files were unchanged.
The focused suite then passed **26 tests in 2.20 s**, including the LF export
check. No fitting was needed for this portability fix.

**Gate: PASS — C4 TF-IDF + logistic regression.**

| Criterion ID | Requirement                                                    | Evidence                                                                  | Status | Action needed |
| ------------ | -------------------------------------------------------------- | ------------------------------------------------------------------------- | ------ | ------------- |
| C4.1         | Fixed stratified 80/20 split, seed 42                          | Saved 720/180 split, 30 test tickets per class, disjoint IDs              | PASS   | Reuse in C5   |
| C4.2         | Train-only TF-IDF preprocessing in serializable pipeline       | Fresh-process saved pipeline load; training vocabulary and IDF verified   | PASS   | None          |
| C4.3         | Per-class metrics, macro-F1 and complete 6 × 6 confusion table | Saved-model evaluation reproduces tables and inspected graphs             | PASS   | None          |
| C4.4         | Test macro-F1 >= 0.85                                          | Actual test macro-F1 0.9498525081767798                                   | PASS   | None          |
| C4.5         | Saved fitted pipeline and reusable split contract              | Canonical model, membership CSV and source/settings JSON reload correctly | PASS   | None          |

Completed C4 training evidence, canonical artifact export and non-fitting
review. Prepared the completed C4 changes for the requested local commit.
C5 preparation is the next authorized sub-part; all neural-network training
remains manual. C6 and Parts D–F remain unstarted. No push was performed.
