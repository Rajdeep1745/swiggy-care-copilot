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
review. Committed C4 as `b399912`
(`feat(part-c): complete C4 TF-IDF ticket classifier and saved split`).
Prepared C5 separately after that commit; all neural-network training remains
manual. C6 and Parts D–F remain unstarted. No push was performed.

## C5 — MiniLM + PyTorch classifier

### Preparation and architecture

Prepared the shared lazy/cached CPU encoder in `src/embeddings.py`, C5 neural
training/evaluation/persistence in `src/ticket_mlp.py`, and the four-action-cell
notebook `notebooks/15_part_c5_embedding_mlp.ipynb`. Kept the encoder separate so
C/D/E can reuse one model/cache; reused C1 cleaning and C4 split/metric helpers
rather than duplicating them. No retrieval or routing implementation is included.

Configured `sentence-transformers/all-MiniLM-L6-v2` for CPU inference on lightly
cleaned, unstemmed text with stop words retained. The loader defaults to cached
files only; downloads require explicit `allow_download=True`. Cached objects are
shared by requested/resolved revision. Record the actual resolved revision from
the model configuration where exposed; report its absence rather than inventing
a hash. Assert 384 embedding columns and reject nonfinite output. MiniLM weights
are not fine-tuned. Select embedding rows by C4's exact saved train/test IDs,
never by a second random split.

Docker uses the persistent `HF_HOME` cache volume. Native notebooks use the
ignored repository `.cache/huggingface` directory unless `HF_HOME` is set.
Each cache needs its own initial download. A read-only Docker audit can point
`HF_HOME` at `/app/.cache/huggingface` to reuse a populated native cache rather
than downloading again. No transformer model cache belongs in Git.

Prepared `Linear(384,128) → ReLU → Dropout(0.2) → Linear(128,6)` with raw logits,
`nn.CrossEntropyLoss`, integer `torch.long` labels, Adam at learning rate 0.001,
batch size 32, seed 42 and at least 100 epochs. Training uses one CPU compute
thread and restores the previous thread setting afterward. Dropout regularizes
hidden-feature coadaptation on the small synthetic corpus. The batch loop clears
gradients, performs the forward pass, computes loss, backpropagates and steps
the optimizer in that order. Record sample-weighted mean epoch loss every ten
epochs. Only training arrays enter the training function.

Evaluation calls `eval()` and uses `torch.no_grad()`, disabling dropout without
updating weights. Reuse the six-class report order for precision, recall, F1,
macro-F1 and all 36 confusion counts. The notebook reports evaluation-mode
train/test loss and macro-F1 and generates two sentences interpreting the actual
logged loss endpoints and train/test gap. No minimum MLP score is specified.
No real C5 losses, embedding matrix or classifier metrics have been claimed.

### Explicit manual run and required artifacts

Notebook action cell 2 explicitly opts into the first free encoder download,
then runs the 100-epoch training call manually. Set `ALLOW_DOWNLOAD=False` when
the cache is already populated. After reviewing results, set
**`SAVE_ARTIFACTS=True` in action cell 4** to save:

- `models/ticket_mlp_v1.pt`: CPU-loadable state_dict weights.
- `models/ticket_mlp_v1.json`: architecture, label order, encoder provenance,
  preprocessing, exact split IDs/source fingerprints, training settings,
  library versions and the actual ten-epoch loss log.

Existing destinations are protected from replacement. Reload uses CPU mapping
and `weights_only=True`, restores the configured architecture in evaluation
mode and checks probability agreement on the same encoded holdout features at absolute
tolerance 1e-7 with rtol 0. This is an MLP reload check, separate from the later
Part F refund-model precision contract. No canonical C5 weight/metadata file
has been created during preparation.

### Notebook evidence

<!-- C5-RESULTS:START -->

### C5 notebook results

Encoded lightly cleaned, unstemmed ticket text with sentence-transformers/all-MiniLM-L6-v2
on CPU and asserted the full embedding shape **(900, 384)**.
Retained stop words and word forms; did not fine-tune MiniLM.
Resolved encoder revision: 1110a243fdf4706b3f48f1d95db1a4f5529b4d41.
Environment: Python 3.11.9; torch 2.9.1+cpu; sentence-transformers 3.4.1; transformers 4.48.3; NumPy 2.4.6

Reused C4's exact saved ticket IDs: 720 training and
180 test tickets. Integer label indices follow the original
brief's six-category order. The ID mapping, not a second random split, selected
embedding rows.

#### Training setup

Used Linear(384,128) -> ReLU -> Dropout(0.2)
-> Linear(128,6), returning raw logits.
Applied nn.CrossEntropyLoss to those logits and torch.long class indices.
Used Adam at learning rate 0.001, batch size
32, seed 42, 100 epochs and
1 CPU compute thread during training.
Dropout regularizes hidden-feature coadaptation on the small synthetic corpus.

Executed the required order in every batch: clear gradients, forward pass,
compute loss, backward pass, optimizer step. All neural-network training was
executed manually; the test partition did not participate in training.

#### Training loss every ten epochs

| epoch | training_loss |
| ----- | ------------- |
| 10    | 0.142646      |
| 20    | 0.059933      |
| 30    | 0.032329      |
| 40    | 0.022171      |
| 50    | 0.014579      |
| 60    | 0.011657      |
| 70    | 0.009100      |
| 80    | 0.005167      |
| 90    | 0.005377      |
| 100   | 0.004858      |

Recorded sample-weighted mean training-mode loss. The notebook includes its
loss curve and the following evaluation-mode train/test comparison.

| partition | evaluation_loss | macro_f1 |
| --------- | --------------- | -------- |
| train     | 0.002503        | 1.000000 |
| test      | 0.054212        | 0.977866 |

#### Held-out per-class metrics

| category              | precision | recall   | f1       | support |
| --------------------- | --------- | -------- | -------- | ------- |
| late_delivery         | 1.000000  | 0.966667 | 0.983051 | 30      |
| wrong_or_missing_item | 1.000000  | 1.000000 | 1.000000 | 30      |
| payment_failure       | 0.967742  | 1.000000 | 0.983607 | 30      |
| refund_status         | 0.966667  | 0.966667 | 0.966667 | 30      |
| food_quality          | 1.000000  | 0.966667 | 0.983051 | 30      |
| app_or_account        | 0.935484  | 0.966667 | 0.950820 | 30      |

Test macro-F1 = **0.9778657652**.
The brief specifies no minimum MLP score.

#### Full held-out confusion matrix

| actual_category       | late_delivery | wrong_or_missing_item | payment_failure | refund_status | food_quality | app_or_account |
| --------------------- | ------------- | --------------------- | --------------- | ------------- | ------------ | -------------- |
| late_delivery         | 29            | 0                     | 0               | 0             | 0            | 1              |
| wrong_or_missing_item | 0             | 30                    | 0               | 0             | 0            | 0              |
| payment_failure       | 0             | 0                     | 30              | 0             | 0            | 0              |
| refund_status         | 0             | 0                     | 0               | 29            | 0            | 1              |
| food_quality          | 0             | 0                     | 0               | 1             | 29           | 0              |
| app_or_account        | 0             | 0                     | 1               | 0             | 0            | 29             |

Rows are actual categories; columns are predictions. Evaluation used eval()
and torch.no_grad(), with dropout disabled and no parameter updates.
Per-class F1 bars and the confusion heatmap accompany the numerical tables.

#### Loss and overfitting discussion

Recorded training loss decreased from 0.142646 at epoch 10 to 0.004858 at epoch 100, indicating improved fit over the logged interval. Evaluation-mode train/test macro-F1 were 1.000000 and 0.977866 (gap 0.022134); the higher training score is consistent with a generalization gap, while synthetic templates limit this diagnosis.

#### Saved weights and limits

Saved models/ticket_mlp_v1.pt and models/ticket_mlp_v1.json; split IDs match and reload maximum probability difference = 0.

Kept downloaded MiniLM files in the ignored/shared HF cache rather than Git.
Saved metadata records encoder provenance, architecture, label order, split
IDs, training configuration and the actual loss log. These synthetic/template
results do not establish real-world performance. C6 classifier comparison,
error analysis and routing selection remain a separate next step.

<!-- C5-RESULTS:END -->

### Historical preparation verification

Ran `docker compose run --rm care python -m pytest -q`: **290 passed in
14.58 s**, including 31 C5 cases. An initial focused C5 run passed **30 tests
in 5.85 s** before the final training-ID overlap case was added; that final
case is included in the full result. No real neural training or download ran.

Checked cache reuse/offline defaults and resolved-revision aliasing with an
encoder stand-in; validated finite float32 N × 384 outputs and original ticket
row alignment through the exact C4 split. Confirmed lightly cleaned words and
stop words were retained. Inspected the installed SentenceTransformer source
to confirm constructor support for revision, local_files_only and cache_folder
without constructing an encoder.

Verified the two Linear layers, ReLU, positive dropout, CPU tensors, torch.long
targets, CrossEntropyLoss and Adam learning rate. Tested all five training-loop
steps in order over 100 stand-in epochs with a ten-point loss log; these were
orchestration fixtures, not a real optimization run. Blocked real tensor
backward calls, Adam updates and encoder creation/downloads in C5 tests.
Inference checks observed eval mode and disabled gradients and confirmed
parameters were unchanged. Temporary fixtures checked weight/metadata round
trips, probability agreement, changed training records/label-order rejection,
training-ID overlap rejection and refusal to overwrite existing artifacts.
Random fixture weights/loss logs are not graded modelling evidence.

An inline guarded Docker import/syntax check confirmed the encoder was not
constructed, sentence_transformers was not eagerly imported, all four notebook
action cells parsed with unset execution counts and empty outputs, exactly one
manual training call was present, download opt-in was explicit and export was
off. No canonical C5 files exist. Kept committed raw/processed data, C4/risk
models, generator, dependency pins and Docker configuration unchanged.
Formatted new Python/notebook code with the existing Black installation and
Markdown with Prettier. Did not execute notebook cells or render C5 graphs.

### Completion review

Loaded the saved CPU weights and re-encoded the original 900 lightly cleaned
tickets in Docker using only the populated native MiniLM cache, with
`HF_HOME=/app/.cache/huggingface`, `HF_HUB_OFFLINE=1` and
`TRANSFORMERS_OFFLINE=1`. No downloads, optimizer steps or backward calls were
permitted. Reused the exact C4 split IDs and confirmed source/training-row
fingerprints. The resolved revision was
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`; embedding shape was 900 × 384.

Prediction-only evaluation reproduced the printed per-class table and all 36
confusion counts. Test macro-F1 was **0.9778657651816863**, training macro-F1
was **1.0**, and evaluation losses were **0.0025030198 / 0.0542117916** for
train/test. Every test confusion row sums to 30; four tickets were misclassified.
The saved configuration matches the prescribed architecture, dropout 0.2,
Adam 0.001, seed 42, batch size 32, 100 epochs and one training CPU thread.

Checked all ten epoch-10-through-100 loss entries against the saved JSON and
notebook/report, including endpoints 0.1426464885 and 0.0048581477. These logs
were checked from recorded evidence, not regenerated by training. Reviewed
saved notebook execution counts 1–4 with no errors, its exact printed block,
loss curve, train/test bars, per-class F1 graph and confusion heatmap. The
two-sentence discussion agrees with the endpoint loss decrease and measured
0.0221342348 macro-F1 gap, retaining the synthetic-template limitation.

The weights and metadata loaded without training and their hashes remained
unchanged. The notebook recorded zero reload probability difference on the
same encoded features. Before committing, ran
`docker compose run --rm care python -m pytest -q tests/test_ticket_mlp.py`:
**31 passed in 5.50 s**. The full-suite preparation result remains **290 passed
in 14.58 s**; no full-suite rerun is implied by this saved-evidence review.

**Gate: PASS — C5 MiniLM + PyTorch classifier.**

| Criterion ID | Requirement                                                         | Evidence                                                                         | Status | Action needed |
| ------------ | ------------------------------------------------------------------- | -------------------------------------------------------------------------------- | ------ | ------------- |
| C5.1         | Lightly cleaned MiniLM embeddings with 384 columns                  | Offline cached-encoder inference reproduced 900 × 384; pinned revision verified  | PASS   | None          |
| C5.2         | Same saved ticket IDs as C4                                         | Saved 720/180 membership and source fingerprints match                           | PASS   | None          |
| C5.3         | Required setup and >=100 epochs                                     | Source, saved configuration and executed notebook agree; no training rerun       | PASS   | None          |
| C5.4         | Ten loss points, full metrics/confusion and two-sentence discussion | Recorded JSON/notebook/report and inspected graph agree                          | PASS   | None          |
| C5.5         | Eval/no-grad evaluation without updates                             | Guarded prediction-only audit reproduced scores with no backward/optimizer steps | PASS   | None          |
| C5.6         | Required weights and reproducible reload                            | Canonical PT/JSON load on CPU; notebook reload difference zero; hashes unchanged | PASS   | None          |

Completed C5 manual-run evidence, saved weights/metadata and non-training review.
Committed C5 as `0eb4ec2`
(`feat(part-c): complete C5 cached embeddings and PyTorch classifier`). Prepared
C6 separately after that commit; Parts D–F remain unstarted. No push was performed.

## C6 — Compare, analyse and route

### Preparation and selection contract

Prepared reusable comparison, error-selection, persistence and inference logic
in `src/ticket_routing.py`, with the required `classify_ticket(text)` entrypoint
in `src/text.py`. The entrypoint delegates lazily to avoid a circular dependency
with shared preprocessing/MLP helpers. Prepared the four-action-cell notebook
`notebooks/16_part_c6_comparison_and_routing.ipynb`; no training, tuning or
download call is included.

Re-evaluate both trusted saved models on the exact C4 holdout, using the recorded
MiniLM revision and existing cache. Build one table containing macro-F1 and all
six per-class F1 scores, with a matching grouped graph. Select the higher test
macro-F1; an exact tie prefers TF-IDF because it has no embedding dependency.
This test-based choice is the original brief's explicit exception and can make
the winning score optimistic. It is not fresh generalization evidence and does
not authorize changing model settings from test results.

Select actual wrong predictions in saved holdout order, taking the better
classifier first and then distinct ticket IDs from the other model. Refuse to
invent errors if fewer than the requested count exist. Prepared five descriptive
cause annotations in the notebook for T0514, T0646, T0091 and T0756 from MLP,
followed by T0596 from TF-IDF. These notes describe competing primary/secondary
complaints and vocabulary overlap; they are separate from inference logic and
must be reviewed alongside the original texts.

### Routing and explicit export

Notebook action cell 3 previews the prescribed late-delivery message using the
selected saved model's general scoring path. TF-IDF maps predict_proba columns
through its fitted classes; the MLP uses lightly cleaned text, the pinned cached
encoder, eval/no-grad and softmax with the stored class order. Return a Python
category string and finite float confidence in [0, 1]. Confidence is a selected
class probability, not calibrated certainty. Reject blank/noise-only and
non-string inputs before loading routing artifacts.

After reviewing evidence, set **`SAVE_ROUTING=True` in action cell 4** to create
`models/ticket_routing.json`. Store the classifier choice, fixed class order,
measured test scores, source fingerprint and dependency hashes for both saved
models and the split contract. Refuse existing files and reject changed
dependencies on load. Normalize CRLF/LF in text-file fingerprints for portable
Git checkouts; hash binary weights byte-for-byte. Cache loaded choice/model
objects in-process. After an intentional artifact replacement, restart Python
or call `clear_ticket_routing_cache()` before reviewing a new choice.

The public `src.text.classify_ticket(text)` reads the persisted choice. It has
no hard-coded ticket/phrase results and never fits a model or downloads an
encoder. Until explicit export, the canonical choice file is absent and normal
public calls report that C6 export is required. A saved-model preview supports
review before the explicit local export.

### C6 notebook results

<!-- C6-RESULTS:START -->

Compared both saved classifiers on the same 180 held-out ticket IDs, without
training, tuning or changing model settings. TFIDF denotes the C4 TF-IDF/logistic
pipeline; MLP denotes the C5 MiniLM/PyTorch network with the recorded encoder
revision and lightly cleaned unstemmed inputs.

#### Macro-F1 and all per-class F1 values

| classifier | macro_f1 | late_delivery | wrong_or_missing_item | payment_failure | refund_status | food_quality | app_or_account |
| ---------- | -------- | ------------- | --------------------- | --------------- | ------------- | ------------ | -------------- |
| tfidf      | 0.949853 | 0.966667      | 0.950820              | 0.967742        | 0.931034      | 0.947368     | 0.935484       |
| mlp        | 0.977866 | 0.983051      | 1.000000              | 0.983607        | 0.966667      | 0.983051     | 0.950820       |

The notebook pairs this measured table with a grouped F1 graph.

#### Five distinct wrong test tickets and likely causes

Selected the better classifier's errors first, then distinct errors from the
other classifier in saved holdout order. Actual wrong-prediction counts:
TFIDF = 9; MLP = 4.

| classifier | ticket_id | ticket_text                                                                                                                                                  | true_category  | predicted_category    | likely_cause                                                                                                                                 |
| ---------- | --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------- | --------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| mlp        | T0514     | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status  | app_or_account        | The secondary app-crash/cart complaint plausibly distracts from the primary cancelled-order refund-status complaint.                         |
| mlp        | T0646     | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!!                  | food_quality   | refund_status         | Two valid intents compete: cold/stale food is the primary label, while the secondary promised-refund/account wording suggests refund status. |
| mlp        | T0091     | the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank                           | late_delivery  | app_or_account        | Tracker-stuck wording overlaps app-failure language, and the secondary promo-code/blank-screen complaint reinforces the app/account route.   |
| mlp        | T0756     | unable to update my delivery address in the application, also the wallet payment did not go through yet money is gone order #ORD001761                       | app_or_account | payment_failure       | The secondary wallet-payment/money-gone complaint plausibly dominates the primary delivery-address update failure.                           |
| tfidf      | T0596     | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!!                    | refund_status  | wrong_or_missing_item | Concrete wrong-item/missing-side wording in the secondary complaint may outweigh the primary cancelled-order refund-status wording.          |

These are descriptive hypotheses about ambiguity, secondary complaints and
vocabulary overlap, not proven causal explanations. No error example was
hard-coded into inference and no settings were changed using these tickets.

#### Routing choice and acceptance example

Selected MiniLM + MLP for its higher measured held-out macro-F1, accepting the cached CPU encoder dependency.
Saved classifier identifier: **mlp**.

Selected on the test set as explicitly required by C6; this selection can make
the reported winning score optimistic and is not a fresh generalization estimate.
Confidence is the selected class's predict_proba/softmax value and is not a
calibrated guarantee.

Prescribed input: my order has not arrived and it is late
Saved-model preview: **late_delivery**, confidence **0.9999876022**.

During gate verification, exported `models/ticket_routing.json` and checked the
canonical public entrypoint: **late_delivery**, confidence **0.9999876022**.
The saved notebook output predates this export and retains its original pending
message; completed the artifact export separately without rerunning its cells.

Routing metadata binds both model artifacts and the saved split contract.
Text-file fingerprints normalize CRLF/LF for portable checkouts; binary weights
are hashed byte-for-byte. Choices/models are cached in-process. After an
intentional artifact replacement, restart Python or clear the routing cache and
explicitly review/export a new choice; stale dependencies are rejected on load.
No policy retrieval, agent or API implementation was included in C6.

<!-- C6-RESULTS:END -->

### Preparation verification (before the manual notebook run)

Ran `docker compose run --rm care python -m pytest -q tests/test_ticket_routing.py`:
**24 passed in 4.38 s** after correcting fixture cleanup ordering. The first
run passed all 24 test bodies but had five teardown errors because mocked cache
functions had not yet been restored. Fixed the fixture to restore mocks before
clearing caches; no assertion, production logic or test was removed/weakened.
The final full run, `docker compose run --rm care python -m pytest -q`, passed
**314 tests in 14.22 s** without real training or downloads.

Verified paired holdout alignment, all seven F1 columns, score validation,
highest-macro/tie selection, distinct-error ordering/shortage rejection,
persistence and normalized text fingerprints, changed-artifact rejection,
confidence class ordering/ranges, eval/no-grad inference, cache reuse and the
required src.text entrypoint delegation. Used stand-ins for unit inference.

Separately ran the real saved-model comparison in strictly offline Docker with
the populated native cache. Reproduced TF-IDF macro-F1 **0.9498525081767798** and
MLP macro-F1 **0.9778657651816863** on the same 180 IDs. Selected four actual MLP
errors (T0514, T0646, T0091, T0756), followed by distinct TF-IDF error T0596.
Verified general saved-model inference for the prescribed message returned
**late_delivery**, confidence **0.9999876022338867**. A temporary copied real-model
bundle with persisted routing metadata exercised the public entrypoint and
returned the same tuple; no canonical routing file was created during this check.

An inline guarded Docker check confirmed all four C6 notebook action cells
parse with unset execution counts and empty outputs, contain no fitting or
backward call, and leave routing export disabled. Did not execute notebook
cells or render C6 graphs. Committed data, C4/C5/risk models, generator,
dependencies and Docker configuration remained unchanged. Formatted modified
Python/notebook code with Black and Markdown with Prettier.

### C6 completion review

Reviewed the saved executed notebook, its printed comparison/error evidence and
its grouped F1 graph. Reproduced both models' full test metrics and the five
selected errors from trusted artifacts, using only cached encoder inference.
Preserved the notebook's measured outputs and execution history. Its export
switch remained disabled, so completed the non-training routing metadata export
during gate verification. The canonical public function then returned the
required late-delivery result. No model weights, raw data, generator or saved
split changed.

**Gate: PASS — C6 comparison, error analysis and persisted routing.**

## Part C completion gate

**Gate: PASS — Part C. ML audit: PASS — C1–C6.**

| Criterion ID | Required evidence                                                                 | Observed evidence                                                                                                    | Status |
| ------------ | --------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- | ------ |
| C1.1         | Ordered regex cleaning and preprocessing for all 900 tickets                      | Lowercase, noise/order removal, punctuation/digits, tokens, stop words and Porter stemming; all rows validated       | PASS   |
| C1.2         | Five original/cleaned pairs and three stemming/lemma contrasts with rationale     | Recorded C1 examples and corpus contrasts reproduced; care-routing justification retained                            | PASS   |
| C2.1         | BoW/TF-IDF vocabulary, shapes and zero percentages                                | Both descriptive matrices: 900 × 174, 6,288 nonzeros, 95.984674% zeros; notebook graphs retained                     | PASS   |
| C2.2         | Manual unsmoothed TF-IDF arithmetic and five highest terms                        | T0545 refund: (1/5) × ln(900/129) = 0.3885164718; top-five evidence reproduced                                       | PASS   |
| C3.1         | Count all six categories                                                          | 150 per category, 900 total; table and graph retained                                                                | PASS   |
| C4.1         | Stratified 80/20 seed-42 split and train-only TF-IDF                              | Exact saved 720/180 IDs, disjoint membership, 120/30 per category; fitted vocabulary/IDF match training rows         | PASS   |
| C4.2         | Per-class precision/recall/F1, macro-F1 ≥0.85 and full 6 × 6 confusion table      | Recomputed all metrics and matrix; macro-F1 0.9498525082, nine errors                                                | PASS   |
| C4.3         | Saved fitted pipeline                                                             | Loaded `models/ticket_tfidf_v1.pkl` without fitting; training provenance verified                                    | PASS   |
| C5.1         | Lightly cleaned, unstemmed MiniLM inputs and 384 columns on the same split        | Offline pinned cached encoder reproduced 900 × 384; saved memberships match C4                                       | PASS   |
| C5.2         | Two Linear layers/ReLU, raw-logit CE/integer labels, optimizer/LR, regularization | 384 → 128 → 6, ReLU, dropout 0.2, CrossEntropyLoss, integer labels, Adam LR 0.001; source/config verified            | PASS   |
| C5.3         | ≥100 epochs, prescribed five-step loop, losses every 10 epochs                    | Recorded 100 epochs and ten loss points; source loop order and saved notebook/metadata agree                         | PASS   |
| C5.4         | Eval mode, complete metrics/confusion, loss and overfit discussion                | Eval/no-grad inference reproduced macro-F1 0.9778657652, four errors, train-F1 1.0; discussion and graph retained    | PASS   |
| C5.5         | Saved network weights and reload                                                  | Loaded `models/ticket_mlp_v1.pt` with companion provenance JSON; saved reload difference zero                        | PASS   |
| C6.1         | One comparison table with macro/all per-class F1 and graph                        | Paired 180-ticket evaluation reproduced seven F1 columns; inspected executed notebook graph                          | PASS   |
| C6.2         | Five distinct actual errors, better classifier first, each with cause             | Four MLP errors plus TF-IDF T0596; original texts, true/predicted labels and ambiguity/overlap explanations verified | PASS   |
| C6.3         | Justified persisted routing choice and class order                                | Higher test macro-F1 selects MLP; `models/ticket_routing.json` binds source/split/model hashes and class order       | PASS   |
| C6.4         | Public classify_ticket tuple and prescribed late-delivery example                 | Canonical `src.text.classify_ticket` returned (late_delivery, 0.9999876022338867) from actual saved model scores     | PASS   |

### Executed verification and limits

Ran the complete existing suite in Docker:
`docker compose run --rm care python -m pytest -q`.
**314 passed in 19.09 s.**

Ran a guarded prediction-only gate audit in Docker with `PYTHONPATH=/app`,
`HF_HOME=/app/.cache/huggingface`, `HF_HUB_OFFLINE=1` and
`TRANSFORMERS_OFFLINE=1`. Guarded vectorizer/model fitting, backward passes and
optimizer updates against execution. Independently checked cleaning, descriptive
vocabulary/nonzero counts, manual TF-IDF, split provenance, training-only
vocabulary/IDF, both models' metric arithmetic, exact error rows, encoder shape,
artifact reloads and canonical routing. The temporary audit aid remained in
ignored `.cache/`; reusable functions, notebooks and formal tests provide the
tracked reproduction route. All six saved notebooks have executed action cells
and no recorded execution errors. Inspected the C6 comparison graph.

Reproduced saved-model evaluation without fitting, training, CV, tuning or model
downloads. Checked the recorded C2 fitted-matrix and C5 training-loss evidence
against saved outputs/metadata; did not recreate those fits or training traces.
Preserved canonical raw files, the generator, split and existing model hashes.
The new routing JSON is the only added canonical artifact during this audit.

The data is synthetic and repetitive templates can inflate held-out scores.
The required C6 test-based model selection makes the winning score optimistic;
it is not a fresh generalization estimate. Confidence remains uncalibrated,
secondary complaints can confuse routing, and selected inference requires the
cached pinned MiniLM encoder. No production routing or policy answers are
claimed. Part D remains pending separate authorization. No push was performed.
