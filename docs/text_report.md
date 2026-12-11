# Ticket text report

## C1 — Ticket preprocessing

### Implementation and method

I implemented `clean_text(s)` and `preprocess(s)` in `src/text.py`. Both return
lists of lowercase alphabetic tokens. I remove URLs, complete order references,
mentions and whole hashtags before punctuation and digits, then tokenize. I
normalize negative contractions during punctuation handling to preserve `not`.
I reject non-string inputs and return an empty list for blank or noise-only text.

I use the pinned scikit-learn English stop-word list, retaining `no`, `nor`,
`not`, `never`, `cannot`, `neither` and `without`, then NLTK Porter stemming in
`NLTK_EXTENSIONS` mode. Porter needs no downloaded corpus and groups related
word forms for routing; some stems are not dictionary words. I compare three
actual corpus words with manually specified contextual lemma forms, rather than
claiming an automatic lemmatizer run.

I retain `lightly_clean_text(s)` as an unstemmed string with stop words for later
embeddings. I keep original messages for future order-ID extraction because
all cleaned representations deliberately remove those references. English a-z
tokenization and removal of complete hashtags can lose information; retaining
negation does not guarantee complete preservation of meaning.

### My C1 notebook results

I processed all 900 tickets in memory, preserving ticket IDs, order IDs,
labels and the canonical CSV. I did not fit a vectorizer or model.

#### Five original and cleaned examples

The cleaned column is my lowercase alphabetic token list joined with spaces;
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
lists. I compare these counts in the graph in this notebook.

| representation         | total_tokens | mean_tokens | empty_tickets |
| ---------------------- | ------------ | ----------- | ------------- |
| Raw whitespace tokens  | 12138        | 13.487      | 0             |
| Clean unstemmed tokens | 11721        | 13.023      | 0             |
| Routing tokens         | 6329         | 7.032       | 0             |

I retain unstemmed words and stop words for later embeddings. The routing
representation removes frequent function words while preserving no, nor, not,
never, cannot, neither and without; this helps retain complaint polarity.

#### Stemming versus contextual lemma forms

| corpus_word | porter_stem | contextual_lemma | lemma_method                       | tickets_containing_word | example_ticket_id |
| ----------- | ----------- | ---------------- | ---------------------------------- | ----------------------- | ----------------- |
| quality     | qualiti     | quality          | noun: singular dictionary headword | 39                      | T0390             |
| delivered   | deliv       | deliver          | verb: past tense to base form      | 43                      | T0161             |
| promised    | promis      | promise          | verb: past tense to base form      | 54                      | T0545             |

I chose NLTK Porter stemming in NLTK_EXTENSIONS mode because it groups related
routing terms deterministically without external corpora. I selected these words
from actual cleaned tickets and manually specified their contextual English
dictionary lemma forms and parts of speech; I did not run a lemmatizer.
The table reports ticket frequency, not token frequency.
Porter can produce nonwords such as qualiti and promis.

#### Limits and next step

I use English a-z tokens. I remove entire hashtags and order references, and
punctuation removal loses some structure. I expand negative contractions before
stripping apostrophes, but this cleaning is not a complete language parser.
I keep original messages for future order-ID extraction; cleaned text cannot
replace them. These deterministic rules use no learned corpus statistics.
I have not built BoW/TF-IDF matrices, split tickets or trained classifiers in C1.

### Preparation verification

I verified preparation in the existing Docker `care` image on 11 December 2026.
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
| My saved notebook execution, graph and report evidence review         | Action cells executed as 1–4 with no errors; printed evidence matches this report; graph matches the measured table | PASS   |

My focused tests cover ordered regex removal, punctuation/digits, blank and
invalid inputs, stop-word removal before stemming, negation and negative
contractions, unstemmed text, determinism, and every ticket in the 900-row corpus.
The raw ticket SHA-256 remained
`b9be97f6e4daed4700c75b1770515d15058afde1ff75042b4e86f2944ee3d2fe`.
I formatted Python with the existing Black installation and Markdown with
Prettier. During preparation I checked notebook syntax without executing its
cells or rendering its graph. I subsequently ran and saved the notebook manually,
and reviewed its saved outputs as recorded below. I did not fit any model,
scaler or vectorizer, run CV/tuning, or download any corpus/model.

### Saved notebook review

I reviewed the four saved action cells, executed in order as 1–4, with no error
outputs. The complete report block printed by the fourth cell exactly matched
the evidence already copied into this report before Markdown formatting. I
retained all five ticket examples and all three contextual lemma comparisons.

I independently recomputed token retention in Docker without rerunning notebook
cells: 12,138 raw whitespace tokens, 11,721 clean unstemmed tokens and 6,329
routing tokens across 900 tickets, with zero empty tickets in every representation.
The means were 13.487, 13.023 and 7.032 respectively, matching the saved table.
I inspected the saved graph and confirmed its bar values and labels matched
that table. These counts describe text processing, not classifier performance.

I ran `docker compose run --rm care python -m pytest -q tests/test_text.py
tests/test_part_a_reproduction.py`: **37 passed in 4.66 s**. The provenance checks
verified canonical raw data and generator hashes and used temporary paths for
regeneration. I also ran `git diff --exit-code -- data/raw src/generate_data.py
models data/processed`: no tracked changes. I did not repeat the full suite;
the 176-test preparation result above remains the previously recorded run.
Before committing C1, I reran the focused text suite with
`docker compose run --rm care python -m pytest -q tests/test_text.py`:
**33 passed in 3.07 s**, without fitting or changing canonical artifacts.

**Gate: PASS — C1 ticket preprocessing only.**

| Criterion ID | Requirement                                                             | Evidence                                                            | Status | Action needed |
| ------------ | ----------------------------------------------------------------------- | ------------------------------------------------------------------- | ------ | ------------- |
| C1.1         | Ordered regex cleaning, explicit tokenization, stop words then stemming | `src/text.py`; focused Docker tests                                 | PASS   | None          |
| C1.2         | Five real original/cleaned examples                                     | My C1 notebook results: five ticket rows                            | PASS   | None          |
| C1.3         | Three corpus stemming/lemma contrasts and justified method              | Contextual lemma table and Porter explanation                       | PASS   | None          |
| C1.4         | All 900 outputs valid; unstemmed representation retained                | Corpus tests; zero empty outputs; `lightly_clean_text`              | PASS   | None          |
| C1.5         | Saved notebook evidence and comparison graph reviewed                   | Four executed action cells; matching table, printed block and graph | PASS   | None          |

### Scope and status

I completed C1, including my notebook run, saved outputs and evidence review.
I have not started C2–C6, fitted a
vectorizer/model, downloaded embeddings, changed dependencies or changed raw data.
The next planned sub-part is C2 BoW/TF-IDF; I have not authorized or started it
as part of this C1 review. I have not pushed this work.
