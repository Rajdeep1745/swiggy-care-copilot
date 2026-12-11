# Swiggy Care Copilot — CareRelay

## Overview

CareRelay is an IIT Patna AI/ML capstone implementing refund-risk modelling,
customer segmentation, ticket classification, policy retrieval, a deterministic
tool-using care agent with memory, and a local FastAPI API.

All assignment data is synthetic. This educational project uses no real Swiggy
customer data and implies no affiliation with Swiggy. Execution will be local,
free, and CPU-compatible, using the required deterministic mock LLM.

Current scope: **Part C complete — gate PASS.** The Part B gate also passed.
Verified C1–C6 evidence, both saved classifiers and the persisted MLP routing
choice. Test macro-F1 is **0.949853** for TF-IDF/logistic regression and
**0.977866** for MiniLM/MLP on the same 180 tickets. The selected public
`src.text.classify_ticket(text)` returns a category and confidence from saved
artifacts. Verification performed no fitting or training. Parts D–F have not started.

Initialization, Part A and B1–B4 are verified; B4/graph work is
committed as `5e3140f`. Completed B4 training, CV, graphs and artifact export.
Completed B5 searches, comparisons, graphs and tuning-artifact export; stored
candidate arithmetic and model predictions are verified. B5 is committed as
`3534ac5`. Completed the B6 notebook, recorded its table/graphs and
exported/reloaded threshold evidence without model fitting. B6 is committed as
`b189f65`. Completed B7 fitting, permutation scoring and interpretation: L1
has 8 exact zeros; L2 has none. Recorded results and four notebook figures are
reviewed. Optional B7 model export was not enabled. B7 is committed as
`7e6f45b`. B8's four-cell notebook and fairness tables/graph are verified
without fitting; completed execution and recorded the results. B8 is committed
as `03bf006`. Completed B9 export and recorded the results. Both version
files, registry, inference contracts and the Part B gate are verified.
Part A evidence is in `docs/data_audit.md`,
`docs/eda_findings.md`, and `docs/part_a_verification.md`.

### B1: manual learning workflow

Open `notebooks/02_part_b1_customer_segmentation.ipynb` with the pinned
project kernel and run its cells in order. `src/segments.py` validates one row
per customer, compares K=2–6, fits the chosen scaler/K-Means pipeline, profiles
the groups and supports explicit export. Imports perform no training or file
writes.

All model fitting, including clustering and scaler fitting, is run manually. Inspect inertia and silhouette before entering K and a 2–4 sentence
justification; name each segment from its measured profile. Copy the printed
Markdown tables and actual environment versions into `docs/modelling_report.md`.
The notebook's export switch defaults to off and refuses to replace saved B1
artifacts. After deliberate export, run the reload checks and save the notebook
outputs. Completed this run with K=3; measured results and saved artifact
verification are recorded in `docs/modelling_report.md`.

To check the B1 data contracts without training:

```powershell
docker compose run --rm care python -m pytest -q tests/test_segments.py
```

These tests forbid real scaler/K-Means fitting and use test doubles for
candidate orchestration. They do not establish clustering quality or
trained-artifact reproducibility. Full measured verification follows the manual
run.

### B2: fixed split and model inputs

Open `notebooks/03_part_b2_split_and_features.ipynb`. It imports
`src/train.py`, splits the existing B1 order table 80/20 with target
stratification and seed 42, and prepares 36 ordered numeric predictors. Segment
is one-hot encoded; IDs, target, date and duplicate raw categorical
representations are excluded. Scaling remains unfitted inside the pipeline
factory for later manual training/CV. No model or scaler fitting is performed in
this notebook.

The verified split has 3,200 training orders (342 refund requests) and 800 test
orders (85 requests). Completed all eight notebook cells in native Python,
exported membership/schema and passed its reload checks. The measured results
are recorded in the modelling report. Existing contract files cannot be
overwritten by the export helper; later tasks reuse these memberships.

```powershell
docker compose run --rm care python -m pytest -q tests/test_train.py
```

### B3: naive baseline and manual logistic training

Open `notebooks/04_part_b3_logistic_baseline.ipynb` and run its cells in
order. It validates the saved B2 contract, measures the always-no-refund
baseline (89.375% accuracy but zero refund recall), and shows an unfitted scaled
logistic pipeline. **Execute the clearly marked training cell manually.** It
fits only X_train/y_train; evaluation uses the same X_test/y_test with threshold
0.5. Completed all eight notebook cells and exported the fitted baseline. Checked the saved model by prediction only, without refitting.

The real metrics and labelled confusion matrix are recorded in
`docs/modelling_report.md`: precision 0.900000, recall 0.211765, F1 0.342857 and
ROC AUC 0.790111 at threshold 0.5. The intermediate fitted baseline is saved as
`models/logistic_baseline.pkl`. Final model_v1/v2 selection belongs to later CV
tasks. B4 preparation is described below.

B3 section 5a now adds metric bars, paired confusion matrices and ROC/precision–
recall curves alongside the tables. To view the existing results without
retraining, run the notebook setup cell and section 5a; it can load the saved
baseline directly. Its three graph figures are also saved in the notebook.

```powershell
docker compose run --rm care python -m pytest -q tests/test_baselines.py
```

### B4: ensemble comparison and manual cross-validation

Open `notebooks/05_part_b4_ensembles_and_cv.ipynb`. Its first four cells
validate B2 memberships, load and verify the fitted B3 logistic model, inspect
untuned RF/XGBoost settings and show five stratified training folds. These
preparation cells were verified without fitting. Subsequently completed the
manual run with real saved outputs, including the three comparison graphs.

**Run both marked training cells manually:** the first fits Random Forest and
CPU XGBoost on the training set, and the second performs 15 fresh CV fits (three
models × five folds). Logistic scaling remains inside the cloned pipeline;
RF/XGBoost use passthrough. CV and estimators each use one worker. No tuning or
test-based model selection occurs here.

B4 section 6a adds test metric bars, training/CV/test AUC comparisons and
ROC/precision–recall curves. CV error bars show fold standard deviation, not
confidence intervals. The graphs use only actual results from the manual run.

Review the comparison, enter an overfitting assessment for each model, and
paste section 8's output between `<!-- B4_RESULTS_START -->` and
`<!-- B4_RESULTS_END -->` in `docs/modelling_report.md`. An optional explicit
save preserves intermediate models and CV evidence with overwrite protection and
a reload check. Completed these steps; saved predictions and CV
arithmetic independently match the report. Logistic regression has the highest
untuned mean training CV AUC (0.763641); test metrics are descriptive only. B5
follows the B4 commit.

```powershell
docker compose run --rm care python -m pytest -q tests/test_ensembles.py
```

### B5: manual tuning and CV-only model selection

Open `notebooks/06_part_b5_tuning.ipynb`. Its four verified preparation cells
load B2 data and B4 evidence, inspect the fixed spaces and validate shared
training folds. **Run both marked search-fit cells manually.** RF evaluates 9
grid candidates and XGBoost samples 12 candidates from 2,187 combinations;
five-fold CV plus each winner's final refit totals 107 fits.

Both searches use training-only ROC AUC, seed 42 and one worker. Selection is
made from CV before test metrics are computed. The notebook reports any case
where the best untuned baseline still scores above the tuned champion, while
honoring the brief's tuned-champion requirement. Threshold remains 0.5 until B6.

Tables are accompanied by CV before/after, test-metric and ROC/precision–recall
graphs. Record section 9's printed Markdown between
`<!-- B5_RESULTS_START -->` and `<!-- B5_RESULTS_END -->` in the modelling
report, retaining the markers. An optional explicit save/reload preserves
intermediate searches and CV evidence with overwrite protection. Completed
these steps; tuned XGBoost won by training CV AUC 0.772457. The best untuned
baseline remains logistic regression (0.763641). Saved search arithmetic and
test predictions independently match the report; B6 follows the B5 commit.

```powershell
docker compose run --rm care python -m pytest -q tests/test_tuning.py
```

### B6: cost-based operating threshold — no training

Open `notebooks/07_part_b6_business_threshold.ipynb`. All eight cells have
real verified outputs, using the saved tuned XGBoost champion and fixed B2
holdout. There are no training/search calls. Compare thresholds
0.2/0.3/0.4/0.5 with FP cost INR 15 and FN cost INR 120; the table and two
figures show both costs and precision/recall trade-offs.

The measured minimum among these four choices is **threshold 0.2**, cost **INR
6,465**, with no tie. `src/predict.py` defines `RISK_THRESHOLD = 0.2` from that
evidence; exact ties would prefer the lower threshold. This choice is made on
the test set per the assignment and may give optimistic estimates. Flags require
human review, never automatic refund rejection.

The section 5 output is recorded in the modelling report. Exported evidence is in
`data/processed/risk_threshold_selection.json`; its table, champion and
threshold agree with the notebook's reload checks. The export is protected from
replacement and does not alter a model. B7 is described below. Prediction
interfaces are implemented in B9.

```powershell
docker compose run --rm care python -m pytest -q tests/test_thresholds.py
```

### B7: manual regularization and feature interpretation

Open `notebooks/08_part_b7_regularization_and_importance.ipynb`. The four
verified preparation cells load B2 data and the saved untuned B4 forest, inspect
unfitted L1/L2 pipelines and show its actual OOB/top-ten impurity evidence with
a graph. The forest source remains consistent across all B7 importance reports.

**Run the marked training cell:** both logistic pipelines use the same
training rows, StandardScaler, C=1.0, liblinear, seed 42 and max_iter=2000, with
l1_ratio 1.0 for L1 and 0.0 for L2. Review exact-zero counts, removed names
and the coefficient graphs. The B3 baseline, B5 champion and B6 threshold do not
change.

Then run the marked permutation evaluation (no refitting): fixed-forest test ROC
AUC, 10 repeats, seed 42 and one worker. The report/graphs use the same ten
training-impurity features. Negative means are retained; mean<=std is only a
descriptive no-clear-positive-signal flag, not a causal or significance claim.
No feature selection is made from test importance.

Write the two-sentence business assessment and permutation interpretation,
then paste section 8's printed Markdown between `<!-- B7_RESULTS_START -->` and
`<!-- B7_RESULTS_END -->` in the modelling report. Optional export/reload saves
working interpretation evidence without replacement. Completed B7; moved to
B8 after committing B7.

```powershell
docker compose run --rm care python -m pytest -q tests/test_interpretation.py
```

### B8: fairness — four cells, no training

Open `notebooks/09_part_b8_fairness.ipynb` and run all four cells. It loads
the saved champion, compares Metro/Tier-2 rates with tables/graphs, prints
report text and optionally exports evidence. Record cell 3's output between
the B8 markers in the modelling report. Completed this review before moving to
B9.

The recall gap is 10.78 percentage points, above an explicitly illustrative
10-point review cutoff. Tier-2 has only 18 positives, so the result is
indicative, not proof of fairness or unfairness. The report includes other gaps,
the formal TPR/FPR distinction and a concrete proposed mitigation. No model or
threshold changed. Existing tests:

```powershell
docker compose run --rm care python -m pytest -q tests/test_fairness.py
```

### B9: versioning and inference — four cells, no training

Completed `notebooks/10_part_b9_versioning_and_inference.ipynb`. Its four
steps are available for reproduction:

1. Export/reload `models/model_v1.pkl`, `models/model_v2.pkl` and
   `models/model_registry.md`.
2. Inspect the version table/graph and one cleaned-order prediction.
3. Verify 20 fixed orders: single/batch agreement, CSV precision, flags and row
   order.
4. Record the printed text between `B9_RESULTS_START` and `B9_RESULTS_END` in
   `docs/modelling_report.md`.

The importance is reproducibility: saved fitted pipelines and a fixed feature
schema make the later agent/API use the same predictions. `src/predict.py`
reuses Part A features and saved segments, rejects unknown customers, caches
trusted models/mapping and performs no fitting. `load_model("v1")` returns the
best untuned logistic pipeline; `load_model("v2")` returns tuned XGBoost.
`predict_one(record)` returns a float. `predict_batch(input_csv, output_csv)`
returns a DataFrame with `order_id`, `risk_probability` and `flag`, preserving
input order. Relative paths resolve from the repository root. Output files must
be new; input/previous outputs are never overwritten. Batch CSVs contain
complete cleaned-order fields, including a True/False `is_high_value_order`; the
optional target and supplied derived columns are ignored.

Registry F1 uses threshold 0.5 to match B3/B5. Operational flags use v2 and
`RISK_THRESHOLD=0.2` with `>=`, requiring human review. After intentional model
replacement between runs, call `clear_prediction_cache()` or restart Python.
Only load trusted local joblib artifacts.

Completion verification: all **143 Docker tests passed in 9.21 s**, including 16
focused B9 tests. Both canonical versions load and match their source models and
the pasted registry metrics. All 4,000 cleaned rows reproduce the saved
36-feature table. On 20 fixed varied orders, the single/batch maximum difference
is **0**, CSV round-trip difference **0**, with identical flags and row order.
The executed notebook graph was visually inspected. No fitting occurred.

**Part B gate: PASS.** The complete criterion checklist and verification limits
are in `docs/modelling_report.md`. Training CV/candidate fits and B7 experiments
were not rerun; saved outputs and arithmetic were checked. Did not start
Part C. Full timings/API checks remain in Part F.

### C1–C3: ticket preprocessing, descriptive features and class balance

Completed C1 ordered cleaning, negation-aware stop-word removal and Porter
stemming, with an unstemmed representation retained for later embeddings.
The executed C1 notebook and its measured evidence are in
`notebooks/11_part_c1_ticket_preprocessing.ipynb` and `docs/text_report.md`.

Prepared `notebooks/12_part_c2_bow_and_tfidf.ipynb` with four action cells.
Run them in order with the pinned notebook kernel. **Action cell 2 fits the
BoW/TF-IDF vectorizers and must be run manually.** It builds full-corpus sparse
matrices for description only; later classifier fitting must use training-only
vocabularies. The next cells show manual natural-log TF-IDF arithmetic for a
real ticket, five highest-scoring terms, tables and graphs. Replace the text
between `C2-RESULTS:START` and `C2-RESULTS:END` in `docs/text_report.md` with
the complete block printed by action cell 4, then save and review the notebook.
Completed the manual C2 run and reviewed both saved **900 × 174** matrices,
**95.984674%** sparsity, manual TF-IDF arithmetic and both graphs. No vectorizer
fitting was repeated during the review.

Completed `notebooks/13_part_c3_class_balance.ipynb` with three action cells and
no fitting. All six original categories contain **150 tickets each** out of 900.
Run the notebook to review the table and graph, then copy action cell 3's complete
printed block between `C3-RESULTS:START` and `C3-RESULTS:END` in
`docs/text_report.md`. Reviewed the saved table, graph and pasted block; C3
passes. C4 classifier preparation remains the next authorized step.

### C4: manual TF-IDF classifier training

Prepared `notebooks/14_part_c4_tfidf_classifier.ipynb` with four action cells:
inspect the fixed 720/180 stratified split; manually fit fresh training-only
TF-IDF and logistic regression; inspect per-class metrics, macro-F1 and the full
confusion matrix with graphs; then explicitly export/reload and print evidence.
**Run action cell 2 manually when reproducing training.** Check the required
macro-F1 >= 0.85 from the actual result; the completed run is summarized below.

After reviewing results, set `SAVE_ARTIFACTS=True` in action cell 4 to create
`models/ticket_tfidf_v1.pkl` and its saved ticket-split contract. Existing files
are protected from overwrite. Paste the full printed block between the
`C4-RESULTS:START` and `C4-RESULTS:END` markers in `docs/text_report.md`, then
save the notebook for review. Completed the manual run/export and reviewed the
saved model and graphs without refitting: **macro-F1 0.9498525082**, 791 features,
and 30 test tickets in each class. C4 passes. Keep C5/C6 separate from this task.

### C5: MiniLM embeddings and manual PyTorch training

Prepared `notebooks/15_part_c5_embedding_mlp.ipynb` with four action cells.
Cell 1 loads C4's exact saved split. **Run cell 2 manually:** it explicitly
permits the first free MiniLM download, encodes lightly cleaned unstemmed text
into 384 columns, then trains a 384 → 128 → 6 ReLU/dropout network for 100
epochs on CPU. The shared loader defaults to offline cache reuse outside this
explicit step. No encoder downloads or real training occurred in verification.

Cell 3 reports the actual ten-epoch loss log, train/test evaluation and six-class
metrics/graphs. After review, **set `SAVE_ARTIFACTS=True` in cell 4** to save
`models/ticket_mlp_v1.pt` and its JSON metadata, verify reload agreement and print
the complete report block. Paste it between `C5-RESULTS:START` and
`C5-RESULTS:END` in `docs/text_report.md`, then save the notebook. C5 metrics
and artifacts were reviewed after the manual run: **macro-F1 0.9778657652**,
four test errors, 900 × 384 embeddings and ten recorded loss points. C5 passes;
C6 comparison/routing is a separate next step.

### C6: saved-model comparison, errors and routing

Prepared `notebooks/16_part_c6_comparison_and_routing.ipynb` with four action
cells and no fitting/downloads. Compare both models on the same 180 test IDs,
review the graph and five distinct wrong tickets with likely causes, then
preview the prescribed late-delivery message through the selected model.
Selection uses highest test macro-F1 as the brief's explicit exception; exact
ties prefer TF-IDF. Confidence is a model probability, not calibrated certainty.

After review, **set `SAVE_ROUTING=True` in cell 4** to save
`models/ticket_routing.json`, check `src.text.classify_ticket(text)` and print
the complete report block. Paste it between `C6-RESULTS:START` and
`C6-RESULTS:END` in `docs/text_report.md`, then save the notebook for the Part C
gate review. Existing choices are protected from replacement; policy retrieval
remains outside this C6 task.

## Setup

Use Docker Desktop with the WSL 2 backend and Linux containers on Windows. Installed these prerequisites manually. Start Docker Desktop before using the
commands below. Docker is the canonical environment for future experiments; the
native route is also supported for reproduction.

An **image** packages Python and dependencies; a **container** runs a command
using that image. `Dockerfile` is the build recipe, and `compose.yaml` describes
the single `care` service. No ports are published before Part F.

The Dockerfile instructions have these purposes:

- `FROM` selects official Python 3.11.18 on Debian Bookworm, pinned by digest so
  the underlying image cannot silently change.
- `ENV` disables bytecode writes, flushes Python output immediately, sets the
  embedding cache location, and hides CUDA devices.
- `WORKDIR /app` sets the command working directory.
- `COPY requirements.txt` followed by `RUN` installs exact approved package
  versions and checks dependency consistency. This layer is reusable when only
  application source changes.
- `COPY . .` adds the project, excluding `.dockerignore` entries such as
  secrets, the native environment, Git metadata and downloaded caches.
- `CMD` defaults to printing Python's version; no unfinished API is launched.

Compose **bind-mounts** this repository at `/app`: files written there remain on
Windows after a container exits. The **named volume** `embedding_cache` persists
the shared Hugging Face cache at `/cache/huggingface`. Model downloads belong to
later phases; no transformer weights are committed.

`requirements.txt` selects official CPU PyTorch wheels. Linux uses
`xgboost-cpu`, while native Windows uses `xgboost` at the same version; both
expose the `xgboost` module. No GPU is required. Sentence Transformers and
Transformers are pinned together to a compatible 3.x/4.x combination. No LLM
service is used.

## How to reproduce

Use the following PowerShell commands from the repository root to reproduce
and verify the setup:

```powershell
docker --version
docker compose version
docker info
docker compose config --quiet
docker compose build care
docker compose run --rm care python --version
docker compose run --rm care python -m pip check
```

The first three inspect the installation and running Engine. `config --quiet`
validates Compose without starting a container. `build care` downloads the base
and packages on the first run and creates the image locally. `run --rm` creates
a disposable container, executes the command and removes that container after
exit; repository files and the named cache volume survive. `pip check` checks
installed dependency requirements, while import checks are recorded separately
in the initialization report.

For native Windows reproduction, create an isolated environment and install the
same requirements without activating it or changing PowerShell execution policy:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
$env:HF_HOME = Join-Path (Get-Location) ".cache/huggingface"
```

`HF_HOME` places the native embedding cache in an ignored, writable project
directory for this PowerShell session. It does not download a model. Native
Linux/macOS uses `python3.11 -m venv .venv`, `.venv/bin/python`, and
`export HF_HOME="$PWD/.cache/huggingface"`. Those host platforms have not been
tested.

Rebuild the image after dependency or Dockerfile changes. Bind-mounted Python
source edits ordinarily need only a new command/container, not an image rebuild.
No persistent application service is started yet, so nothing needs stopping. Do not use volume deletion or Docker pruning commands as routine cleanup.

### Part A: ordered reproduction

Canonical raw files are already present in `data/raw/`. **Do not regenerate
over them.** To reproduce the entire Part A pipeline in temporary directories,
including the unchanged generator, run:

```powershell
docker compose run --rm care python -m pytest -q tests/test_part_a_reproduction.py
```

The reproduction check generates fresh raw files in an isolated temporary root,
compares them against the canonical originals, then runs all Part A stages in
that temporary root and compares the processed tables. Linux raw CSVs are
checked byte for byte. Native Windows CSV/policy text may use CRLF, so native
checks also compare parsed data and normalized policy text. Canonical files are
not modified.

For first-time generation in an empty scaffold only, the command used was
`docker compose run --rm care python src/generate_data.py`. It creates
`orders.csv`, `tickets.csv`, and `policies.md` under `data/raw/` with seed 2604.
The supplied generator intentionally executes when invoked; it has not been
reformatted or edited. `.gitattributes` preserves its original bytes and the raw
file bytes across Git checkouts.

With canonical raw data present, regenerate derived outputs in this order:

```powershell
docker compose run --rm care python -m scripts.part_a audit
docker compose run --rm care python -m scripts.part_a eda
docker compose run --rm care python -m scripts.part_a clean
docker compose run --rm care python -m scripts.part_a features
docker compose run --rm care python -m pytest -q
```

`audit` writes `docs/data_audit.md`; `eda` writes `docs/eda_findings.md`;
`clean` writes `data/processed/orders_clean.csv` and `cleaning_metadata.json`;
`features` reads that clean CSV and writes `orders_features.csv`.
`python -m scripts.part_a all` is the equivalent ordered run. The runner checks
raw hashes before/after processing and never writes to `data/raw/`. Narrative
explanations are versioned with the report generator. The gate audit is recorded
separately.

The corresponding verified native Windows commands are:

```powershell
.\.venv\Scripts\python.exe -m scripts.part_a audit
.\.venv\Scripts\python.exe -m scripts.part_a eda
.\.venv\Scripts\python.exe -m scripts.part_a clean
.\.venv\Scripts\python.exe -m scripts.part_a features
.\.venv\Scripts\python.exe -m pytest -q
```

Docker is the canonical source of the committed reports and metadata. The native
test suite verifies raw regeneration and the complete processing CLI in
temporary directories, so native verification does not replace canonical runtime
metadata. Both environments use NumPy 2.4.6 and pandas 3.1.1. Cleaned CSV dates
serialize as YYYY-MM-DD and are parsed explicitly by the shared feature
function.

Part A measured output is **4000 clean rows × 22 columns**, zero missing cells,
4000 unique order IDs, and **4000 feature rows × 44 columns**. The deduplicated
refund rate is **10.675%**. All **410 IQR-flagged** orders, including eight
injected extremes, are retained. These are data findings, not trained-model
metrics.

The implementation order is Initialization → Part A → Part B → Part C → Part D →
Part E → Part F → final verification. Complete each phase gate before starting
the next phase. B1 clustering and the B3 logistic baseline were trained
manually; no embedding download, agent or API has been implemented yet.

### Runnable learning notebooks

Open `notebooks/01_part_a_walkthrough.ipynb` in a notebook editor, select the
repository's `.venv` Python 3.11 interpreter (CareRelay), and use **Run All** or
run the cells from top to bottom. It covers raw inputs, audit, EDA, cleaning and
features using the existing `src/` functions, with concise output
interpretation. Its saved outputs were produced by running all 18 code cells
successfully.

The notebook reads existing data and works in memory; it does not regenerate raw
files, save over artifacts, train a model, or replace the formal pytest suite.
Notebook-only kernel support has already been installed in this checkout. For a
fresh native environment, install the separately approved optional requirements:

```powershell
.\.venv\Scripts\python.exe -m pip install -r notebooks/requirements.txt
```

This file includes the existing runtime pins, `ipykernel==6.30.1` and the
approved notebook-only `matplotlib==3.10.8`. Matplotlib is installed in the
native .venv; it is not added to the Docker/runtime requirements. Graph helpers
live in `notebooks/comparison_plots.py`. The main runtime requirements and
Docker setup are unchanged. Select `.venv` as the kernel; the notebook's setup
cell displays the actual Python/NumPy/pandas versions. Future phases proceed one
sub-part at a time with matching runnable examples.

## Repository layout

```text
swiggy-care-copilot/
├── README.md
├── .gitignore
├── .dockerignore
├── .gitattributes
├── requirements.txt
├── Dockerfile
├── compose.yaml
├── data/
│   ├── raw/                         # orders.csv, tickets.csv, policies.md
│   └── processed/                   # clean/features CSVs and cleaning metadata
├── docs/
│   ├── initialization_report.md
│   ├── data_audit.md
│   ├── eda_findings.md
│   └── part_a_verification.md
├── models/
├── notebooks/
│   ├── 01_part_a_walkthrough.ipynb  # read-only learning examples and real outputs
│   └── requirements.txt           # optional native notebook kernel
├── prompts/
├── src/
│   ├── __init__.py
│   ├── generate_data.py             # exact supplied generator
│   ├── data.py
│   └── features.py
├── scripts/
│   └── part_a.py                    # ordered reports and preprocessing CLI
└── tests/                          # data, features and isolated reproduction
```

Empty directories are tracked with `.gitkeep`; they contain no fabricated data
or model artifacts. Required modules and reports will be added in their owning
phases. The development instructions, plan, and project skills remain in the
parent workspace outside this submission repository, as specified in the workspace instructions.

## Versions used

Observed during inspection on 8 December 2026:

| Tool                | Observed version or status                                      |
| ------------------- | --------------------------------------------------------------- |
| Windows             | Reported OS version 10.0.26300                                  |
| PowerShell          | 7.7.0 Core                                                      |
| Python              | Native 3.11.9; container base pinned to 3.11.18                 |
| pip                 | Native Python 3.11 starts with 24.0                             |
| Git                 | 2.50.1.windows.1                                                |
| Docker CLI / Engine | 29.10.1; Linux Engine reachable                                 |
| Docker Desktop      | 4.102.0                                                         |
| Docker Compose      | 5.8.1                                                           |
| WSL                 | 3.0.5.0 from the output; running Engine uses a WSL 2 kernel     |
| Project packages    | Exact direct pins in `requirements.txt`; verification in report |

Part A uses Docker Python **3.11.18**, NumPy **2.4.6**, and pandas **3.1.1**.
Native verification uses Python **3.11.9** with the same library pins. All
reference counts and the five named scenario orders match the brief despite the
NumPy version difference. Raw data and processed tables reproduce in both tested
environments. B1 was trained manually in native Python 3.11.9; its saved pipeline
and mapping were verified without fitting in Docker. Bitwise equality of
independently trained models across platforms is not assumed.

Work through this project one sub-part at a time, using runnable notebooks to
document the implementation, purpose and meaning of the outputs. Keep the
discussion focused on the workflow rather than repeating theory. Run and
review the notebook before implementing the next sub-part. From B8 onward, keep notebooks to roughly three or four action steps/cells, with short
explanations of what happens and why it matters. Keep the required grading
evidence complete in the reports without repeating theory or earlier phases.
From B3 onward, every comparison of results or models should include appropriate
graphs alongside its measured table. Keep graphs in notebooks as learning
aids; the graded Markdown reports retain the full numerical tables and
explanations. Graphs must use saved predictions or actual run outputs and must
never trigger model fitting. Finish reviewing each sub-part before continuing.
Keep reusable logic in `src/`, automated tests in `tests/`, and graded reports
in `docs/`; notebooks contain explanation/demo code only.

Review the complete intended change set before staging and committing. Keep
commits separate from remote publication and review the implementation before
committing.

Document implementation choices, experiments and results using concise action
statements, such as “Removed stop words.” Rephrase sentences where omitting the
subject would make the meaning unclear. Apply the same style to reports,
notebook explanations, printed report text, docstrings and comments.

## Part C workflow

Built a ticket router: a complaint enters and one of six care categories comes
out, together with the selected model's confidence. C1–C3 prepare and describe
the data; C4 and C5 build two alternative classifiers; C6 compares them and
selects the routing path.

```mermaid
flowchart TD
    A["900 labelled tickets"] --> B["C1: Clean text<br/>Stemmed and lightly cleaned forms"]
    B --> C["C2: Describe all 900 tickets<br/>BoW, TF-IDF and manual arithmetic"]
    A --> D["C3: Check class balance<br/>150 tickets in each category"]
    B --> S["One fixed stratified split<br/>720 training / 180 test tickets"]
    D -. "Preserve class proportions" .-> S
    S --> L["C4: Stemmed text → fresh TF-IDF<br/>Train logistic regression on 720"]
    S --> M["C5: Lightly cleaned text → frozen MiniLM<br/>Train a small MLP on 720"]
    L --> V["C6: Compare on the same 180 test tickets<br/>Inspect five distinct mistakes"]
    M --> V
    V --> R["Select MLP and save routing choice"]
    R --> N["New ticket → category and confidence"]
```

The C2 all-ticket matrices are descriptive evidence. C4 fits a fresh vectorizer
on training tickets only, preventing test vocabulary/IDF leakage. C4 and C5
are alternatives, rather than successive stages of one model. C5 keeps the
pretrained MiniLM encoder frozen and trains only the small 384 → 128 → 6
network. C6 selects MLP by the required held-out comparison: four errors versus
nine for TF-IDF. Reviewed those four errors plus one distinct TF-IDF error.

The final inference path is: lightly clean a new message → cached MiniLM
384-dimensional embedding → saved MLP → category and softmax confidence.
Confidence is not a calibrated guarantee. Full evidence and limitations are in
[the text report](docs/text_report.md#part-c-completion-gate).
