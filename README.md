# Swiggy Care Copilot — CareRelay

## Overview

CareRelay combines refund-risk modelling, customer segmentation, ticket
classification, policy retrieval and a deterministic care agent with memory.
The project uses the supplied synthetic orders, tickets and policy handbook.
It runs locally on CPU without a paid API or external LLM.

Parts A–F implement the complete local workflow. Reports contain measured model
results, policy evaluations, conversation traces and local API evidence.

Complete methods, numerical tables and interpretations are in the reports below.
The results describe small synthetic benchmarks, not performance on real care
requests. Risk features include post-delivery information. High-risk flags require
human review; the agent does not approve refunds or issue payments.

## Setup

Use Python 3.11 or the pinned Docker image. From the repository root:

```powershell
docker compose build care
docker compose run --rm care python -m pip check
```

The `care` service mounts the repository at `/app` and keeps downloaded MiniLM
weights in the `embedding_cache` volume. The project uses CPU PyTorch. API
serving publishes port 8000 only on host loopback.

For native Windows execution:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:HF_HOME = Join-Path (Get-Location) ".cache/huggingface"
```

The embedding model is `sentence-transformers/all-MiniLM-L6-v2`, revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, with 384 output dimensions. A cached
copy is required for ticket MLP inference, policy retrieval and vector memory.
The explicit first-time download call is:

```python
from src.embeddings import get_embedding_model
get_embedding_model(
    revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    allow_download=True,
)
```

Subsequent inference uses the local cache. Package versions are pinned in
`requirements.txt`; notebooks have a separate optional requirements file.

The native cache and Docker's `embedding_cache` volume are separate. Before the
first Docker text, retrieval or agent call, populate its cache explicitly:

```powershell
docker compose run --rm care python -c "from src.embeddings import get_embedding_model; get_embedding_model(revision='1110a243fdf4706b3f48f1d95db1a4f5529b4d41', allow_download=True)"
```

This one-time provisioning call may download the free pinned weights. Later
inference uses local files only. A populated native cache alone does not make
the weights available inside Docker. Verify offline Docker loading with:

```powershell
docker compose run --rm care python -c "from src.embeddings import get_embedding_model; print(get_embedding_model(revision='1110a243fdf4706b3f48f1d95db1a4f5529b4d41').get_sentence_embedding_dimension())"
```

The expected dimension is 384. Missing cached weights produce an artifact error;
the risk-only health check does not test these dependencies.

Start the local API in a dedicated terminal from the repository root:

```powershell
docker compose up care
```

The existing image reads source changes through the bind mount; rebuild when
the Dockerfile or dependencies change. One Uvicorn worker listens inside the
container on `0.0.0.0:8000`; host access is restricted to `127.0.0.1:8000`.
For native serving in the pinned environment:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000 --workers 1
```

Open `http://127.0.0.1:8000/docs` for the request schemas. The four application
routes are `GET /health` and `POST /predict-risk`, `/triage`, `/ask`.
Risk requests contain all cleaned fields except the target. Triage accepts
`{"text":"my order is late"}`; ask accepts
`{"message":"My order ORD000266 was late.","session_id":"care-demo"}`.
Reuse that session ID for a follow-up. Sessions are process-local, reset on
restart and cannot be shared across workers. Stop the server with Ctrl+C.

## How to reproduce

### Interactive terminal demonstration

After completing Setup, run one file from the repository root:

```powershell
.\.venv\Scripts\python.exe demo.py
```

On Linux/macOS use `.venv/bin/python demo.py`. With the prepared Docker image
and embedding cache, use `docker compose run --rm --no-deps care python demo.py`.
No API server is needed. The menu provides care chat, ticket classification and
risk lookup for existing synthetic order IDs. It calls the same saved inference
functions used by the API; it does not test HTTP transport or retrain models.

Choose **1** and enter `My order ORD000266 is late. Am I eligible for compensation?`
Then enter `What compensation do I get for the late order?` to check memory
without repeating the ID. Policy questions such as `How long do card refunds take?`
can be entered in the same chat. Enter `/back` to return to the menu and choose
**4** to inspect the last complete response, tool observations and memory metadata.
Choose **2** for ticket text, **3** for an order ID, **5** to reset memory or **0**
to exit. Ctrl+C or end-of-input also exits. Memory lasts only for this process.
The responder is deterministic and handbook-grounded; it is not a general chatbot.

### Reproduction checks

The repository includes the raw data, processed tables and fitted models.
Reproduce the raw-data and Part A pipeline in an isolated temporary directory:

```powershell
docker compose run --rm care python -m pytest -q tests/test_part_a_reproduction.py
```

For first-time generation in an empty data directory, the supplied command is
`python src/generate_data.py`. The seed is 2604. Keep the committed raw files
unchanged. With those inputs present, the ordered derived-data commands are:

```powershell
docker compose run --rm care python -m scripts.part_a audit
docker compose run --rm care python -m scripts.part_a eda
docker compose run --rm care python -m scripts.part_a clean
docker compose run --rm care python -m scripts.part_a features
```

The remaining experiment sequence uses the reusable Python functions below.
Fitting and export are explicit operations; imports do not train models. Saved
artifact helpers reject replacement of existing files. Use a separate working
copy with new output paths when repeating the training experiments.

| Order | Functions                                                                                                                                               | Outputs                                                                                  |
| ----- | ------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| B1    | `src.segments.build_customer_table`, `evaluate_k_values`, `fit_segmenter`, `save_segmentation`                                                          | K comparison, segment profiles, `segmenter.pkl`, customer mapping and `orders_model.csv` |
| B2    | `src.train.save_split_contract`, `load_fixed_split`, `select_model_features`                                                                            | Stratified 3,200/800 split and ordered 36-feature schema                                 |
| B3–B4 | `fit_logistic_baseline`, `fit_ensemble_baselines`, `cross_validate_baselines`, `compare_baselines`                                                      | Fitted baselines, five-fold scores and test metrics                                      |
| B5–B6 | `make_tuning_searches`, `summarize_tuning`, `select_tuning_models`, `threshold_cost_table`, `save_threshold_selection`                                  | Search results, CV champion and operating threshold                                      |
| B7–B9 | `fit_regularization_models`, `forest_permutation_report`, `city_tier_fairness`, `src.predict.save_model_versions`                                       | Interpretation, fairness results, versioned models and registry                          |
| C1–C4 | `src.text.preprocess`, `fit_descriptive_text_matrices`, `tfidf_manual`, `split_tickets`, `fit_ticket_classifier`, `save_ticket_classifier`              | Text features, manual arithmetic and `ticket_tfidf_v1.pkl`                               |
| C5–C6 | `src.ticket_mlp.prepare_ticket_mlp_data`, `train_ticket_mlp`, `save_ticket_mlp`; `src.ticket_routing.compare_ticket_classifiers`, `save_ticket_routing` | MLP weights, classifier comparison and saved routing choice                              |
| D     | `src.policy_chunks.section_chunks`, `fixed_chunks`; `src.rag.build_store`, `save_store`; `src.rag_refusal.calibrate_refusal`, `evaluate_answers`        | Policy store, retrieval results and refusal calibration                                  |
| E     | `src.agent_evaluation.scripted_evidence`, `scenario_evidence`                                                                                           | Twelve-turn conversation and eight fresh-session scenarios                               |

The ordered direct Python recipes in [docs/reproduction.md](docs/reproduction.md)
specify B–E fitting, exports and report tables without requiring notebook execution.
Run fitting recipes manually in a separate working copy; the committed fitted
artifacts support prediction-only reproduction in the current repository.

Parts B and C use seed 42 and fixed stratified splits. Refund selection uses
training CV; the assignment's threshold-cost choice and ticket-routing choice
use test results and are disclosed in their reports. Model/scaler fitting,
searches and neural training were not repeated during saved-artifact verification.

The committed models support direct inference:

```powershell
docker compose run --rm care python -c "from src.data import read_orders; from src.predict import predict_one; print(predict_one(read_orders('data/processed/orders_clean.csv').iloc[0].to_dict()))"
docker compose run --rm care python -c "from src.text import classify_ticket; print(classify_ticket('my order has not arrived and it is late'))"
docker compose run --rm care python -c "from src.llm import answer; print(answer('How long does a card refund take?'))"
docker compose run --rm care python -m pytest -q
```

For native execution, use `.\.venv\Scripts\python.exe` in place of the Docker
command. The tests use temporary paths and stand-ins for fitting paths; they do
not retrain the committed models.

With the Docker server running, collect Part F evidence from another terminal:

```powershell
docker compose exec -T care python -m src.api_evaluation health --mode native --startup-command "docker compose up care"
docker compose exec -T care python -m src.api_evaluation requests --mode native --startup-command "docker compose up care"
docker compose run --rm care python -m src.api_evaluation benchmark
```

Here `--mode native` inspects the current Python process inside the container,
which shares the server environment; the startup command still identifies
Docker serving. For a native server started with the command in Setup, use:

```powershell
.\.venv\Scripts\python.exe -m src.api_evaluation health --mode native --startup-command ".\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000 --workers 1"
.\.venv\Scripts\python.exe -m src.api_evaluation requests --mode native --startup-command ".\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000 --workers 1"
.\.venv\Scripts\python.exe -m src.api_evaluation benchmark
```

The recorded F3 timings used native Windows Python. Treat Docker benchmark
timings as a separate measurement. The commands print complete
F1/F2/F3 report blocks for `docs/api_log.md`; no report is silently replaced.
The benchmark uses temporary CSV files, not the canonical inputs or models.
Narrative interpretations remain versioned text; numerical reports are derived
from the measured outputs.

## Repository layout

| Path                       | Contents                                                            |
| -------------------------- | ------------------------------------------------------------------- |
| `data/raw/`                | Supplied synthetic orders, tickets and handbook                     |
| `data/processed/`          | Cleaned features, segments, split metadata and policy vectors       |
| `src/`                     | Data processing, training, inference, retrieval, agent and memory   |
| `models/`                  | Fitted artifacts, metadata and `model_registry.md`                  |
| `prompts/system_prompt.md` | Required grounded prompt and examples                               |
| `docs/data_audit.md`       | Raw statistics, cleaning decisions and feature definitions          |
| `docs/eda_findings.md`     | Distribution summaries, outliers, correlations and group rates      |
| `docs/modelling_report.md` | Segmentation, baselines, tuning, costs, interpretation and fairness |
| `docs/text_report.md`      | Text preprocessing, classifier metrics and error analysis           |
| `docs/rag_report.md`       | Chunking, retrieval comparison, grounded answers and refusals       |
| `docs/agent_report.md`     | Tools, routing, memory, transcript and scenarios                    |
| `app.py`                   | Validated local FastAPI routes and process-local session memory     |
| `src/api_evaluation.py`    | Explicit live HTTP capture, numeric parity and warm benchmark       |
| `docs/api_log.md`          | Local HTTP requests, session behaviour, parity and measured timings |
| `docs/reproduction.md`     | Ordered direct Python reproduction recipes                          |
| `tests/`                   | Automated contract and evidence checks                              |
| `scripts/part_a.py`        | Ordered Part A report/data generation                               |
| `notebooks/`               | Supporting experiments and plots; report evidence is self-contained |

## Versions used

| Component                            | Version                       |
| ------------------------------------ | ----------------------------- |
| Python                               | 3.11.9 native; 3.11.18 Docker |
| NumPy / pandas                       | 2.4.6 / 3.1.1                 |
| scikit-learn / XGBoost / joblib      | 1.9.1 / 3.2.0 / 1.6.0         |
| NLTK                                 | 3.10.4                        |
| PyTorch                              | 2.9.1+cpu                     |
| Sentence Transformers / Transformers | 3.4.1 / 4.48.3                |
| Docker Engine / Compose              | 29.10.1 / 5.8.1               |

The supplied brief names NumPy 2.5.5. The recorded 2.4.6 environment reproduced
the reference counts and named orders. Linux and Windows use the same package
versions; Linux installs `xgboost-cpu` and Windows installs `xgboost`. Independently
trained model bytes are not assumed identical across platforms.

## Results summary

| Evaluation                               | Measured result                                              | Split / selection context                                                                  |
| ---------------------------------------- | ------------------------------------------------------------ | ------------------------------------------------------------------------------------------ |
| Cleaned orders / customers               | 4,000 / 1,048                                                | Supplied synthetic data after Part A cleaning                                              |
| Customer segmentation                    | K=3; silhouette 0.700049                                     | Prescribed all-data segmentation simplification                                            |
| Agent scenarios                          | 8/8                                                          | Eight supplied fresh-session scenarios                                                     |
| Tuned XGBoost v2 training CV ROC AUC     | 0.772457 ± 0.026233                                          | Five stratified folds on 3,200 training orders; champion selected by CV                    |
| v2 test ROC AUC                          | 0.792793                                                     | Fixed 800-order holdout                                                                    |
| v2 precision / recall / F1               | 0.950000 / 0.223529 / 0.361905                               | Threshold 0.5; registry comparison                                                         |
| v2 precision / recall / F1               | 0.360360 / 0.470588 / 0.408163                               | Operational threshold 0.2; selected using test cost                                        |
| v2 test cost                             | INR 6,465                                                    | Threshold 0.2; 71 FP × INR 15 + 45 FN × INR 120                                            |
| TF-IDF/logistic regression macro-F1      | 0.949853                                                     | Fixed stratified 180-ticket test set                                                       |
| MiniLM/MLP macro-F1                      | 0.977866                                                     | Same test set; chosen router by test comparison                                            |
| Semantic section retrieval hit@1 / hit@3 | 10/12 (83.333333%) / 11/12 (91.666667%)                      | Twelve prescribed policy questions                                                         |
| Semantic fixed retrieval hit@1 / hit@3   | 10/12 (83.333333%) / 11/12 (91.666667%)                      | Same questions; source-offset overlap criterion                                            |
| Keyword section retrieval hit@1 / hit@3  | 5/12 (41.666667%) / 8/12 (66.666667%)                        | Same questions; distinct matching keywords                                                 |
| Grounded answer / refusal evaluation     | 10/12 correct policy citations; 3/3 exact unrelated refusals | Zero in-scope false refusals; two wrong-policy answers; cutoff selected on these questions |

Source evidence: [B5–B8](docs/modelling_report.md), [C4–C6](docs/text_report.md)
and [D4–D6](docs/rag_report.md). These are recorded experiment results;
training was not repeated during Part F preparation. The [Part F report](docs/api_log.md)
contains the successful local HTTP run, earlier cache diagnosis and measured batch timings.

## Model card

CareRelay supports synthetic educational care triage, policy lookup and
post-delivery refund-risk review. It uses the supplied seed-2604 generator,
4,000 cleaned orders, 900 templated tickets and twelve handbook policies.
It contains no real Swiggy customer data. It is not validated for production.
The serving artifact is tuned XGBoost v2, with 36 saved features and the
operational `>= 0.2` flag; v1 preserves the best untuned logistic baseline.
The results and thresholds above describe different evaluation decisions and
must not be treated as calibrated confidence in individual outcomes.

At threshold 0.2, B8 found the following city-tier outcomes:

| Group  | Orders / actual refunds | Flagged share | Recall   | Precision | False-positive rate |
| ------ | ----------------------- | ------------- | -------- | --------- | ------------------- |
| Metro  | 634 / 67                | 0.124606      | 0.447761 | 0.379747  | 0.086420            |
| Tier-2 | 166 / 18                | 0.192771      | 0.555556 | 0.312500  | 0.148649            |

The absolute recall gap is 10.779436 percentage points, exceeding the
illustrative 10-point review tolerance. The Tier-2 estimate has only 18
positives. Fairness across other demographics remains untested; this is not
an all-group fairness assessment. Collect more representative labelled data
and target at least 100 positives per group before a more stable review.

Known limitations include synthetic orders and templated tickets, intentional
all-data cleaning and customer segmentation, 468 customers shared across
order-level train/test splits, imbalanced refund labels and actual delivery
time as an input. The score therefore supports post-delivery review, not a
claim to predict future delays. Test-based threshold and ticket-router selection
can be optimistic. The RAG refusal threshold was evaluated on its calibration
questions; correct citations do not guarantee applicability. The deterministic
mock copies supplied evidence rather than generating open-ended answers.
Unknown customers cannot be assigned a fitted segment automatically. In-memory
sessions reset on restart; there is no durable or multi-worker session store.

High-risk flags request human review. P12 requires manual review before
automatic rejection; the project does not reject refunds, authorize them or
issue payments. Compensation outputs calculate synthetic P01 eligibility only.
This oversight rule is documented and reflected in output descriptions; no
real human-review workflow or payment integration is implemented.

## Monitoring and retraining

The following is a proposed written monitoring policy, not an implemented
monitoring system. Triggers are illustrative operational choices requiring
validation on representative data. Freeze a reviewed baseline from four
consecutive sufficiently populated weeks; compare later weekly windows with
that baseline. Missing labels delay evaluation rather than count as negatives.

| Signal                                 | Window and minimum sample                                                             | Numerical trigger                                                                      | Proposed action                                                                                              |
| -------------------------------------- | ------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| Observed refund rate                   | Weekly completed orders; ≥200 labelled orders per week                                | Absolute change ≥5 percentage points for two consecutive eligible weeks                | Check label delays and policy changes; collect representative new labels and assess retraining               |
| Delivery delay distribution            | Weekly completed orders; ≥200 orders                                                  | Median signed delay changes by ≥10 minutes for two consecutive eligible weeks          | Investigate data/service changes; evaluate drift and retrain if labelled performance deteriorates            |
| Ticket category mix                    | Weekly tickets; ≥200 tickets                                                          | Any category share changes by ≥10 percentage points for two consecutive eligible weeks | Review a labelled sample for routing errors and new intent coverage before retraining                        |
| Ticket routing quality                 | Weekly reviewed labels; ≥120 tickets and ≥20 per category                             | Macro-F1 drops ≥0.05 below 0.977866 in two eligible weeks                              | Audit errors and label quality; retrain only on new representative labels                                    |
| City-tier recall / false-positive gaps | Rolling four weeks; ≥200 labelled orders, ≥100 positives and ≥100 negatives per group | Absolute recall or FPR gap >10 percentage points                                       | Investigate group errors; collect underrepresented labels and reassess on fresh holdout; retain human review |

If sample minima are unmet, extend the window and report insufficient evidence.
Investigate a trigger before retraining. Keep the original holdout fixed for
historical comparison, evaluate any candidate on a fresh representative holdout
and reassess calibration, cost and subgroup metrics. Require human approval
before replacing a version; retain the previous artifact for rollback.

## Versioning

Git tracks source, configuration, pinned requirements, tests, reports, small
synthetic raw/processed data and the required fitted artifacts in this assignment.
All grading evidence remains in this repository, including both risk models,
the ticket models, customer segments, policy store and model registry.
Downloaded embedding caches and local environments remain excluded.

For larger future datasets and models, use DVC or equivalent artifact versioning
with content hashes and metadata tied to a Git commit; no such tool is installed
or required here. Code alone cannot recover an exact model without the matching
data version, split IDs, dependencies, seeds, hyperparameters and fitted
preprocessing. [models/model_registry.md](models/model_registry.md) records v1/v2
provenance, parameters, dates and test metrics at 0.5; serving uses 0.2.

## Responsible AI checklist

| Item                                    | Status  | Evidence or reason                                                                                                                                                          |
| --------------------------------------- | ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Data representativeness                 | not met | Synthetic orders and templated tickets do not establish representativeness for real customers; see Model card                                                               |
| Missing data and outliers handled       | met     | `docs/data_audit.md`: imputed rating/age with recorded medians, removed exact duplicates and flagged IQR outliers without deleting high-value evidence                      |
| Bias evaluated on all groups            | not met | `docs/modelling_report.md`, B8: only Metro/Tier-2 evaluated; recall gap exceeds review tolerance, other demographics untested                                               |
| Stability under cross-validation        | met     | `docs/modelling_report.md`, B4–B5: five-fold stratified training CV with means, standard deviations and overfitting gaps; no guarantee outside synthetic data               |
| Explainability                          | met     | `docs/modelling_report.md`, B7: logistic coefficients, forest importance and permutation analysis; `docs/agent_report.md`: explicit rules and inspectable tool traces       |
| Privacy                                 | met     | Supplied synthetic data only, local loopback serving, no external LLM or payment service; process-local sessions. No production privacy/authentication controls are claimed |
| Human oversight for high-risk decisions | not met | Rule documented in Model card and P12, with no automatic refund actions; operational human-review integration is absent                                                     |
| Continuous monitoring                   | not met | Monitoring and retraining is a written proposal; no monitoring jobs or alerts are implemented                                                                               |
