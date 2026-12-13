# Swiggy Care Copilot — CareRelay

## Overview

CareRelay combines refund-risk modelling, customer segmentation, ticket
classification, policy retrieval and a deterministic care agent with memory.
The project uses the supplied synthetic orders, tickets and policy handbook.
It runs locally on CPU without a paid API or external LLM.

Parts A–E are complete. Part F's API is implemented; its live health response is verified.
F3's twenty-order parity checks and warm 100-call/4,000-row benchmark are recorded.
The failed F2 HTTP run is documented and its missing embedding cache was restored;
a successful HTTP rerun and the Part F gate remain pending.

| Result                                 | Measured value                              |
| -------------------------------------- | ------------------------------------------- |
| Clean orders / customers               | 4,000 / 1,048                               |
| Customer segments                      | K=3; silhouette 0.700049                    |
| Refund champion                        | Tuned XGBoost; training CV ROC AUC 0.772457 |
| Champion test ROC AUC / F1 at 0.5      | 0.792793 / 0.361905                         |
| Operational risk threshold / test cost | 0.2 / INR 6,465                             |
| TF-IDF/logistic regression macro-F1    | 0.949853                                    |
| MiniLM/MLP macro-F1                    | 0.977866                                    |
| Section retrieval hit@1 / hit@3        | 10/12 / 11/12                               |
| Unrelated policy refusals              | 3/3 on the supplied questions               |
| Agent scenarios                        | 8/8 on the supplied scenarios               |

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

Reproduce F3's saved-model parity checks and warm benchmark with either command:

```powershell
docker compose run --rm care python -m src.api_evaluation benchmark
.\.venv\Scripts\python.exe -m src.api_evaluation benchmark
```

Each command checks twenty fixed orders, warms both inference paths, then times
100 single predictions and one 4,000-row batch including CSV I/O. It prints the
F3 evidence block for `docs/api_log.md` and leaves fitted artifacts unchanged.
The recorded run used native Python; Docker timings must be measured separately.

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
