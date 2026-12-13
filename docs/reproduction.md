# Reproduction recipes

Run from a separate source-only working copy with empty `data/` and `models/`
directories when repeating fitting or generation. Preserve the submitted copy.
Use the pinned environment and cached MiniLM revision from README. The recipes
below are explicit manual operations; importing modules does not execute them.
Independent fitting can produce different model bytes across platforms.

From the submitted repository root, create a new working copy without existing
data, fitted artifacts, caches or Git metadata:

```powershell
$reproductionRoot = Join-Path (Split-Path (Get-Location) -Parent) "care-reproduction"
New-Item -ItemType Directory -Path $reproductionRoot -ErrorAction Stop
Copy-Item -LiteralPath @(
    "src", "scripts", "tests", "docs", "prompts", "notebooks",
    "app.py", "README.md", "requirements.txt", "Dockerfile", "compose.yaml",
    ".dockerignore", ".gitattributes"
) -Destination $reproductionRoot -Recurse
Set-Location $reproductionRoot
docker compose build care
```

Choose a different directory name if it already exists. Follow README Setup for
native execution and provision the pinned encoder in this copy's selected
environment before C or D. A new Compose project uses a separate cache volume.

## A — Supplied data and processed tables

In the fresh working copy only:

```powershell
docker compose run --rm care python src/generate_data.py
docker compose run --rm care python -m scripts.part_a audit
docker compose run --rm care python -m scripts.part_a eda
docker compose run --rm care python -m scripts.part_a clean
docker compose run --rm care python -m scripts.part_a features
```

For native execution, replace `docker compose run --rm care python` with
`.\.venv\Scripts\python.exe`. Outputs are the supplied files in `data/raw/`,
`docs/data_audit.md`, `docs/eda_findings.md`, `orders_clean.csv`,
`cleaning_metadata.json` and `orders_features.csv` under `data/processed/`.

## B — Segmentation, modelling and versions

Open an interactive Python session with
`docker compose run --rm -it care python`, or `.\.venv\Scripts\python.exe`
for native execution. Run the following Python blocks in order in the same
session. These blocks include fitting and must be run manually in the separate
working copy. Export helpers refuse replacement of existing model artifacts.

```python
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.part_a import markdown_table
from src.data import PROJECT_ROOT, read_orders, read_tickets
from src import segments, train, predict

orders = read_orders("data/processed/orders_features.csv")
customers = segments.build_customer_table(orders)
k_scores = segments.evaluate_k_values(customers)
print(markdown_table(k_scores))
# Preserve the recorded K=3 choice; inspect fresh results before a new choice.
segmenter, mapping = segments.fit_segmenter(customers, k=3)
print(markdown_table(segments.segment_profiles(orders, mapping)))
segments.save_segmentation(orders, mapping, segmenter)
orders = read_orders("data/processed/orders_model.csv")
train.save_split_contract(orders)
training, test = train.load_fixed_split(orders)
X_train = train.select_model_features(training)
X_test = train.select_model_features(test)
y_train = training.refund_requested.astype(int)
y_test = test.refund_requested.astype(int)
print(train.binary_classification_metrics(y_test, np.zeros(len(y_test))))
logistic = train.fit_logistic_baseline(X_train, y_train)
train.save_logistic_baseline(logistic, X_test, y_test)
fitted = {"logistic_regression": logistic}
fitted.update(train.fit_ensemble_baselines(X_train, y_train))
cv = train.cross_validate_baselines(X_train, y_train)
print(markdown_table(cv))
comparison = train.compare_baselines(fitted, cv, X_train, y_train, X_test, y_test)
print(markdown_table(comparison))
train.save_baseline_comparison(fitted, comparison, cv)
```

```python
searches = train.make_tuning_searches()
for search in searches.values():
    search.fit(X_train, y_train)
summary = train.summarize_tuning(searches, X_test, y_test)
selection = train.select_tuning_models(cv, searches)
print(markdown_table(summary))
train.save_tuning_results(searches, cv, summary)
champion = searches[selection["tuned_champion"]].best_estimator_
probabilities = train.positive_class_probabilities(champion, X_test)
costs = train.threshold_cost_table(y_test, probabilities)
print(markdown_table(costs))
threshold = train.select_risk_threshold(costs)
print(threshold)
train.save_threshold_selection(costs, selection["tuned_champion"])
regularized = train.fit_regularization_models(X_train, y_train)
regularization, coefficients = train.regularization_report(regularized)
print(markdown_table(regularization))
print(markdown_table(coefficients))
forest = fitted["random_forest"]
importance = train.forest_permutation_report(forest, X_test, y_test)
print(markdown_table(importance))
groups = train.city_tier_fairness(
    y_test, probabilities, test.city_tier, threshold["selected_threshold"]
)
print(markdown_table(groups))
print(markdown_table(train.fairness_gap_table(groups)))
print(predict.save_model_versions())
```

Outputs include `segmenter.pkl`, customer mapping, `orders_model.csv`, fixed split
and schema files, `logistic_baseline.pkl`, `baseline_comparison.pkl`,
`tuning_results.pkl`, `risk_threshold_selection.json`, both versioned models and
`models/model_registry.md`. B7 and B8 numerical evidence is retained directly in
`docs/modelling_report.md`; optional intermediate B7/B8 exports are not needed
for serving. Use the measured tables for the corresponding B1–B9 report sections,
retaining methods, interpretations, limitations and the test-selection disclosures.
Do not change the serving threshold without reviewing the newly measured cost
table and its compatibility with saved artifacts.

## C — Text classifiers and saved router

Continue in the same pinned Python session after B, with the cached encoder
available. Fitting here is an explicit manual reproduction operation.

```python
from src import text, ticket_mlp, ticket_routing

tickets = read_tickets("data/raw/tickets.csv")
examples = tickets.iloc[:5][["ticket_id", "ticket_text"]].copy()
examples["cleaned"] = examples.ticket_text.map(lambda value: " ".join(text.clean_text(value)))
examples["preprocessed"] = examples.ticket_text.map(lambda value: " ".join(text.preprocess(value)))
print(markdown_table(examples))
corpus = tickets.ticket_text.map(text.preprocess).tolist()
matrices = text.fit_descriptive_text_matrices(corpus)
print(markdown_table(pd.DataFrame([
    {"representation": name, **text.sparse_matrix_summary(item["matrix"])}
    for name, item in matrices.items()
])))
print(markdown_table(pd.DataFrame(text.ticket_class_balance(tickets.category.tolist()))))
print(text.manual_tfidf_details(corpus, 0, "refund"))
print(markdown_table(pd.DataFrame(text.top_manual_tfidf_terms(corpus, 0))))
train_tickets, test_tickets = text.split_tickets(tickets)
tfidf = text.fit_ticket_classifier(train_tickets)
text.save_ticket_classifier(tfidf, tickets)
tfidf_results = text.evaluate_ticket_classifier(tfidf, test_tickets)
print(markdown_table(tfidf_results["per_class"]))
print(markdown_table(tfidf_results["confusion"], index_name="actual_category"))
print("TF-IDF test macro-F1:", tfidf_results["macro_f1"])
data = ticket_mlp.prepare_ticket_mlp_data(
    tickets, allow_download=False,
    revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
)
run = ticket_mlp.train_ticket_mlp(data, epochs=100, verbose=True)
print(run["losses"])
mlp_test = ticket_mlp.evaluate_ticket_mlp(run["model"], data)
mlp_train = ticket_mlp.evaluate_ticket_mlp(run["model"], data, partition="train")
print(markdown_table(mlp_test["per_class"]))
print(markdown_table(mlp_test["confusion"], index_name="actual_category"))
print(markdown_table(pd.DataFrame([
    {"partition": name, "evaluation_loss": result["loss"], "macro_f1": result["macro_f1"]}
    for name, result in (("train", mlp_train), ("test", mlp_test))
])))
ticket_mlp.save_ticket_mlp(run, data)
results = ticket_routing.compare_ticket_classifiers(tickets)
table = ticket_routing.classifier_comparison(results)
print(markdown_table(table))
print(markdown_table(ticket_routing.select_ticket_errors(results)))
ticket_routing.save_ticket_routing(table)
```

Outputs are `ticket_tfidf_v1.pkl`, fixed ticket split and metadata,
`ticket_mlp_v1.pt`, its metadata/loss history and `ticket_routing.json`.
Use the preprocessing examples, manual TF-IDF values, class balance, both
per-class/confusion tables, losses and five actual errors in C1–C6 of
`docs/text_report.md`. Error interpretations remain authored text; they cannot
be inferred from a label alone. Router selection uses the prescribed test-set
comparison rather than an independent estimate.

## D — Policy store, retrieval and refusals

These calls reuse the cached encoder without model fitting. Continue in the
same session; stores and calibration exports must have new destinations.

```python
from src import policy_chunks, policy_vectors, rag, rag_evaluation, rag_refusal, llm

source = policy_chunks.read_handbook()
sections = policy_chunks.section_chunks(source)
fixed = policy_chunks.fixed_chunks(source)
print("Section/fixed chunk counts:", len(sections), len(fixed))
for chunk in fixed[1:4]:
    print(chunk["id"], chunk["start"], chunk["end"], repr(chunk["text"]))
store = rag.build_store(sections, source)
fixed_store = rag.build_store(fixed, source, revision=store["revision"])
rag.save_store(store)
cosine = policy_vectors.verify_cosine(
    np.array([chunk["vector"] for chunk in store["chunks"]]), pairs=24
)
print(markdown_table(pd.DataFrame(cosine["pairs"])))
print("Largest cosine difference:", repr(cosine["max_absolute_difference"]))
print(markdown_table(pd.DataFrame(rag.retrieve("When does an approved card refund arrive?", store=store))))
policy = next(chunk for chunk in store["chunks"] if chunk["id"] == "P05")
prompt = llm.build_prompt("A payment was deducted but no order appeared. What happens?", [policy], [])
print(prompt)
print(llm.mock_llm(prompt))
print(llm.mock_llm(llm.build_prompt("Unrelated question", [], [], context_sufficient=False)))
evaluation = rag_evaluation.evaluate_retrieval(store, fixed_store)
payload = {
    "store_source_sha256": store["source_sha256"],
    "revision": store["revision"],
    **evaluation,
}
destination = PROJECT_ROOT / "data/processed/policy_retrieval_evaluation.json"
with destination.open("x", encoding="utf-8") as output:
    json.dump(payload, output, indent=2, ensure_ascii=False, allow_nan=False)
    output.write("\n")
print(markdown_table(pd.DataFrame(evaluation["summary"])))
print(markdown_table(pd.DataFrame(evaluation["questions"])))
print(markdown_table(pd.DataFrame(evaluation["analysis"])))
calibration = rag_refusal.calibrate_refusal(store)
rag_refusal.save_calibration(calibration, llm.THRESHOLD_PATH)
answers = rag_refusal.evaluate_answers(store, calibration)
print(markdown_table(pd.DataFrame(answers["rows"])))
print({key: value for key, value in answers.items() if key != "rows"})
```

Outputs are `policy_store/sections.json`, `policy_retrieval_evaluation.json` and
`policy_store/refusal_threshold.json` under `data/processed/`. Retain chunk boundary
examples and cosine comparisons from `src.policy_vectors.cosine_sim`, prompt
demonstrations from `src.llm.build_prompt`/`mock_llm`, complete retrieval tables and
fifteen actual answers in D1–D7 of `docs/rag_report.md`. The report contains the
full original measured evidence and qualitative interpretations; it is not
automatically rewritten by a new run.

## E — Agent traces and memory

No fitting or exports are required. On the committed fitted artifacts, these
calls regenerate complete report blocks:

```python
from src import agent_evaluation as agent_eval, tool_evaluation

print(tool_evaluation.report_block("E1", tool_evaluation.tool_evidence()))

for part, collect in (
    ("E2", agent_eval.routing_evidence),
    ("E3", agent_eval.validation_evidence),
    ("E4", agent_eval.memory_evidence),
    ("E5", agent_eval.scripted_evidence),
    ("E6", agent_eval.scenario_evidence),
):
    print(agent_eval.report_block(part, collect()))
```

The outputs contain the complete conversation, recall scores, tool traces and
scenario decisions for `docs/agent_report.md`. The E7 rationale is versioned
prose, not a measured artifact.

## F — Local requests and prediction-only timing

Use the exact ordered native or Docker commands in README to start one worker,
collect `health`, collect `requests`, then run `benchmark`. `src.api_evaluation`
prints complete F1–F3 blocks for `docs/api_log.md`. Record the environment and
actual startup command. Update README results only from reviewed report values.
The model card, monitoring proposal, versioning explanation and responsible AI
judgments are versioned prose, not automatically generated performance claims.
