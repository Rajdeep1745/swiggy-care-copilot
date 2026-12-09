# Part B modelling report

## Status

The student completed the manual B1 segmentation run and recorded the measured
K comparison, chosen K and named segment profiles below. The notebook records
successful artifact export and reload checks. **All model fitting was performed
manually by the student.** B1, B2 and B3 verification passed on 9 December 2026.
The student completed the B2 notebook run, exported split membership and the
feature schema, and passed the notebook's reload checks. No model or scaler was
fitted during B2. The student completed B3 logistic/scaler fitting, evaluation
and baseline export; its saved metrics and training scaler statistics were
independently verified without refitting. B4–B9 have not started.

## B1: customer segmentation workflow

Use `notebooks/02_part_b1_customer_segmentation.ipynb` in order. It imports
`src/segments.py` and reads the existing Part A feature table without changing it.
One row per customer is validated before clustering; conflicting historical
attributes raise an error rather than being averaged away.

Only `orders_last_90d`, `avg_order_value_inr` and `customer_tenure_days` enter the
clustering matrix. A StandardScaler is fitted to the full customer table, then
K-Means evaluates K=2,3,4,5,6 with `random_state=42`, `n_init=10`. The student
chooses K using both inertia and silhouette, then explicitly fits the final
scaler/K-Means pipeline.

Customer means and distinct customer counts use one row per customer. Refund
rates use all orders in each segment; the target is used only for profiling,
never for clustering or choosing K. Cluster labels have no inherent ranking or
business meaning. The student assigns business names after reading the profiles.

### Results after manual run

### K comparison

| k   | inertia     | silhouette | inertia_drop_pct |
| --- | ----------- | ---------- | ---------------- |
| 2   | 1473.633819 | 0.533694   | NA               |
| 3   | 465.906147  | 0.700049   | 68.383859        |
| 4   | 362.447989  | 0.582470   | 22.205794        |
| 5   | 305.233051  | 0.577652   | 15.785696        |
| 6   | 260.350468  | 0.491857   | 14.704365        |

Chosen K: 3

K=3 was selected because inertia decreases by 68.38% from K=2 to K=3, while
subsequent reductions are much smaller. K=3 also achieves the highest silhouette
score, 0.700049, among the evaluated values. Together, these measures support
three well-separated groups without the additional fragmentation introduced by
larger K values.

### Segment profiles

| segment | customer_count | orders_last_90d | avg_order_value_inr | customer_tenure_days | order_count | refund_rate | business_name                        |
| ------- | -------------- | --------------- | ------------------- | -------------------- | ----------- | ----------- | ------------------------------------ |
| 0       | 366            | 2.221311        | 325.948087          | 60.986339            | 675         | 0.114074    | Low Frequency, Medium Value Customer |
| 1       | 412            | 14.004854       | 278.584951          | 704.572816           | 2605        | 0.099040    | High Frequency, Low Value Customer   |
| 2       | 270            | 5.122222        | 740.003704          | 510.992593           | 720         | 0.127778    | Low Frequency, High Value Customer   |

### Manual run environment and artifact checks

The manual experiment used the native project .venv with Python 3.11.9,
NumPy 2.4.6, pandas 3.1.1, scikit-learn 1.9.1 and joblib 1.6.0.

The three B1 artifacts were exported successfully: `orders_model.csv`,
`customer_segments.csv` and `segmenter.pkl`. The notebook's reload checks
confirmed agreement between the saved pipeline, customer mapping and order
segments. A subsequent assistant check in Docker independently confirmed the
saved pipeline/mapping agreement and joined-table equality without fitting.
Recomputed K=3 inertia was 465.9061469687297 and silhouette was
0.7000485932943705, matching the report's rounded values. K=2,4,5,6 scores were
checked against the student's saved notebook outputs; those candidate models
were not refitted. Generator/raw/processed/model artifacts were not overwritten.

### B1 verification — 9 December 2026

**Gate: PASS — B1. ML audit: PASS for the recorded B1 scope.**

| Criterion     | Requirement                                           | Evidence                                                                 | Status | Action needed |
| ------------- | ----------------------------------------------------- | ------------------------------------------------------------------------ | ------ | ------------- |
| B.1-input     | One row per customer, three attributes only           | 1,048 customer rows; saved scaler input names                            | PASS   | None          |
| B.1-scores    | K=2–6 inertia/silhouette and justified choice         | Report matches saved notebook; final K=3 scores independently recomputed | PASS   | None          |
| B.1-profiles  | Distinct customer means, order refund rate, names     | Profiles recomputed from mapping and Part A orders; names recorded       | PASS   | None          |
| B.1-artifacts | Saved scaler/K-Means, mapping and joined orders agree | Loaded pipeline predictions equal mapping; joined table equals saved CSV | PASS   | None          |

This is a B1 task check, not a Part B phase gate. The command was
`docker compose run --rm -e PYTHONPATH=/app care python .cache/verify_b1_saved.py`.
The temporary verification script blocked scaler/K-Means fitting and checked
artifact hashes before and after. B1 was committed by the user as `cdbb0fd`.

## B2: fixed split and model feature contract

Use `notebooks/03_part_b2_split_and_features.ipynb`. Its helpers in `src/train.py`
make the prescribed order-level 80/20 split with `random_state=42`, stratified on
`refund_requested`, retaining the saved order-table row order. IDs and city tier
remain in the complete split tables for joins and fairness, but are excluded from
model predictors. Every future Part B experiment must reuse these memberships.

### Verified Docker preparation results

| split | orders | no_refund | refund | refund_rate |
| ----- | ------ | --------- | ------ | ----------- |
| train | 3200   | 2858      | 342    | 0.106875    |
| test  | 800    | 715       | 85     | 0.106250    |

The training refund rate is 10.6875%; the test rate is 10.6250%. Integer class
counts prevent identical rates. There are 468 customers represented in both
sets, which is a limitation of the mandated order-level split. No test metrics
were used to select inputs or change the split.

The ordered schema contains 36 float64 predictors: 19 numeric/boolean features,
14 fixed Part A one-hot indicators, and 3 segment indicators. Raw category
strings are excluded in favor of their encodings. `distance_band` is excluded
because continuous distance is already included; no additional distance encoding
is used. IDs, target, raw date, city and the raw segment label are excluded.
`MODEL_FEATURES` defines the exact order, shared by batch and target-free
single-order preparation.

`build_model_pipeline` constructs an unfitted scaler/estimator pipeline. In B3,
the student will fit it on training data only; CV/search will receive the whole
pipeline so scaling is learned separately inside each fold. No scaler or model
was fitted during B2 verification. Global Part A cleaning and B1 segmentation
remain disclosed simplifications.

`save_split_contract` explicitly creates `data/processed/order_split.csv` and
`data/processed/model_feature_schema.json`. The JSON records feature order,
split settings, class counts, exclusions and a row-order-aware parsed-table hash.
Existing files are protected from replacement. The student explicitly exported
both files using the notebook switch and verified them with its reload cell.
Earlier automated tests also verified persistence in temporary directories.

### Student B2 run

Python 3.11.9; NumPy 2.4.6; pandas 3.1.1; scikit-learn 1.9.1

| split | orders | no_refund | refund | refund_rate |
| ----- | ------ | --------- | ------ | ----------- |
| train | 3200   | 2858      | 342    | 0.106875    |
| test  | 800    | 715       | 85     | 0.106250    |

Model feature count: 36

Customers present in both splits: 468

Split: 80/20, stratified on refund_requested, random_state=42.

No model or scaler was fitted during B2.

### B2 verification after the student's run — 9 December 2026

**Gate: PASS — B2. ML audit: PASS for the B2 split/schema scope.**

The student's saved notebook outputs match the report, including native Python
3.11.9, the split counts, 36 model features and 468 shared customers. The export
cell records both contract paths; the reload cell reports that saved split
membership and schema agree with the run.

Read-only inspection of `order_split.csv` confirmed 4,000 unique order IDs,
zero unknown IDs and complete coverage of `orders_model.csv`. Joining the saved
memberships back to source orders reproduced 3,200 training orders with 342
refund requests and 800 test orders with 85 requests. The saved schema records
36 ordered predictors, seed 42, test fraction 0.2 and target stratification.

| Criterion   | Requirement                          | Evidence                                                                                          | Status      | Action needed                                       |
| ----------- | ------------------------------------ | ------------------------------------------------------------------------------------------------- | ----------- | --------------------------------------------------- |
| B.2-split   | Fixed stratified holdout             | Earlier exact sklearn membership check; student reload passed; saved counts independently checked | PASS        | Reuse these memberships for B3–B9                   |
| B.2-schema  | Stable inputs and one-hot segment    | Saved 36-feature schema matches notebook outputs; earlier train/test/single-order checks passed   | PASS        | Reuse the ordered schema                            |
| B.2-scaling | No preprocessing fitted on test data | No fitting in B2; unfitted pipeline factory verified during preparation                           | PASS for B2 | Student fits only within training/CV in later tasks |
| B.2-export  | Persist membership/schema and reload | Both canonical files present; saved notebook reload passed                                        | PASS        | None                                                |

This closes B2 only, not the Part B phase gate. The latest report review read the
report, saved notebook, manifest and schema using PowerShell; it did not rerun
training or the test suite. The 66-test result below is the earlier preparation
run. No files were changed during that review.

### Historical B2 preparation verification — before the student's run

The following records the earlier assistant preparation checks on 9 December 2026. Its pending export status describes that earlier snapshot, before the
student's successful run and export recorded above.

**Gate: PENDING — B2 student review/export. ML audit: PASS for verified
non-fitting split/schema contracts.**

| Criterion   | Requirement                                           | Evidence                                                                  | Status                | Action needed                                |
| ----------- | ----------------------------------------------------- | ------------------------------------------------------------------------- | --------------------- | -------------------------------------------- |
| B.2-split   | Fixed 80/20 target-stratified holdout                 | Exact sklearn membership parity, disjoint order IDs, class counts above   | PASS                  | Reuse this membership                        |
| B.2-schema  | Stable inputs, one-hot segment, no identifiers/target | 36 float64 columns; train/test/single-row parity                          | PASS                  | None for preparation                         |
| B.2-scaling | Training/CV-only fitting                              | Unfitted pipeline factory inspected/tested; all verification fits blocked | PASS for construction | Fit only during student-run B3/CV            |
| B.2-export  | Persist manifest and schema                           | Temporary-path round trip passes; canonical export not requested          | PENDING               | Student explicitly exports and checks reload |

Actual commands:

```powershell
docker compose run --rm -e PYTHONPATH=/app care python .cache/verify_b2_preparation.py
docker compose run --rm care python -m pytest -q
```

All 8 B2 notebook code cells executed successfully with export off and fitting
blocked. The student subsequently reran the notebook in native Python, replacing
its saved outputs with that run's results above. The full Docker suite passed
**66 tests in 6.36 s**, with no warnings (35 Part A, 20 B1, 11 B2). The notebook
run preserved raw/processed/model artifact hashes and created no canonical B2
contract files. Docker Python was 3.11.18 with NumPy 2.4.6, pandas 3.1.1 and
scikit-learn 1.9.1. No dependencies were added. No new commit or push was made.

## B3: naive baseline and logistic regression

Use `notebooks/04_part_b3_logistic_baseline.ipynb`. It imports the shared helpers
from `src/train.py` and loads the saved B2 contract. Source-table hash, feature
order, split settings and exact manifest membership are checked before use, so
every B3 comparison uses the same 800 test orders and 3,200 training orders.

### Always-no-refund baseline — verified without fitting

Test accuracy is **0.893750 (89.375%)**: 715 true negatives, zero false positives,
85 false negatives and zero true positives. Precision, recall and F1 are all
zero; ROC AUC is 0.5 for the constant zero scores.

This accuracy is high because 715 of the 800 test orders did not request a
refund. The baseline misses all 85 actual refund requests, so accuracy alone
hides its failure to detect the minority class.

### Logistic experiment completed by the student

`make_logistic_baseline` constructs StandardScaler followed by LogisticRegression
with L2 regularization (`l1_ratio=0.0` in the pinned scikit-learn 1.9 API), C=1.0,
solver lbfgs, max_iter=2000, random_state=42 and no class weighting. These settings
were fixed before evaluating the test model. `fit_logistic_baseline` is the
explicit student-run training boundary: it fits the scaler and classifier only
on the supplied training rows and checks feature/target row alignment.

`positive_class_probabilities` selects the probability column by class label 1.
`binary_classification_metrics` uses probability >= 0.5 for the baseline flags,
returns labelled TN/FP/FN/TP counts, precision, recall, F1, accuracy and probability-
based ROC AUC, and uses zero for undefined precision/recall/F1. The threshold
remains 0.5 here; cost-based selection belongs to B6. No B4 ensembles, CV or
tuning have been implemented or run.

The student explicitly saved `models/logistic_baseline.pkl`, containing the
fitted pipeline, feature order and recomputed test metrics, and passed the
notebook's reload checks. The save helper refuses to overwrite an existing
artifact. This is an intermediate working artifact, not a CV-selected
model_v1/model_v2 or a registry entry. The assistant subsequently loaded it for
prediction-only verification; no assistant-run fitting was performed.

### Student B3 run

Python 3.11.9; NumPy 2.4.6; pandas 3.1.1; scikit-learn 1.9.1

Always-no-refund test accuracy: 0.893750 (89.375%).

This accuracy is high because 715 of the 800 test orders did not request a refund. The baseline misses all 85 actual refund requests, so accuracy alone hides its failure to detect the minority class.

Logistic settings: L2 (l1_ratio=0.0), C=1.0, lbfgs, max_iter=2000, seed=42; threshold=0.5.

### Test metrics

| model               | threshold | tn  | fp  | fn  | tp  | accuracy | precision | recall   | f1       | roc_auc  |
| ------------------- | --------- | --- | --- | --- | --- | -------- | --------- | -------- | -------- | -------- |
| always_no_refund    | 0.500000  | 715 | 0   | 85  | 0   | 0.893750 | 0.000000  | 0.000000 | 0.000000 | 0.500000 |
| logistic_regression | 0.500000  | 713 | 2   | 67  | 18  | 0.913750 | 0.900000  | 0.211765 | 0.342857 | 0.790111 |

### Logistic confusion matrix

| actual        | predicted_no_refund (0) | predicted_refund (1) |
| ------------- | ----------------------- | -------------------- |
| no_refund (0) | TN=713                  | FP=2                 |
| refund (1)    | FN=67                   | TP=18                |

Rows are actual classes; columns are predicted classes. ROC AUC uses positive-class probabilities.

The student fitted the scaler and logistic model on training rows only; the test set was used for evaluation.

### B3 verification after the student's run — 9 December 2026

**Gate: PASS — B3. ML audit: PASS for the recorded B3 baseline scope.**

The student's saved notebook contains all eight executed code cells, with no
error outputs, and reports Python 3.11.9 with the pinned project library
versions. The scaler saw 3,200 training rows and logistic regression used 23
optimizer iterations, below max_iter=2000. The student saved the intermediate
baseline and verified its reloaded probabilities, feature order and metrics.

The assistant independently loaded the trusted saved artifact in Docker with
scaler/K-Means/LogisticRegression fitting blocked. Its scaler mean and variance
matched the fixed training matrix, and its feature names and settings matched
the B2 schema and declared B3 experiment. Predictions on the saved 800-order
holdout reproduced TN=713, FP=2, FN=67 and TP=18. Recomputed test metrics matched
the artifact's saved values exactly and the report's values after rounding:
accuracy 0.91375, precision 0.9, recall 0.21176470588235294, F1
0.34285714285714286 and ROC AUC 0.790111065405183.

At threshold 0.5, the model flags 20 orders, of which 18 actually requested
refunds, but it detects only 18 of the 85 refund requests and misses 67.
Its high precision therefore comes with low recall; this result does not
establish that the baseline is suitable for operational use or justify changing
the threshold before the prescribed B6 cost analysis.

| Criterion   | Requirement                                                                | Evidence                                                                    | Status | Action needed                |
| ----------- | -------------------------------------------------------------------------- | --------------------------------------------------------------------------- | ------ | ---------------------------- |
| B.3-naive   | Actual naive accuracy and imbalance explanation                            | 715/800=89.375%; all 85 positive cases missed; explanation recorded         | PASS   | None                         |
| B.3-input   | Same B2 membership and schema                                              | Saved source/schema/manifest validation; 36 predictors                      | PASS   | Reuse in later B experiments |
| B.3-fit     | Scaled logistic regression fitted on training only                         | Student-run fitting; saved scaler statistics match all 3,200 training rows  | PASS   | None                         |
| B.3-metrics | Real confusion matrix, precision, recall, F1 and probability-based ROC AUC | Saved model predictions independently reproduce reported counts and metrics | PASS   | None                         |

Actual verification command:

```powershell
docker compose run --rm -e PYTHONPATH=/app care python .cache/verify_b3_saved.py
```

The temporary prediction-only check preserved raw/processed/model artifact
hashes. No training or full-suite rerun was performed during this report update;
the 87-test result below is the earlier preparation run. Only the modelling
report was edited. No new commit or push was made. This closes B3 only, not the
Part B phase gate or authorization to begin B4.

### Historical B3 preparation verification — before the student's run

The following records the earlier assistant preparation checks on 9 December 2026. Its pending statuses describe that earlier snapshot, before the successful
student run, export and independent prediction-only verification above.

**Gate: PENDING — B3 manual training/results. ML audit: PASS for non-training
preparation and metric arithmetic; fitted logistic results UNVERIFIED.**

| Criterion   | Requirement                                                | Evidence                                                                             | Status  | Action needed                              |
| ----------- | ---------------------------------------------------------- | ------------------------------------------------------------------------------------ | ------- | ------------------------------------------ |
| B.3-naive   | Actual always-no-refund accuracy and imbalance explanation | 715/800=89.375%, all 85 positives missed; two-sentence explanation above             | PASS    | None                                       |
| B.3-input   | Reuse B2 membership and schema                             | Hash/schema/manifest checks; 3,200 × 36 and 800 × 36 input matrices                  | PASS    | Reuse unchanged                            |
| B.3-fit     | Training-only scaled logistic regression                   | Unfitted pipeline and explicit fit wrapper inspected; real fitting blocked in checks | PENDING | Student runs the marked training cell      |
| B.3-metrics | Real confusion matrix, precision, recall, F1 and ROC AUC   | Hand-calculated fixture checks pass; no fitted logistic scores exist yet             | PENDING | Student evaluates and pastes report output |

Actual verification commands:

```powershell
docker compose run --rm -e PYTHONPATH=/app care python .cache/verify_b3_preparation.py
docker compose run --rm care python -m pytest -q
```

All 8 B3 notebook code cells passed syntax parsing. Only its first 4 preparation
cells were executed, with StandardScaler, K-Means and LogisticRegression fitting
blocked. At that point the training cell and dependent evaluation/report/save
cells were unexecuted, no fitted B3 artifact existed, and existing
raw/processed/model hashes were unchanged. The student subsequently ran all
cells in native Python and replaced the notebook outputs with that manual run.

The full Docker suite passed **87 tests in 6.55 s**, without warnings: 35 Part A,
20 B1, 11 B2 and 21 B3 cases. B3 covers metric arithmetic, threshold equality,
invalid inputs, class-probability column selection, saved B2 contract tampering,
unfitted settings and the training wrapper using a test double. Persistence is
checked with a predict-only stand-in; no real logistic/scaler fitting or fitted
artifact round trip was performed.

Docker Python was 3.11.18 with NumPy 2.4.6, pandas 3.1.1 and scikit-learn 1.9.1.
No dependencies were added. Starting commit was `afc53f2`; no new commit or push
was made. B3 was pending at that preparation snapshot; its later verification
is recorded above.

## Limitations and inference contract

Full-customer scaling and clustering, before the later order split, are
assignment-prescribed simplifications. They are not train-only preprocessing;
later refund-model preprocessing must still be fitted inside training/CV folds.
Part A cleaning also used full-data statistics. All data is synthetic.

Known customer IDs receive their saved segment by lookup. An unknown customer ID
raises a controlled validation error; no arbitrary cluster or default segment is
assigned. The saved pipeline contains both the scaler and K-Means for
reproducibility. Export checks its labels against the mapping and refuses to
overwrite existing B1 artifacts.

## Remaining Part B work

B4–B9 (ensembles, CV, tuning, thresholds, fairness, registry and inference)
remain pending. This document does not claim a passing Part B gate. Start B4
only when the student requests continuation; all model training remains manual
by the student.

## Historical preparation verification — before the student's manual run

The following records the assistant's preparation checks on 9 December 2026.
Its pending statuses and statements about absent outputs describe that earlier
snapshot, before the student's manual run recorded above.

**Gate: PENDING — B1. ML audit: UNVERIFIED for fitted results.** The assistant
verified preparation and non-training contracts only. Training was deliberately
left to the student, including all scaler and clustering fits.

| Criterion ID | Requirement                                              | Evidence                                                                           | Status  | Action needed                                                    |
| ------------ | -------------------------------------------------------- | ---------------------------------------------------------------------------------- | ------- | ---------------------------------------------------------------- |
| B.1-input    | One customer row, three consistent historical attributes | Docker notebook preparation: 4,000 × 44 orders, 1,048 × 4 customers; focused tests | PASS    | None for preparation                                             |
| B.1-scores   | Standardized K=2–6, seed 42, inertia/silhouette          | Code and configuration tests inspected; actual fits unexecuted                     | PENDING | Student runs comparison                                          |
| B.1-choice   | K justification using both measures                      | Notebook decision cell                                                             | PENDING | Student enters K and 2–4 sentences                               |
| B.1-profiles | Counts, means, order refund rate and business names      | Arithmetic checked on a small fixture; actual segment profiles unavailable         | PENDING | Student fits final model and names profiles                      |
| B.1-export   | Mapping, joined orders and fitted scaler/K-Means         | Export guards tested with a predict-only stand-in; no real B1 artifacts created    | PENDING | Student exports and runs reload checks                           |
| B-AC-report  | Complete measured modelling report                       | B1 procedure recorded; measured tables and later tasks absent                      | PENDING | Add real B1 evidence after manual run; B2–B9 await authorization |

| ML check         | Expected                                                | Observed                                                                | Evidence                                                     | Status                          |
| ---------------- | ------------------------------------------------------- | ----------------------------------------------------------------------- | ------------------------------------------------------------ | ------------------------------- |
| Inputs and joins | No IDs/target in clustering; validated many-to-one join | Explicit three-column matrix; unknown IDs rejected; row order preserved | `src/segments.py`, `tests/test_segments.py`                  | PASS for non-training contracts |
| Weighting        | Customer means distinct from order-weighted refunds     | Two-customer/three-order fixture matches hand arithmetic                | `tests/test_segments.py`                                     | PASS                            |
| Reproducibility  | Real candidate/final fits and persistence agree         | Settings inspected, fitting replaced by test doubles                    | Manual notebook comparison and reload steps still unexecuted | UNVERIFIED                      |
| Provenance       | Generator, raw and existing processed files unchanged   | SHA-256 values before/after preparation identical                       | Docker preparation verification                              | PASS                            |

Commands actually executed from the repository root:

```powershell
docker info --format '{{.ServerVersion}}'
docker compose images
docker compose run --rm care python -m pytest -q tests/test_segments.py
docker compose run --rm care python .cache/verify_b1_preparation.py
docker compose run --rm care python -m pytest -q
black src/segments.py tests/test_segments.py
prettier --write README.md docs/modelling_report.md
prettier --write --parser json notebooks/02_part_b1_customer_segmentation.ipynb
git diff --check
```

The initial focused run passed **19 tests**. One additional pipeline-configuration
test was then added; the final full Docker suite passed **55 tests in 5.13 s**
(35 existing Part A tests and 20 B1 cases), with no warnings. B1 tests block real
StandardScaler/K-Means fits; candidate orchestration uses explicit test doubles.
These results do not verify fitted cluster quality or real joblib round trips.

The temporary, ignored `.cache/verify_b1_preparation.py` parsed all **11 notebook
code cells** and executed only the first **3 preparation cells**, with fitting
blocked. Notebook outputs were left blank for the student's run. It also checked
protected input hashes and confirmed that all three B1 artifact paths were absent.

Docker Engine 29.10.1 and the existing `care` image were available after the
student started Docker. Preparation ran on Python 3.11.18, NumPy 2.4.6, pandas
3.1.1, scikit-learn 1.9.1 and joblib 1.6.0. No new dependencies were installed.
The existing host Black formatter needed execution outside the sandbox because
its sandboxed launch hit a Windows DLL relocation error. Prettier formatted the
notebook with the explicit JSON parser.

Changes: `src/segments.py`, `tests/test_segments.py`, the B1 notebook, this report
and README. Base commit: `817c485`; no new commit or push was made. The next
action is the student's manual B1 run and review, not B2 implementation.
