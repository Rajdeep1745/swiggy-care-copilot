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
independently verified without refitting. B3 was committed as `8bd905c` after
87 pre-commit tests passed. The student has completed B4 ensemble fitting, CV,
comparison graphs, assessments and export. Saved-model predictions and CV
arithmetic were independently verified without fitting; B4 verification passed.
B4 and comparison-graph work were committed as `5e3140f`. The student completed
B5 searches, CV-only selection, evaluation, graphs and tuning-artifact export.
Saved candidate scores and predictions were independently verified without
fitting; B5 passed and was committed as `3534ac5`. The student completed the B6
notebook run, recorded the measured threshold table and exported/reloaded its
evidence JSON. Threshold 0.2 and its INR 6,465 cost match the serving constant.
B6 was committed as `b189f65`. The student completed B7 logistic fits,
permutation evaluation, interpretations and report output. Recorded B7 evidence
passed review; optional B7 model export was not enabled. B7 was committed as
`7e6f45b`. B8 fairness code and a concise four-cell notebook are implemented and
verified without fitting; the student completed execution and pasted the report.
B8 is complete and committed as `03bf006`. The student completed B9 export,
ran its four action cells and pasted the report. Canonical versions, registry,
inference and the Part B gate pass completion review. Part C is not authorized.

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
remains 0.5 here; cost-based selection belongs to B6. The student subsequently
completed B4 ensemble/CV fitting below. Tuning is not implemented yet.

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

### B3 comparison graphs — 9 December 2026

At the student's request, notebook section 5a now shows grouped test metric
bars, the two confusion matrices with a shared count scale, and ROC/precision–
recall curves. All are derived from the fixed holdout and existing saved B3
pipeline, without refitting. The metric table and labelled confusion table above
remain the required grading evidence; notebook graphs are optional learning aids.

Matplotlib 3.10.8 was explicitly approved as a separately pinned notebook-only
dependency and installed in the native .venv. Docker/runtime requirements were
not changed. Shared helpers are in `notebooks/comparison_plots.py`. Three B3
figures were rendered from saved predictions, visually inspected and saved as
notebook outputs. All model/scaler fitting was blocked during that verification;
raw/processed/model artifact hashes were unchanged. Native `pip check` reported
no broken requirements. No new model training or automated test code was added
for this visualization change.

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

## B4: ensemble baselines and stratified cross-validation

Use `notebooks/05_part_b4_ensembles_and_cv.ipynb`. It imports shared helpers from
`src/train.py`, validates the saved B2 split/schema and reuses the student's
fitted B3 logistic pipeline. Its logistic settings are checked against the fresh
CV specification. No full-training logistic refit is required in B4; CV uses
fresh clones of the same pipeline configuration.

### Fixed untuned model specifications

| Model               | Preprocessing                  | Fixed settings                                                                                                                                                 |
| ------------------- | ------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Logistic regression | StandardScaler inside pipeline | B3 L2 baseline: C=1.0, l1_ratio=0.0, lbfgs, max_iter=2000, seed=42                                                                                             |
| Random Forest       | Passthrough                    | 200 trees, max_depth=None, min_samples_leaf=1, max_features=sqrt, bootstrap=True, oob_score=True, seed=42, n_jobs=1                                            |
| XGBoost             | Passthrough                    | 200 trees, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, binary:logistic, logloss, hist, device=cpu, seed=42, n_jobs=1 |

These starting settings were fixed before examining ensemble test results. Tree
models do not require scaling; logistic scaling stays inside its pipeline.
Factories construct unfitted objects and make no network calls.

### Student-run fitting and evaluation workflow

`fit_ensemble_baselines` explicitly fits Random Forest and XGBoost on X_train
and y_train only. `cross_validate_baselines` is also a training function: it
runs 15 fresh fits, 3 models × 5 training folds, with StratifiedKFold(n_splits=5,
shuffle=True, random_state=42), scoring=roc_auc and error_score=raise. All models
reuse identical folds. Entire pipelines are cloned, so logistic scaling is
fitted inside each training fold. Both CV and estimator workers are limited to
one; CV standard deviation uses ddof=0.

`compare_baselines` performs prediction only. It reports each fitted model's
test confusion counts, accuracy, precision, recall, F1 and probability-based
ROC AUC at threshold 0.5, plus training ROC AUC, CV AUC mean/std and the training
minus mean CV gap. The student must assess that gap for each model and record
whether it suggests overfitting, with the measured magnitude. No model,
hyperparameter or threshold is selected from test performance in B4.

The optional explicit export writes `models/baseline_comparison.pkl`, containing
the three intermediate models, ordered feature names, measured comparison and
CV results. The helper refuses replacement; the notebook includes prediction-
only reload checks. This does not create final model_v1/v2 or registry entries.
The student exported this artifact and passed the notebook's reload checks.

Notebook section 6a adds graphs alongside the comparison table: grouped test
metrics, training/CV/test AUC with CV fold-standard-deviation error bars, and
ROC/precision–recall curves. This cell performs prediction only after the
student's manual fitting and CV. The student executed it with real B4 results;
all three saved figures were visually inspected during review. No illustrative
ensemble scores or CV values were substituted to produce graphs. From B3 onward,
comparison graphs supplement the measured tables rather than replacing them.

### Student B4 run

Python 3.11.9; NumPy 2.4.6; pandas 3.1.1; scikit-learn 1.9.1; XGBoost 3.2.0

Test threshold=0.5. Five-fold stratified training-only CV: shuffle=True, random_state=42, scoring=roc_auc, std ddof=0; all workers=1.

### Fold scores

| model               | fold_1   | fold_2   | fold_3   | fold_4   | fold_5   | cv_roc_auc_mean | cv_roc_auc_std |
| ------------------- | -------- | -------- | -------- | -------- | -------- | --------------- | -------------- |
| logistic_regression | 0.782497 | 0.769128 | 0.715652 | 0.779563 | 0.771365 | 0.763641        | 0.024502       |
| random_forest       | 0.758214 | 0.738135 | 0.704314 | 0.772177 | 0.721160 | 0.738800        | 0.024461       |
| xgboost             | 0.787845 | 0.764603 | 0.721745 | 0.760121 | 0.753319 | 0.757526        | 0.021326       |

### Three-model comparison

| model               | threshold | test_tn | test_fp | test_fn | test_tp | test_accuracy | test_precision | test_recall | test_f1  | test_roc_auc | train_roc_auc | cv_roc_auc_mean | cv_roc_auc_std | train_minus_cv_auc |
| ------------------- | --------- | ------- | ------- | ------- | ------- | ------------- | -------------- | ----------- | -------- | ------------ | ------------- | --------------- | -------------- | ------------------ |
| logistic_regression | 0.500000  | 713     | 2       | 67      | 18      | 0.913750      | 0.900000       | 0.211765    | 0.342857 | 0.790111     | 0.786664      | 0.763641        | 0.024502       | 0.023023           |
| random_forest       | 0.500000  | 714     | 1       | 69      | 16      | 0.912500      | 0.941176       | 0.188235    | 0.313725 | 0.718963     | 1.000000      | 0.738800        | 0.024461       | 0.261200           |
| xgboost             | 0.500000  | 712     | 3       | 65      | 20      | 0.915000      | 0.869565       | 0.235294    | 0.370370 | 0.771551     | 0.912769      | 0.757526        | 0.021326       | 0.155242           |

### Training versus CV assessment

- logistic_regression: training AUC 0.786664, mean CV AUC 0.763641, gap 0.023023. The modest gap is similar in magnitude to the 0.024502 fold standard deviation and suggests limited training optimism. It is the strongest untuned baseline because its mean training CV AUC is highest; test AUC is not used for this preference.
- random_forest: training AUC 1.000000, mean CV AUC 0.738800, gap 0.261200. This large gap, far exceeding its 0.024461 fold standard deviation, suggests severe overfitting. Its test recall, F1 and AUC are descriptive results, not reasons for model selection or rejection.
- xgboost: training AUC 0.912769, mean CV AUC 0.757526, gap 0.155242. This substantial gap exceeds its 0.021326 fold standard deviation and suggests overfitting worth investigating through training-only CV tuning in B5. Its higher test recall and F1 at threshold 0.5 are descriptive and do not determine selection.

Random Forest OOB accuracy: 0.904375.

The student ran all ensemble fitting and CV manually. No model or hyperparameter was selected using test performance.

### B4 verification after the student's run — 9 December 2026

**Gate: PASS — B4. ML audit: PASS for the recorded B4 baseline scope.**

The student's native Python 3.11.9 notebook records both ensemble fits, all
15 CV fits, measured tables and the successful comparison-artifact reload.
The saved artifact contains all three fitted pipelines, the ordered feature
schema, exact five-fold scores and the measured comparison. Its size is
9,753,758 bytes. All three saved comparison graphs were visually inspected.

Prediction-only Docker verification reproduced every comparison value from
the saved full-training models. Independently recomputing the five stored
fold scores' means and population standard deviations matched the CV table;
training-minus-CV differences also matched. The CV fits themselves were not
rerun, in accordance with the student's manual-training requirement. The
source workflow uses the same five training-only folds and clones complete
pipelines. No raw, processed or model artifact was overwritten during audit.

The Random Forest OOB accuracy is 0.904375. The best untuned baseline by mean
training CV ROC AUC is logistic regression (0.763641); its test metrics played
no role in that identification. The report's assessments were clarified during
review to separate CV-based preference from descriptive test comparisons.
The original student output is preserved in the notebook with an added review
clarification. No tuned champion is selected at this stage.

| Criterion    | Requirement                                                | Evidence                                                                    | Status | Action needed              |
| ------------ | ---------------------------------------------------------- | --------------------------------------------------------------------------- | ------ | -------------------------- |
| B.4-settings | RF with OOB and CPU XGBoost, seed 42                       | Saved estimator settings and source inspected                               | PASS   | None                       |
| B.4-CV       | Five-fold stratified training CV, fold-local preprocessing | Student-run workflow and saved fold scores; means/std independently checked | PASS   | Reuse the folds in tuning  |
| B.4-metrics  | Three-model test metrics and training/CV gaps              | Saved model predictions reproduce the table; per-model assessments recorded | PASS   | None                       |
| B.4-evidence | Measured tables, graphs and saved intermediate models      | Executed notebook, visually checked figures, report and trusted artifact    | PASS   | None; committed as 5e3140f |

Actual review commands:

```powershell
docker compose run --rm -e PYTHONPATH=/app care python .cache/verify_b4_saved.py
docker compose run --rm care python -m pytest -q
```

The pre-commit full suite passed **94 tests in 7.09 s**, without warnings.
Checks performed no real model/scaler fitting. This passes B4 only, not the
Part B phase gate. The student has requested B5 preparation after the commit;
all B5 search fitting will remain manual.

### Historical B4 preparation verification — before the student's run

The following describes the earlier preparation snapshot on 9 December 2026,
before the student's successful training, CV, graphs and export recorded above.

**Gate: PENDING — B4 manual ensemble/CV results. ML audit: PASS for non-training
configuration and reporting arithmetic; trained ensemble/CV results UNVERIFIED.**

| Criterion         | Requirement                                              | Evidence                                                                                   | Status                   | Action needed                                        |
| ----------------- | -------------------------------------------------------- | ------------------------------------------------------------------------------------------ | ------------------------ | ---------------------------------------------------- |
| B.4-settings      | Seeded RF with OOB and CPU XGBoost                       | Factory settings inspected/tested; no estimator fitted                                     | PASS for construction    | Student fits the ensembles                           |
| B.4-folds         | Five stratified training-only folds shared across models | Five disjoint folds, each 2,560 fitting/640 validation rows; 68 or 69 validation positives | PASS for partitions      | Student executes CV                                  |
| B.4-preprocessing | Scaling learned inside each CV fold                      | Entire pipeline passed to CV; verified with a scoring stand-in                             | PASS for orchestration   | Verify measured output after manual CV               |
| B.4-comparison    | All three test metrics, CV mean/std and train/CV gaps    | Hand-calculated prediction/reporting fixture passes                                        | PENDING for real results | Student runs comparison and writes three assessments |

Actual commands:

```powershell
docker compose run --rm -e PYTHONPATH=/app care python .cache/verify_b4_preparation.py
docker compose run --rm care python -m pytest -q
```

All 10 B4 notebook code cells passed syntax parsing. Only the first 4 preparation
cells were executed, with scaler, logistic, RF, XGBoost and K-Means fitting
blocked. These cells have actual saved Docker outputs; ensemble fitting, CV
and all dependent cells remain unexecuted. The saved B3 logistic test metrics
still agree; protected raw/processed/model hashes were unchanged.

The full Docker suite passed **94 tests in 6.98 s**, without warnings: 35 Part A,
20 B1, 11 B2, 21 B3 and 7 B4 cases. B4 tests cover unfitted CPU/seed/OOB settings,
repeatable stratified folds, CV pipeline/scorer/worker arguments using a stand-in,
explicit ensemble-fit orchestration, small-class rejection, comparison/gap
arithmetic and temporary export guards. They do not fit real estimators or
establish ensemble performance. No dependency was added. Docker preparation
used Python 3.11.18, NumPy 2.4.6, pandas 3.1.1, scikit-learn 1.9.1 and XGBoost
3.2.0.

B3 was committed at the start of this task as `8bd905c`, including its source,
executed notebook, tests, fitted logistic artifact and measured report. Its
pre-commit full suite passed 87 tests in 7.04 s. B4 changes are uncommitted;
no push or assistant-run model training/CV was performed.

## B5: bounded tuning and CV-only model selection

Use `notebooks/06_part_b5_tuning.ipynb`. Preparation loads the unchanged B2
membership/schema and the student's saved B4 untuned CV evidence. Reusable
factories and reporting helpers are in `src/train.py`. Both search fits,
including their final full-training refits, are run manually by the student.
The student has completed both search fits and final refits; real results are
recorded below. The assistant did not fit or rerun either search.

### Fixed search design

| Search                     | Parameter space                                              | Candidate count | Five-fold fits | Final refits |
| -------------------------- | ------------------------------------------------------------ | --------------- | -------------- | ------------ |
| Random Forest GridSearchCV | n_estimators 100/200/300; max_depth 4/8/None                 | 9               | 45             | 1            |
| XGBoost RandomizedSearchCV | 3 choices each for 7 parameters; 2,187 possible combinations | 12 sampled      | 60             | 1            |

The XGBoost space is: n_estimators 100/200/300, max_depth 2/3/5, learning_rate
0.03/0.05/0.1, subsample 0.7/0.85/1.0, colsample_bytree 0.7/0.85/1.0,
reg_lambda 1/5/10 and min_child_weight 1/5/10. All spaces are fixed before
evaluating tuned test output. The randomized search uses n_iter=12 and seed 42.
Its budget exceeds the small nine-candidate RF grid because its space is larger.

Both searches use the same five-fold stratified training partitions (shuffle
True, seed 42), scoring roc_auc, refit True, return_train_score True and
error_score raise. Search workers, estimator workers and pre_dispatch are all
one. Random Forest retains OOB scoring; XGBoost remains CPU/hist. Pipelines are
passed whole to the searches; no test data or early-stopping eval_set is supplied.
The total planned workload is 105 fold fits plus 2 final refits, or 107 fits.

ROC AUC compares ranking across thresholds for the imbalanced refund target.
Precision, recall and F1 are also reported because ranking does not directly
express business cost or behavior at the fixed 0.5 reporting threshold.

### Selection and reporting contracts

`select_tuning_models` identifies the best untuned baseline from B4's mean
training CV AUC and chooses the tuned champion from the two searches' best_score_
values only. Its interface takes no test features, labels or metric table.
Exact ties use alphabetical model name. The best untuned baseline supports later
v1 versioning and the tuned champion supports later v2; no final version files
or registry entries are produced in B5.

If the strongest untuned baseline exceeds the tuned champion's CV AUC, the
report must disclose that limitation while retaining the brief's requirement
to choose the champion among tuned models. No test-based exception is allowed.
Selecting the best among searched CV scores can also make that CV estimate
optimistic; it is not independent validation evidence.

`summarize_tuning` derives actual candidate counts from cv_results_, best_params_,
best CV scores/std, fold-fit counts and threshold-0.5 test metrics from each
best_estimator_. It performs prediction only after CV selection. The notebook
also builds an untuned/tuned comparison table and accompanying graphs: CV AUC
with fold-standard-deviation error bars, tuned test metrics, and ROC/precision–
recall curves. No graph uses hypothetical tuned scores.

The optional explicit export writes `models/tuning_results.pkl`, preserving
fitted searches, full cv_results_, baseline CV evidence, selected model names,
feature order and measured summary. It refuses replacement and has prediction-
only reload checks. The student saved this artifact and passed the reload
checks. The assistant subsequently loaded it for prediction-only verification.

### Student B5 run

Python 3.11.9; NumPy 2.4.6; pandas 3.1.1; scikit-learn 1.9.1; XGBoost 3.2.0

Both searches used five-fold stratified training-only CV, shuffle=True, seed=42, scoring=roc_auc and one worker; test threshold=0.5.

ROC AUC was chosen to compare ranking across thresholds on the imbalanced target. Precision, recall and F1 are also reported because ranking does not directly express business cost or the behavior at threshold 0.5.

### Search summary

| model         | search             | candidates | cv_fits | final_refits | best_params                                                                                                                                                                                         | best_cv_roc_auc | best_cv_std | threshold | test_tn | test_fp | test_fn | test_tp | test_accuracy | test_precision | test_recall | test_f1  | test_roc_auc |
| ------------- | ------------------ | ---------- | ------- | ------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------- | ----------- | --------- | ------- | ------- | ------- | ------- | ------------- | -------------- | ----------- | -------- | ------------ |
| random_forest | GridSearchCV       | 9          | 45      | 1            | {"model__max_depth": 4, "model__n_estimators": 200}                                                                                                                                                 | 0.761813        | 0.034583    | 0.500000  | 715     | 0       | 70      | 15      | 0.912500      | 1.000000       | 0.176471    | 0.300000 | 0.776388     |
| xgboost       | RandomizedSearchCV | 12         | 60      | 1            | {"model__colsample_bytree": 1.0, "model__learning_rate": 0.03, "model__max_depth": 2, "model__min_child_weight": 1, "model__n_estimators": 300, "model__reg_lambda": 10.0, "model__subsample": 0.7} | 0.772457        | 0.026233    | 0.500000  | 714     | 1       | 66      | 19      | 0.916250      | 0.950000       | 0.223529    | 0.361905 | 0.792793     |

### Untuned and tuned comparison

| model               | stage   | cv_roc_auc_mean | cv_roc_auc_std | test_precision | test_recall | test_f1  | test_roc_auc |
| ------------------- | ------- | --------------- | -------------- | -------------- | ----------- | -------- | ------------ |
| logistic_regression | untuned | 0.763641        | 0.024502       | 0.900000       | 0.211765    | 0.342857 | 0.790111     |
| random_forest       | untuned | 0.738800        | 0.024461       | 0.941176       | 0.188235    | 0.313725 | 0.718963     |
| xgboost             | untuned | 0.757526        | 0.021326       | 0.869565       | 0.235294    | 0.370370 | 0.771551     |
| random_forest       | tuned   | 0.761813        | 0.034583       | 1.000000       | 0.176471    | 0.300000 | 0.776388     |
| xgboost             | tuned   | 0.772457        | 0.026233       | 0.950000       | 0.223529    | 0.361905 | 0.792793     |

Best untuned baseline by training CV: logistic_regression (0.763641); reserved for later v1 versioning.

Tuned champion by training CV: xgboost (0.772457); reserved for later v2 versioning.

Tie rule: alphabetical model name for exact CV-score ties.

Test metrics were reported from best_estimator_ after CV selection and did not determine any model or hyperparameter choice. Selecting the best score among candidates makes the reported CV score optimistic; it is not an independent estimate.

The student ran all search fitting and final refits manually. Comparison graphs are in notebook section 8; numerical tables remain the graded evidence.

### B5 verification after the student's run — 9 December 2026

**Gate: PASS — B5. ML audit: PASS for recorded tuning and CV-only selection.**

The student completed the RF grid's 9 candidates/45 fold fits and XGBoost's
12 candidates/60 fold fits, plus one full-training refit per search. The native
Python 3.11.9 notebook records the best parameters, measured tables, all three
comparison graphs and a successful tuning-artifact reload. All saved graphs
were visually inspected during review; no illustrative results were used.

Prediction-only Docker verification independently checked every stored
candidate's five fold scores against mean_test_score/std_test_score, confirmed
each best_score_/best_params_ matches its best candidate and recomputed all
best_estimator_ test metrics. The report, search summary and saved artifact
agree. Search/CV fits were not rerun. Saved seed, scorer, fold count, worker
limits and final-refit settings match the specified training-only workflow.

RF's best settings are max_depth=4 and n_estimators=200, with CV AUC
0.7618131878199692. XGBoost's best settings are subsample=0.7, reg_lambda=10,
n_estimators=300, min_child_weight=1, max_depth=2, learning_rate=0.03 and
colsample_bytree=1.0, with CV AUC 0.7724574972977627. XGBoost is therefore the
tuned champion by CV. The best untuned model remains logistic regression at
CV AUC 0.7636409058652531, below the tuned champion; no worse-than-untuned
exception is needed. Test metrics do not determine either selection.

| Criterion     | Requirement                                           | Evidence                                                                             | Status | Action needed                        |
| ------------- | ----------------------------------------------------- | ------------------------------------------------------------------------------------ | ------ | ------------------------------------ |
| B.5-search    | Required grid/randomized budgets and real best params | Saved searches have 9/12 candidates, five folds and matching best candidate metadata | PASS   | None                                 |
| B.5-selection | Choose untuned baseline and tuned champion by CV only | Saved selection recomputed from baseline CV and best_score_                          | PASS   | Carry evidence into later versioning |
| B.5-metrics   | Actual best_estimator_ test metrics and comparison    | Prediction-only recomputation matches saved summary/report                           | PASS   | None                                 |
| B.5-evidence  | Tables, comparison graphs and trusted artifact        | Student-run notebook, three inspected figures and tuning_results.pkl (860,953 bytes) | PASS   | None; committed as 3534ac5           |

Actual review commands:

```powershell
docker compose run --rm -e PYTHONPATH=/app care python .cache/verify_b5_saved.py
docker compose run --rm care python -m pytest -q
```

The pre-commit full suite passed **103 tests in 6.73 s**, without warnings.
No model, scaler or search fitting was performed by the assistant; protected
raw/processed/model hashes were unchanged. This passes B5 only, not the Part B
phase gate. The student has authorized moving to B6 after committing B5.

### Historical B5 preparation verification — before the student's run

The following records the earlier preparation snapshot on 9 December 2026,
before the student's successful searches, graphs and export recorded above.

**Gate: PENDING — B5 manual search results. ML audit: PASS for non-training
search/selection/reporting contracts; fitted tuning results UNVERIFIED.**

| Criterion     | Requirement                                                                | Evidence                                                                                 | Status                   | Action needed                               |
| ------------- | -------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- | ------------------------ | ------------------------------------------- |
| B.5-search    | RF grid with at least 2 parameters × 3 values; fixed XGBoost random budget | Factories inspect to 9 RF candidates, 12 XGBoost samples from 2,187 combinations         | PASS for setup           | Student runs both search cells              |
| B.5-CV        | Five-fold training-only CV with same scorer                                | Identical fold assignments, seed/scorer/refit/worker settings verified                   | PASS for setup           | Student performs CV/refits manually         |
| B.5-selection | Untuned winner and tuned champion selected by CV, never test               | Stand-in tests prove test-score independence, tie rule and worse-than-untuned disclosure | PASS for selection logic | Review real selected names after manual run |
| B.5-evidence  | Actual counts/params/CV and best_estimator_ test metrics, tables/graphs    | Metric/count fixture checks pass; notebook output cells await real searches              | PENDING                  | Student evaluates, plots and pastes report  |

Actual commands:

```powershell
docker compose run --rm -e PYTHONPATH=/app care python .cache/verify_b5_preparation.py
docker compose run --rm care python -m pytest -q
```

All 11 B5 notebook code cells passed syntax parsing. Only the first 4 preparation
cells executed, with search/model/scaler fitting blocked. Those cells have real
saved Docker outputs; both search cells and all dependent selection/evaluation/
graph/report/export cells remain unexecuted. Existing raw/processed/model hashes
were unchanged; no B5 trained artifact exists.

The full Docker suite passed **103 tests in 7.42 s**, with no warnings: 35 Part A,
20 B1, 11 B2, 21 B3, 7 B4 and 9 B5 cases. B5 tests use stand-ins to verify search
spaces, CV-only selection, exact ties, invalid/unfitted results, count/metric
arithmetic and overwrite protection. No real search or model was fitted. The
notebook-only plotting extension also compiled successfully in the native
environment; its B5 graph outputs await real manual results.

Docker preparation used Python 3.11.18, NumPy 2.4.6, pandas 3.1.1, scikit-learn
1.9.1 and XGBoost 3.2.0. No dependencies were added. B4/graph changes were
committed as `5e3140f` before B5 edits; B5 changes are uncommitted and no push
was made. Stop before B6 until the student runs and reviews B5.

## B6: business-cost threshold

Use `notebooks/07_part_b6_business_threshold.ipynb`. This sub-part performs no
model, scaler, CV or search fitting. It loads the trusted B5 artifact, verifies
the CV-only champion selection and unchanged B2 membership/schema, then scores
the same 800 test orders once. The selected model remains tuned XGBoost.

### Verified threshold comparison

The flag rule is positive-class probability >= threshold. False positives cost
INR 15 and false negatives cost INR 120 under the assignment's hypothetical
business model; total cost is `15*FP + 120*FN`.

| threshold | TN  | FP  | FN  | TP  | precision | recall   | F1       | FP cost INR | FN cost INR | total cost INR |
| --------- | --- | --- | --- | --- | --------- | -------- | -------- | ----------- | ----------- | -------------- |
| 0.2       | 644 | 71  | 45  | 40  | 0.360360  | 0.470588 | 0.408163 | 1065        | 5400        | 6465           |
| 0.3       | 687 | 28  | 57  | 28  | 0.500000  | 0.329412 | 0.397163 | 420         | 6840        | 7260           |
| 0.4       | 706 | 9   | 61  | 24  | 0.727273  | 0.282353 | 0.406780 | 135         | 7320        | 7455           |
| 0.5       | 714 | 1   | 66  | 19  | 0.950000  | 0.223529 | 0.361905 | 15          | 7920        | 7935           |

`RISK_THRESHOLD = 0.2` is defined in `src/predict.py` because it has the lowest
measured cost among the four prescribed thresholds, INR 6,465. There is no
minimum-cost tie in this run. The predefined rule for any exact tie is to choose
the lower threshold and report all tied values. The calculated cost is INR
1,470 below the threshold-0.5 cost, under this fixed cost model.

At 0.2, the model identifies 40 of 85 actual refund requests rather than 19 at
0.5, but false positives rise from 1 to 71. This trade-off lowers assignment
cost because each missed refund is priced eight times as highly as a false
positive. It does not demonstrate actual causal prevention or real financial
savings. ROC AUC remains unchanged because probability ranking is unchanged.

**Threshold choice was explicitly made on the test set as required by the
assignment and may yield optimistic performance estimates.** No extra threshold,
model or hyperparameter was selected from this analysis. Risk flags require
human review and do not automatically approve refunds or reject customers.

### Code, graphs and optional evidence

`threshold_cost_table` uses measured probabilities and the four fixed thresholds.
`select_risk_threshold` validates the grid, integer counts/costs and exact cost
formula before choosing the minimum, with the documented tie rule. Notebook
graphs accompany the table: stacked FP/FN cost components, precision/recall/F1
and underlying FP/FN counts. Both figures were visually inspected.

The optional explicit export creates
`data/processed/risk_threshold_selection.json`, with the measured table,
champion name, cost assumptions, selected threshold and tie rule. The student
completed the explicit export and passed the notebook's reload checks. Export
refuses to replace existing evidence. The serving constant is set from measured
evidence; B9 will add reusable prediction interfaces, so those functions are
not implemented here.

### Student B6 run

Python 3.11.9; NumPy 2.4.6; pandas 3.1.1; scikit-learn 1.9.1

Champion: xgboost, selected by B5 training CV; test orders: 800.

| threshold | tn  | fp  | fn  | tp  | accuracy | precision | recall   | f1       | roc_auc  | fp_cost_inr | fn_cost_inr | total_cost_inr |
| --------- | --- | --- | --- | --- | -------- | --------- | -------- | -------- | -------- | ----------- | ----------- | -------------- |
| 0.200000  | 644 | 71  | 45  | 40  | 0.855000 | 0.360360  | 0.470588 | 0.408163 | 0.792793 | 1065        | 5400        | 6465           |
| 0.300000  | 687 | 28  | 57  | 28  | 0.893750 | 0.500000  | 0.329412 | 0.397163 | 0.792793 | 420         | 6840        | 7260           |
| 0.400000  | 706 | 9   | 61  | 24  | 0.912500 | 0.727273  | 0.282353 | 0.406780 | 0.792793 | 135         | 7320        | 7455           |
| 0.500000  | 714 | 1   | 66  | 19  | 0.916250 | 0.950000  | 0.223529 | 0.361905 | 0.792793 | 15          | 7920        | 7935           |

RISK_THRESHOLD = 0.2; minimum cost among the four prescribed thresholds = INR 6465.

Minimum-cost thresholds: [0.2]; tie rule: choose the lower threshold among equal minimum costs.

Cost reduction relative to threshold 0.5: INR 1470.

Threshold choice was explicitly made on the test set as required by the assignment and may produce optimistic performance estimates. No model, hyperparameter or additional threshold was selected using this analysis.

Risk flags require human review; this synthetic analysis does not approve refunds or reject customers automatically. The cost and metric graphs are in notebook section 4.

### B6 completion verification — 10 December 2026

**Gate: PASS — B6. ML audit: PASS for the recorded threshold analysis.**

The student completed the native notebook run, pasted its measured output,
exported `data/processed/risk_threshold_selection.json` and passed the saved
evidence reload checks. The notebook has actual table/graph outputs and no
error outputs. Its recorded environment is Python 3.11.9 with the pinned project
library versions; no model fitting is part of B6.

Prediction-only Docker verification independently reproduced the evidence JSON's
full cost table from the saved B5 champion and fixed holdout. The selected
champion name, FP/FN cost assumptions, no-tie outcome and `RISK_THRESHOLD = 0.2`
all agree. The minimum is INR 6,465 among the prescribed four thresholds; its
calculated reduction versus threshold 0.5 is INR 1,470. The test-selection
limitation and human-review rule remain recorded above. Existing raw, processed
and model artifacts were hash-checked unchanged during this verification.

| Criterion      | Requirement                                                   | Evidence                                                                  | Status | Action needed               |
| -------------- | ------------------------------------------------------------- | ------------------------------------------------------------------------- | ------ | --------------------------- |
| B.6-table      | Four thresholds, actual confusion metrics and cost arithmetic | Saved JSON and report match independently reproduced champion predictions | PASS   | None                        |
| B.6-choice     | Minimum cost and deterministic tie handling                   | 0.2 uniquely minimizes cost; exact ties prefer lower threshold in tests   | PASS   | None                        |
| B.6-constant   | Serving constant agrees with measured minimum                 | src/predict.py and saved threshold evidence agree                         | PASS   | Reuse in later inference    |
| B.6-evidence   | Student report, graphs and exported metadata                  | Executed notebook, two graph figures, report and protected JSON export    | PASS   | Include in requested commit |
| B.6-disclosure | Disclose test-set selection and require oversight             | Report and notebook explain optimism and human review                     | PASS   | Retain in final model card  |

Actual commands:

```powershell
docker compose run --rm -e PYTHONPATH=/app care python .cache/verify_b6_saved.py
docker compose run --rm care python -m pytest -q
```

Docker initially could not run because its Linux engine was stopped. The user
started Docker and requested keeping checks there; no native fallback was used
for this review. The full suite then passed **112 tests in 7.82 s**, without
warnings. All new B6 checks block model/scaler/search fitting. Formatting and
Git whitespace checks also passed. No tests were added or changed during this
documentation review.

The user requested documentation updates and committing all current B6 work
only. That B6 completion review did not start B7 and did not claim the whole
Part B gate complete. No model training or remote push was performed. The
subsequent B7 preparation authorized by the student is recorded below.

### Historical B6 evaluation verification — 9 December 2026

The following describes the earlier assistant evaluation snapshot, before the
student's subsequent report run/export and the completion review above.

**Gate: PENDING — B6 student review. ML audit: PASS for measured threshold
arithmetic, graph inputs and serving configuration.**

| Criterion      | Requirement                                                  | Evidence                                                                 | Status | Action needed                |
| -------------- | ------------------------------------------------------------ | ------------------------------------------------------------------------ | ------ | ---------------------------- |
| B.6-table      | Four prescribed thresholds, counts, metrics and actual costs | Table above; native/Docker arithmetic agrees                             | PASS   | Student reviews table/graphs |
| B.6-choice     | Minimum-cost threshold with deterministic tie rule           | 0.2 uniquely minimizes cost at INR 6,465; tie behavior tested separately | PASS   | None for configuration       |
| B.6-constant   | RISK_THRESHOLD matches measured minimum                      | src/predict.py constant checked against saved champion predictions       | PASS   | Reuse in later inference     |
| B.6-disclosure | Test-selection limitation and human oversight                | Explicit explanation above and notebook report output                    | PASS   | Retain in final model card   |

Actual commands:

```powershell
docker compose run --rm -e PYTHONPATH=/app care python .cache/measure_b6_thresholds.py
.\.venv\Scripts\python.exe .cache/verify_b6_notebook.py
docker compose run --rm care python -m pytest -q
```

All 8 B6 code cells executed successfully in the approved native notebook
environment, Python 3.11.9, with Matplotlib 3.10.8, NumPy 2.4.6, pandas 3.1.1
and scikit-learn 1.9.1. Two actual graph figures are saved in the notebook.
Model/scaler/search fitting was blocked during notebook verification, existing
raw/processed/model hashes were unchanged and canonical evidence export was off.

The full Docker suite passed **112 tests in 7.66 s**, without warnings: 35 Part A,
20 B1, 11 B2, 21 B3, 7 B4, 9 B5 and 9 B6 cases. B6 covers hand-calculated costs,
threshold equality, lower-threshold ties, invalid grids/counts/costs, actual
champion/configuration agreement and temporary evidence export guards. No real
model fitting occurred. No dependencies were added.

B5 was committed as `3534ac5` after its 103-test pre-commit run. This paragraph
describes the 9 December preparation snapshot, when B6 changes were uncommitted
and optional export was still off. The student's subsequent run/export and
10 December documentation review are recorded separately below.

## B7: regularization and feature interpretation

Use `notebooks/08_part_b7_regularization_and_importance.ipynb`. It loads the
unchanged B2 split/schema and the saved **untuned B4 Random Forest**. The same
forest supplies OOB accuracy, training impurity and test permutation importance;
the tuned B5 XGBoost champion and B6 threshold are not changed. All reusable
experiment/reporting functions live in `src/train.py`.

### Paired L1/L2 experiment — prepared, not fitted

Both models use separate train-only StandardScaler pipelines, identical B2
training rows, C=1.0, solver liblinear, max_iter=2000 and random_state=42. In
the pinned scikit-learn 1.9 API, L1 uses l1_ratio=1.0 and L2 uses 0.0, avoiding
deprecated penalty arguments. This solver supports both penalties, unlike
lbfgs for L1. These fresh fits are an interpretation experiment; they do not
replace the original B3 logistic baseline or reselect an inference model.

`regularization_report` validates matching solver/strength, binary class order
and the exact 36-column input schema. It counts feature coefficients equal to
zero exactly, excluding intercepts, and reports each L1-removed feature name.
Tiny nonzero coefficients remain nonzero. The notebook retains all 36 named
coefficients and displays sparsity counts plus the largest 15 coefficient
magnitudes as graphs; that visual subset does not change model inputs.

The student's run produced 8 exact-zero L1 feature coefficients and 0 exact-zero
L2 coefficients. The exact removed names and matching-strength settings are
recorded below; all model/scaler fits were performed manually by the student.

### Verified saved-forest preparation evidence

The B4 untuned forest's measured **OOB accuracy is 0.904375**. This is accuracy,
not ROC AUC; it is not directly comparable to the earlier training/CV AUC gap.
Its ten largest training impurity features, read from the saved model with the
actual feature-name mapping, are:

| feature              | impurity importance |
| -------------------- | ------------------- |
| delay_ratio          | 0.106848            |
| delay_min            | 0.106550            |
| actual_delivery_min  | 0.089860            |
| value_per_item       | 0.056804            |
| order_value_inr      | 0.056052            |
| avg_order_value_inr  | 0.053660            |
| restaurant_rating    | 0.053448            |
| delivery_distance_km | 0.053135            |
| customer_tenure_days | 0.052235            |
| promised_eta_min     | 0.046943            |

The actual ranking table and bar chart are saved in the notebook's preparation
section. Names include any one-hot columns if ranked; the helper never drops or
renames them. Ties sort alphabetically for stable presentation. The student will
write the required two-sentence business-plausibility assessment after reviewing
this evidence and the permutation comparison.

### Student-run permutation evaluation — no refitting

`forest_permutation_report` scores the fixed forest on the 800-row test set with
scoring roc_auc, n_repeats=10, random_state=42 and n_jobs=1. It evaluates all 36
input columns (360 perturbed scores plus baseline), then reports the **same ten
features selected earlier by training impurity**, in the same order. No feature
is selected using test permutation scores and no model is refitted.

Reported values are the mean ROC AUC drop and shuffle standard deviation.
Negative values are retained. The descriptive `mean <= std` flag indicates no
clear positive marginal signal under that rule; it is not a significance test,
confidence interval or proof of no causal effect. Correlated predictors can
mask contributions, and shuffling a single one-hot column can create unusual
category combinations. The student must interpret the actual measured results
without calling uncertain features proven noise or changing the input schema.

The table is accompanied by paired impurity/permutation graphs on separate
numeric scales. The student ran the experiment and recorded the results below;
the assistant did not rerun it or select features from its results.

### Student B7 run

Python 3.11.9; NumPy 2.4.6; pandas 3.1.1; scikit-learn 1.9.1; Matplotlib 3.10.8

L1 and L2: same B2 training rows, separate train-only StandardScaler fits, liblinear, C=1.0, max_iter=2000, seed=42. L1 l1_ratio=1.0; L2 l1_ratio=0.0. Exact-zero counts exclude intercepts.

### L1/L2 coefficient sparsity

| penalty | solver    | C        | l1_ratio | feature_count | exact_zero_count | nonzero_count |
| ------- | --------- | -------- | -------- | ------------- | ---------------- | ------------- |
| L1      | liblinear | 1.000000 | 1.000000 | 36            | 8                | 28            |
| L2      | liblinear | 1.000000 | 0.000000 | 36            | 0                | 36            |

Exact L1-removed feature names: delivery_distance_km, promised_eta_min, value_per_item, cuisine_category_North Indian, payment_mode_Card, payment_mode_Wallet, segment_1, segment_2.

Forest source: B4 untuned Random Forest; OOB accuracy=0.904375.

### Top ten impurity features

| feature              | impurity_importance |
| -------------------- | ------------------- |
| delay_ratio          | 0.106848            |
| delay_min            | 0.106550            |
| actual_delivery_min  | 0.089860            |
| value_per_item       | 0.056804            |
| order_value_inr      | 0.056052            |
| avg_order_value_inr  | 0.053660            |
| restaurant_rating    | 0.053448            |
| delivery_distance_km | 0.053135            |
| customer_tenure_days | 0.052235            |
| promised_eta_min     | 0.046943            |

Business plausibility: Delivery delays and longer waiting times are plausible drivers of customer complaints. Higher order values may also increase customer service expectations.

### Permutation importance for the same ten features

Test ROC AUC scoring; repeats=10, seed=42, n_jobs=1. Means are AUC drops; std is shuffle variation, not a confidence interval.

| feature              | permutation_auc_mean | permutation_auc_std | no_clear_positive_signal |
| -------------------- | -------------------- | ------------------- | ------------------------ |
| delay_ratio          | 0.024464             | 0.016650            | False                    |
| delay_min            | 0.020905             | 0.018623            | False                    |
| actual_delivery_min  | 0.002396             | 0.008594            | True                     |
| value_per_item       | -0.003606            | 0.008836            | True                     |
| order_value_inr      | -0.009357            | 0.007829            | True                     |
| avg_order_value_inr  | -0.012283            | 0.006063            | True                     |
| restaurant_rating    | 0.005981             | 0.010928            | True                     |
| delivery_distance_km | -0.006884            | 0.008266            | True                     |
| customer_tenure_days | -0.005743            | 0.004108            | True                     |
| promised_eta_min     | -0.013867            | 0.009113            | True                     |

No clear positive marginal signal under mean<=std: actual_delivery_min, value_per_item, order_value_inr, avg_order_value_inr, restaurant_rating, delivery_distance_km, customer_tenure_days, promised_eta_min.

Interpretation: Only delay_ratio and delay_min show clear positive predictive signals under the chosen criterion, while the remaining eight features exhibit weak or negative importance, suggesting possible redundancy, correlation, or overfitting.

The student ran both logistic fits and permutation scoring manually. Test importance is reporting only; no input feature, model or threshold was selected or changed. The B5 champion and B6 threshold remain unchanged.

The optional explicit save creates `models/interpretation_results.pkl` with
working L1/L2 pipelines, coefficient tables, forest OOB/importance evidence and
permutation settings. It refuses replacement and includes reload checks. The
forest is referenced from its B4 archive; it is not overwritten. No B7 artifact
has been created by the assistant, and no final model_v1/v2 files are produced.

### B7 completion review — 11 December 2026

**Gate: PASS — B7. ML audit: PASS for source and recorded experiment evidence.**

The executed notebook and report agree on 36 coefficient mappings, 8 exact L1
zeros, 0 L2 zeros and all removed feature names. The two regularized models saw
3,200 training rows; recorded optimizer iterations were 16 for L1 and 7 for L2.
The ten impurity names/values and OOB accuracy independently match the saved B4
forest. The recorded permutation means/stds and descriptive flags agree with
the report; eight features have no clear positive signal under the stated rule.
All four saved figures were reviewed. The two-sentence business assessment and
the permutation interpretation are present, without changing model inputs.

The optional interpretation-model export was not enabled. Coefficient and
permutation evidence was therefore checked against the executed notebook and
reporting code, not independently recomputed from saved L1/L2 pipelines.
No fitting or permutation rerun was performed during review.

| Check                                              | Evidence                                                                             | Status                |
| -------------------------------------------------- | ------------------------------------------------------------------------------------ | --------------------- |
| Same-strength L1/L2 and exact-zero names           | Student-run liblinear/C=1 pipelines; 36-row mapping and 8/0 counts                   | PASS                  |
| Consistent forest/OOB/top-ten evidence             | Saved B4 forest matches table and notebook                                           | PASS                  |
| Same-feature permutation report and interpretation | Ten matching names, retained negatives, explicit uncertainty and reporting-only rule | PASS for recorded run |

Commands:

```powershell
docker compose run --rm -e PYTHONPATH=/app care python .cache/verify_b7_recorded.py
docker compose run --rm care python -m pytest -q
```

The pre-commit suite passed **120 tests in 7.52 s**, without warnings. The user
requested committing all B7 work before B8. No push was performed.

### Historical B7 preparation verification — 10 December 2026

The following is the earlier snapshot before the student's successful run.

**Gate: PENDING — B7 manual fits and permutation results. ML audit: PASS for
non-training configuration/mapping/report arithmetic; real B7 results UNVERIFIED.**

| Criterion          | Requirement                                                           | Evidence                                                                    | Status                   | Action needed                                            |
| ------------------ | --------------------------------------------------------------------- | --------------------------------------------------------------------------- | ------------------------ | -------------------------------------------------------- |
| B.7-regularization | Same training data, solver and comparable C                           | Unfitted paired liblinear pipelines inspected; wrapper stand-in checks pass | PASS for preparation     | Student performs two fits                                |
| B.7-coefficients   | Exact-zero counts and exact feature names                             | Mapping/zero/intercept tests pass on stand-ins                              | PENDING for real results | Student runs report cells                                |
| B.7-forest         | OOB score and ten impurity features from the same forest              | Actual saved B4 forest read without fitting; table/graph above              | PASS for source evidence | Student writes two-sentence business assessment          |
| B.7-permutation    | Test ROC AUC, same ten features, repeat/seed settings and limitations | Scorer/worker/repeat/mapping stand-in checks pass; no real shuffles run     | PENDING                  | Student runs permutation scoring and interprets mean/std |

Actual commands:

```powershell
.\.venv\Scripts\python.exe .cache/verify_b7_preparation.py
docker compose run --rm care python -m pytest -q
```

All 11 B7 notebook code cells passed syntax parsing. Only the first 4 preparation
cells executed in the approved native graph environment, with all model/scaler
fits and real permutation calls blocked. Those cells have actual saved outputs,
including one visually inspected impurity graph. Both regularization fits,
coefficient outputs and test permutation experiment remain unexecuted. Protected
raw/processed/model hashes were unchanged; no B7 artifact exists.

The full Docker suite passed **120 tests in 8.13 s**, with no warnings: 35 Part A,
20 B1, 11 B2, 21 B3, 7 B4, 9 B5, 9 B6 and 8 B7 cases. B7 checks configuration,
two-fit orchestration, exact zeros versus tiny nonzeros, intercept exclusion,
strength/schema mismatches, actual feature-name ordering, ROC-AUC permutation
arguments, retained negative means, descriptive flags and temporary export
protection. All fitting/experiment execution in those cases uses stand-ins.

Native preparation used Python 3.11.9, NumPy 2.4.6, pandas 3.1.1, scikit-learn
1.9.1 and Matplotlib 3.10.8. No dependencies were added. B6 is committed as
`b189f65`; B7 changes are uncommitted. No model fitting, real permutation
scoring or push was performed by the assistant. Stop before B8 until B7 is
reviewed and continuation requested.

## B8: city-tier fairness at the fixed champion threshold

`notebooks/09_part_b8_fairness.ipynb` has four cells: load the saved B5 champion,
calculate tables/graph, print report text and optionally export evidence. No
training is performed. It uses tuned XGBoost at the unchanged B6 threshold 0.2
on the fixed 800-order holdout. Reusable arithmetic is in `src/train.py`.

### Verified group metrics

| city tier | test orders | actual positives | flagged | risky share | recall   | precision | FPR      | TN  | FP  | FN  | TP  |
| --------- | ----------- | ---------------- | ------- | ----------- | -------- | --------- | -------- | --- | --- | --- | --- |
| Metro     | 634         | 67               | 79      | 0.124606    | 0.447761 | 0.379747  | 0.086420 | 518 | 49  | 37  | 30  |
| Tier-2    | 166         | 18               | 32      | 0.192771    | 0.555556 | 0.312500  | 0.148649 | 126 | 22  | 8   | 10  |

### Absolute gaps and assessment

Before calculating results, this exercise used an illustrative review rule:
absolute gaps <=10 percentage points are acceptable under that rule; larger
gaps are unacceptable and require investigation. This is not a universal
fairness standard or a deployment approval criterion.

| measure             | absolute gap | gap in percentage points | assessment under illustrative rule |
| ------------------- | ------------ | ------------------------ | ---------------------------------- |
| Risky share         | 0.068165     | 6.816541                 | Acceptable                         |
| Recall              | 0.107794     | 10.779436                | Unacceptable; review required      |
| Precision           | 0.067247     | 6.724684                 | Acceptable                         |
| False positive rate | 0.062229     | 6.222890                 | Acceptable                         |

The recall difference triggers review under the chosen rule. Tier-2 has only
18 positive test orders, so all group gaps are indicative; this does not prove
fairness across cities or untested demographics. Required precision is reported
separately: formal equalized odds concerns TPR/recall and FPR, not precision.
Undefined rates remain NA and make the corresponding gap not evaluable.
B6's threshold was selected on this test set, so these estimates can be optimistic.

Proposed mitigation: obtain more representative labeled Tier-2 examples,
aiming for at least 100 positives per group for more stable review, investigate
the gap, then consider retraining and evaluate on a fresh holdout. This is a
proposed investigation only; no data collection, model/feature change or
group-specific threshold was implemented. High-risk flags still require human
review. The notebook graph accompanies both metric and gap tables.

### B8 city-tier fairness run

Python 3.11.9; pandas 3.1.1; scikit-learn 1.9.1. Champion=xgboost; threshold=0.2.

| city_tier | sample_size | actual_positives | flagged_count | predicted_risky_share | recall   | precision | false_positive_rate | tn  | fp  | fn  | tp  |
| --------- | ----------- | ---------------- | ------------- | --------------------- | -------- | --------- | ------------------- | --- | --- | --- | --- |
| Metro     | 634         | 67               | 79            | 0.124606              | 0.447761 | 0.379747  | 0.086420            | 518 | 49  | 37  | 30  |
| Tier-2    | 166         | 18               | 32            | 0.192771              | 0.555556 | 0.312500  | 0.148649            | 126 | 22  | 8   | 10  |

### Absolute gaps

| measure               | metro    | tier_2   | absolute_gap | gap_percentage_points | review_tolerance | assessment                     |
| --------------------- | -------- | -------- | ------------ | --------------------- | ---------------- | ------------------------------ |
| predicted_risky_share | 0.124606 | 0.192771 | 0.068165     | 6.816541              | 0.100000         | acceptable under review rule   |
| recall                | 0.447761 | 0.555556 | 0.107794     | 10.779436             | 0.100000         | unacceptable under review rule |
| precision             | 0.379747 | 0.312500 | 0.067247     | 6.724684              | 0.100000         | acceptable under review rule   |
| false_positive_rate   | 0.086420 | 0.148649 | 0.062229     | 6.222890              | 0.100000         | acceptable under review rule   |

Review rule: an absolute gap <= 10 percentage points is acceptable for this illustrative review; a larger gap is unacceptable under this rule. This is not a fairness guarantee.

Assessment: Review required for recall.

Tier-2 has 166 test orders and only 18 actual positives. Rates/gaps are indicative only; fairness across other demographics is untested. Undefined metrics remain NA, not zero.

Mitigation if gaps are unacceptable: collect more representative labeled Tier-2 examples, aim for at least 100 positives per group for more stable review, then consider retraining and reassess on a fresh holdout. This is a proposed investigation, not a change made here.

The required precision comparison is reported separately from formal equalized odds, which concerns TPR/recall and FPR. B6's test-set threshold selection may make these estimates optimistic. No feature, model or threshold was changed; high-risk flags require human review.

### B8 verification — 11 December 2026

**Gate: PASS — B8. ML audit: PASS for measured subgroup arithmetic
and fixed-model evaluation.** The student completed execution and pasted the report. All four notebook cells executed without fitting;
the graph was visually inspected and protected artifact hashes were unchanged.
Native execution used Python 3.11.9, pandas 3.1.1 and scikit-learn 1.9.1, with
the approved notebook Matplotlib dependency. No dependencies were added.

| Check                                        | Evidence                                                                     | Status |
| -------------------------------------------- | ---------------------------------------------------------------------------- | ------ |
| Fixed champion/threshold and required groups | Saved XGBoost, threshold 0.2; 634 Metro/166 Tier-2 orders                    | PASS   |
| Counts, rates, absolute gaps and assessments | Tables above; hand-calculated metric/gap tests                               | PASS   |
| Small-group limitations and mitigation       | 18 Tier-2 positives; explicit indicative-only conclusion and proposed action | PASS   |
| No model changes                             | No fit calls; all raw/processed/model hashes unchanged                       | PASS   |

Commands: native `.venv/Scripts/python.exe .cache/verify_b8_notebook.py` and
`docker compose run --rm care python -m pytest -q`. Docker passed **127 tests
in 9.04 s**, without warnings, including 7 new B8 arithmetic/export tests.
Optional export to `data/processed/city_tier_fairness.json` was left off; the
export helper refuses overwrites and encodes undefined rates as JSON null.
Completion check: `docker compose run --rm -e PYTHONPATH=/app care python
.cache/audit_b8_completion.py` independently reproduced all group counts/rates
and four gaps from the saved champion and fixed holdout. The pasted table agrees.
The full Docker suite passed **127 tests in 8.47 s**. B8 is ready for the
explicitly requested commit; B9 is authorized. No training or model changes occurred.

## B9: model versioning and reusable inference

**Gate: PASS — B9.** B8 was committed as `03bf006`; the student completed B9
and requested checking the report, updating documentation and committing all
B9 work. No model/scaler fitting was performed during verification.

Run all four cells of `notebooks/10_part_b9_versioning_and_inference.ipynb`.
It reuses the existing fitted models selected only by five-fold training ROC AUC:
**v1 logistic regression** (best untuned baseline) and **v2 tuned XGBoost**.
`save_model_versions()` writes both joblib bundles plus the measured registry
without replacing existing files. Each bundle contains the pipeline, exact
36-column feature schema, operational threshold and provenance/metrics.
The registry states the training source and fixed 3,200 training IDs, model,
key hyperparameters, measured ROC AUC/F1, evaluation threshold and export date.
Registry F1 is measured at 0.5 to match B3/B5; serving flags use the B6 threshold
0.2. The graph accompanies the version metric table in the notebook.

`src/predict.py` implements `load_model(version)`, `predict_one(order_dict)`
and `predict_batch(input_csv, output_csv)`. Inference validates complete cleaned
fields/types, reuses `build_features`, looks up the saved customer segment,
aligns all 36 features and calls the fitted v2 pipeline. Unknown customers and
invalid fields are rejected. Optional target/supplied derived fields are ignored.
Both modes use `>= RISK_THRESHOLD`. Batch returns `order_id`, `risk_probability`
and boolean `flag` in original row order, writing the same values to a new CSV.
Models/mapping are cached; `clear_prediction_cache()` explicitly refreshes them.
No statistics are fitted during loading, export or inference.

**Importance:** versioning makes each result traceable to its model and feature
contract. Matching single/batch outputs establishes consistent scoring for the
later agent, API and offline review. A flag requests human review, never an
automatic refund or rejection.

### B9 model versioning and inference run

| version | file         | training_data                                             | model               | key_hyperparameters                                                                                                         | roc_auc  | f1       | evaluation_threshold | date       |
| ------- | ------------ | --------------------------------------------------------- | ------------------- | --------------------------------------------------------------------------------------------------------------------------- | -------- | -------- | -------------------- | ---------- |
| v1      | model_v1.pkl | data/processed/orders_model.csv (fixed 3200 training IDs) | logistic_regression | C=1.0, l1_ratio=0.0, solver=lbfgs, max_iter=2000                                                                            | 0.790111 | 0.342857 | 0.500000             | 2026-12-11 |
| v2      | model_v2.pkl | data/processed/orders_model.csv (fixed 3200 training IDs) | xgboost             | n_estimators=300, max_depth=2, learning_rate=0.03, subsample=0.7, colsample_bytree=1.0, reg_lambda=10.0, min_child_weight=1 | 0.792793 | 0.361905 | 0.500000             | 2026-12-11 |

Both versions loaded. Active model=v2; risk threshold=0.2 (>=).
20 fixed varied orders: maximum single/batch gap=0; CSV round-trip gap=0. Flags and row order agree.

Importance: saved versions preserve the exact fitted pipelines and 36-feature schema. Single-order and CSV predictions share stateless feature engineering and the saved customer-segment lookup; no training or refitting occurs. Unknown customers are rejected rather than guessed.

Models were selected by training CV only. Registry F1 uses 0.5; serving uses the B6 test-selected 0.2 threshold, which may be optimistic. Synthetic data, global cleaning/segmentation, customer overlap and post-delivery features limit generalization. High-risk flags require human review. Full timing/API checks belong to Part F.

### Historical B9 preparation verification — 11 December 2026

The following describes preparation before the student exported the canonical
versions; its pending statuses are superseded by the completion review below.

**ML audit: PASS for temporary export/reload, feature parity and inference
checks; canonical B9 artifacts and the full Part B gate remain PENDING.**

| Criterion                                 | Evidence                                                                                                            | Status           |
| ----------------------------------------- | ------------------------------------------------------------------------------------------------------------------- | ---------------- |
| B.9 CV-only version selection             | Saved training CV selects logistic v1 and tuned XGBoost v2                                                          | PASS             |
| B.9 serialization and registry            | Real fitted sources exported/reloaded in temporary roots; actual metrics match B3/B5                                | PASS (temporary) |
| B.9 complete cleaned-order validation     | Missing fields, bad types/categories, unknown customers and empty batches rejected                                  | PASS             |
| B.9 shared feature contract               | 20 predictions match their saved training-feature rows within 1e-9                                                  | PASS             |
| B.9 single/batch parity                   | 20 fixed rows spanning the table and both city tiers; maximum difference 0, CSV difference 0; flags/order identical | PASS             |
| B.9 no fitting or protected-file changes  | Fit methods forbidden during tests/notebook check; existing raw/processed/model SHA-256 hashes unchanged            | PASS             |
| B.9 canonical model versions and registry | Created by the student's first notebook cell                                                                        | PENDING          |
| B.9 student report and full B gate        | Paste cell 4 output above, then request review                                                                      | PENDING          |

Commands executed: `docker compose run --rm care python -m pytest -q
tests/test_prediction.py` (**16 passed in 3.42 s**), then
`docker compose run --rm care python -m pytest -q` (**143 passed in 8.71 s**).
Native notebook/graph verification:
`.venv/Scripts/python.exe .cache/verify_b9_notebook.py` executed all four cells
in a temporary workspace, using the approved notebook environment; the graph
was visually inspected. The delivered notebook is left unexecuted for the
student's canonical export. The `.cache` helper is temporary audit tooling;
reproduce the workflow through the delivered notebook and committed tests.
No dependencies were added. New B9 work is uncommitted pending student review.

Synthetic data, full-data cleaning/segmentation, repeated customers across the
order split and post-delivery features remain limitations. Threshold 0.2 was
selected using the prescribed test cost and may be optimistic. B8 fairness
findings remain indicative. No additional selection or fitting occurred. Full
100-call/4,000-row timing and HTTP checks belong to Part F, not this step.

### B9 completion review — 11 December 2026

**Gate: PASS — B9. ML audit: PASS for saved model provenance, registry metrics,
shared inference features and numerical parity.** The pasted report is correct;
no reported metric required correction. Four nonempty notebook code cells have
saved execution counts and successful outputs; the extra empty trailing cell
is harmless and is preserved. The actual version comparison graph was visually
inspected and agrees with the numerical table.

| Criterion ID   | Requirement                                                    | Evidence                                                                                                             | Status | Action needed |
| -------------- | -------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- | ------ | ------------- |
| B.9-versions   | Both real fitted versions load                                 | `load_model("v1")` and `load_model("v2")`; all 800 holdout scores exactly match the saved B4/B5 source pipelines     | PASS   | None          |
| B.9-registry   | Actual model, settings, training source, date and metrics      | Both bundle metadata rows match `models/model_registry.md` and the pasted report                                     | PASS   | None          |
| B.9-features   | Reuse training preprocessing with no fitting                   | Cleaned-input inference reproduces the exact 4,000 x 36 saved modelling feature table, including order and dtype     | PASS   | None          |
| B.9-parity     | At least 20 orders; 1e-9 in memory, 1e-6 after CSV             | Fixed rows spanning all 4,000 orders and both city tiers; maximum differences 0 and 0; flags and row order identical | PASS   | None          |
| B.9-validation | Input and artifact errors, target exclusion, safe output paths | 16 focused B9 tests in the full suite; missing fields, unknown IDs, bad types/schema and overwrite rejection covered | PASS   | None          |
| B.9-protection | No fitting or changes to source data/models during audit       | Fit methods prohibited; generator/raw/processed/model SHA-256 hashes unchanged before/after audit                    | PASS   | None          |

Independent canonical metrics: v1 ROC AUC **0.790111065405183**, F1 at 0.5
**0.34285714285714286**; v2 ROC AUC **0.7927930892636774**, F1 at 0.5
**0.3619047619047619**. Operational serving remains v2 at threshold **0.2**.
These reproduce B3/B5 and the student's registry; neither version was selected
using test performance. No new graph was needed: the executed notebook already
contains the comparison graph accompanying the metric table.

Commands executed from the repository root:

```powershell
docker compose run --rm care python -m pytest -q
docker compose run --rm -e PYTHONPATH=/app care python .cache/verify_b9_saved.py
```

The full suite passed **143 tests in 9.21 s**. The saved-evidence audit rechecked
B1, B3, B4, B5, B6 and recorded B7 evidence, then checked the fixed B2 split,
canonical B9 bundles/registry, all-row feature parity, B8 fairness and 20-order
inference parity. An initial notebook audit assumed exactly four code cells;
it was corrected to count nonempty cells after observing the harmless trailing
empty cell. The corrected audit passed; no project logic or student evidence
was changed for that check. `.cache` audit scripts/logs are temporary and are
not committed; reproduce B9 via the delivered notebook and pytest suite.

Changed B9 paths: `src/predict.py`, `tests/test_prediction.py`,
`notebooks/10_part_b9_versioning_and_inference.ipynb`, `models/model_v1.pkl`,
`models/model_v2.pkl`, `models/model_registry.md`, `README.md` and this report.
The user authorized committing all these changes. No push or Part C work was
requested or performed.

## Part B completion gate — 11 December 2026

**Gate: PASS — Part B. ML audit: PASS within the recorded-run verification
limits below.** This is a project gate, not a grading guarantee or authorization
to begin Part C.

| Criterion ID   | Requirement                                                               | Evidence                                                                                                                                                           | Status | Action needed |
| -------------- | ------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------ | ------------- |
| B.1            | K=2–6 scores, justified K, named profiles and reproducible saved segments | B1 report/notebook; K=3 inertia/silhouette recomputed, saved pipeline labels and 1,048-customer mapping match, joined orders reproduce                             | PASS   | None          |
| B.2            | Fixed 80/20 stratified split and numeric segment encoding                 | Exact saved membership validated; train 2,858/342 and test 715/85 negatives/positives; exact 36-feature contract                                                   | PASS   | None          |
| B.3            | Naive accuracy and scaled logistic metrics/confusion matrix               | B3 measured tables and saved-pipeline evaluation; scaler statistics checked against the 3,200 training rows                                                        | PASS   | None          |
| B.4            | Three baselines, training-only five-fold CV and overfitting assessment    | Saved fold mean/std arithmetic and all train/test comparison predictions rechecked; pipeline/CV configuration tests                                                | PASS   | None          |
| B.5            | Required searches, combinations, parameters and CV champion               | Saved 9 RF and 12 XGBoost candidates/fold arithmetic, best parameters and fitted-estimator metrics verified; v1/v2 selected by CV                                  | PASS   | None          |
| B.6            | Four threshold costs and cheapest shared threshold                        | Recomputed costs 6,465 / 7,260 / 7,455 / 7,935 INR; threshold 0.2 unique minimum, same serving constant                                                            | PASS   | None          |
| B.7            | L1/L2 zeros, forest OOB, impurity/permutation and interpretation          | Executed notebook/report: L1 8 exact zeros, L2 0; 36 coefficient mappings; same 10 importance features and low-signal arithmetic checked; OOB 0.904375             | PASS   | None          |
| B.8            | Group sizes, positive counts, rates/gaps, acceptability and mitigation    | Canonical v2 reproduces all rates/gaps at 0.2; Metro 634/67 and Tier-2 166/18 orders/positives; 10.779436 pp recall gap requires review                            | PASS   | None          |
| B.9            | Both joblib versions, registry and shared single/batch inference          | Canonical audit above; actual registry metrics and 20-row strict parity                                                                                            | PASS   | None          |
| B-AC-report    | All required measured tables and interpretations                          | B1–B9 sections above; confusion counts, CV/search, costs, interpretation and fairness tables present; notebook comparison graphs supplement them                   | PASS   | None          |
| B-AC-integrity | Correct selection, preprocessing and disclosed limitations                | CV-only model selection; train-fitted modelling scaler/pipelines; explicit required test-threshold exception and global preprocessing/customer-overlap limitations | PASS   | None          |
| B-AC-artifacts | Versions load; registry agrees; threshold is cheapest                     | `models/model_v1.pkl`, `models/model_v2.pkl`, `models/model_registry.md`, B6 evidence JSON and canonical audit                                                     | PASS   | None          |
| B-AC-checks    | Available tests pass without training                                     | Full Docker suite: 143 passed; protected file hashes unchanged during saved-evidence audit                                                                         | PASS   | None          |

Verification limits: no scaler/model/CV/search fit was repeated. K=2–6 candidate
scores other than saved K=3 and B7 L1/L2/permutation measurements are checked
against the student's executed notebook/report, not independently regenerated.
B7 optional interpretation-model export was not enabled. Saved fold/candidate
arithmetic and fitted-model metrics were independently checked; those checks
do not amount to a fresh training reproduction. Existing B1–B8 review records
and commits remain the provenance for the student's manual runs.

Required limitations remain: synthetic data; deliberate all-data cleaning and
segmentation; 468 shared customers across the mandated order split; actual
post-delivery features; optimistic test-selected threshold; small fairness
positive groups. Flags require human review. Part F will measure actual
100-call/4,000-row timing and API behavior; no speedup or API acceptance is
claimed here. No new dependencies, model tuning or changes to raw data occurred.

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

## Next authorized work

Part B is complete and the gate passes. Stop here: Part C requires the user
to authorize continuation. All future model training, CV and search fitting
remain manual by the student. Timing and HTTP checks remain in Part F.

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
