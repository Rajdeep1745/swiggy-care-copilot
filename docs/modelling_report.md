# Part B modelling report

## Status

The student completed the manual B1 segmentation run and recorded the measured
K comparison, chosen K and named segment profiles below. The notebook records
successful artifact export and reload checks. **All model fitting was performed
manually by the student.** B1 and B2 verification passed on 9 December 2026.
The student completed the B2 notebook run, exported split membership and the
feature schema, and passed the notebook's reload checks. No model or scaler was
fitted during B2. B3–B9 have not started.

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

B3–B9, all refund-risk model fitting, CV, tuning, thresholds, fairness, registry
and inference remain pending. This document does not claim a passing Part B
gate. Start B3 only when the student requests continuation; all model training
will remain manual by the student.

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
