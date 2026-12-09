# Part B modelling report

## Status

The student completed the manual B1 segmentation run and recorded the measured
K comparison, chosen K and named segment profiles below. The notebook records
successful artifact export and reload checks. **All model fitting was performed
manually by the student.** B1 acceptance review remains pending; B2–B9 have not
started.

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
segments. These statements reflect the student's saved notebook outputs;
the assistant has not independently rerun the fitted-artifact checks.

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

B2–B9, all refund-risk models, splits, CV, tuning, thresholds, fairness, registry
and inference remain pending. This document does not claim a passing Part B gate.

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
