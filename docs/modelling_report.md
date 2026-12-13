# Part B — Refund-risk modelling

Used customer segments and order features to predict refund requests. Selected models by five-fold training ROC AUC; evaluated the selected models on the fixed holdout.

## B1 — Customer segmentation

### Method

Built 1,048 customer rows using `orders_last_90d`, `avg_order_value_inr` and `customer_tenure_days`. Standardized the full customer table and fitted K-Means for K=2–6 with seed 42 and `n_init=10`. Chose K using inertia and silhouette. Used customer-weighted means and order-weighted refund rates to profile and name the groups. Refund labels were not clustering inputs.

### Results

#### K comparison

| k   | inertia     | silhouette | inertia_drop_pct |
| --- | ----------- | ---------- | ---------------- |
| 2   | 1473.633819 | 0.533694   | NA               |
| 3   | 465.906147  | 0.700049   | 68.383859        |
| 4   | 362.447989  | 0.582470   | 22.205794        |
| 5   | 305.233051  | 0.577652   | 15.785696        |
| 6   | 260.350468  | 0.491857   | 14.704365        |

Chosen K: 3

K=3 was selected because inertia decreases by 68.38% from K=2 to K=3, while subsequent reductions are much smaller. K=3 also achieves the highest silhouette score, 0.700049, among the evaluated values. Together, these measures support three well-separated groups without the additional fragmentation introduced by larger K values.

#### Segment profiles

| segment | customer_count | orders_last_90d | avg_order_value_inr | customer_tenure_days | order_count | refund_rate | business_name                        |
| ------- | -------------- | --------------- | ------------------- | -------------------- | ----------- | ----------- | ------------------------------------ |
| 0       | 366            | 2.221311        | 325.948087          | 60.986339            | 675         | 0.114074    | Low Frequency, Medium Value Customer |
| 1       | 412            | 14.004854       | 278.584951          | 704.572816           | 2605        | 0.099040    | High Frequency, Low Value Customer   |
| 2       | 270            | 5.122222        | 740.003704          | 510.992593           | 720         | 0.127778    | Low Frequency, High Value Customer   |

Saved `models/segmenter.pkl`, `data/processed/customer_segments.csv` and `orders_model.csv`. Predictions from the saved K=3 pipeline reproduced the customer mapping. Recorded K=2/4/5/6 results were not refitted during saved-artifact verification.

## B2 — Fixed split and model feature contract

### Method

Its helpers in `src/train.py` make the prescribed order-level 80/20 split with `random_state=42`, stratified on `refund_requested`, retaining the saved order-table row order. IDs and city tier remain in the complete split tables for joins and fairness, but are excluded from model predictors. Used these memberships throughout modelling.

### Results

#### Split and features

| split | orders | no_refund | refund | refund_rate |
| ----- | ------ | --------- | ------ | ----------- |
| train | 3200   | 2858      | 342    | 0.106875    |
| test  | 800    | 715       | 85     | 0.106250    |

The training refund rate is 10.6875%; the test rate is 10.6250%. Integer class counts prevent identical rates. There are 468 customers represented in both sets, which is a limitation of the mandated order-level split. No test metrics were used to select inputs or change the split.

The ordered schema contains 36 float64 predictors: 19 numeric/boolean features, 14 fixed Part A one-hot indicators, and 3 segment indicators. Raw category strings are excluded in favor of their encodings. `distance_band` is excluded because continuous distance is already included; no additional distance encoding is used. IDs, target, raw date, city and the raw segment label are excluded. `MODEL_FEATURES` defines the exact order, shared by batch and target-free single-order preparation.

`build_model_pipeline` constructs an unfitted scaler/estimator pipeline. Fitted preprocessing within the training pipeline and separately within each CV fold. Global Part A cleaning and B1 segmentation remain disclosed simplifications.

`save_split_contract` explicitly creates `data/processed/order_split.csv` and `data/processed/model_feature_schema.json`. The JSON records feature order, split settings, class counts, exclusions and a row-order-aware parsed-table hash. Existing files are protected from replacement. Saved both split-contract files and verified their membership and feature order.

#### Verification

| split | orders | no_refund | refund | refund_rate |
| ----- | ------ | --------- | ------ | ----------- |
| train | 3200   | 2858      | 342    | 0.106875    |
| test  | 800    | 715       | 85     | 0.106250    |

Model feature count: 36

Customers present in both splits: 468

Split: 80/20, stratified on refund_requested, random_state=42.

No model or scaler was fitted during B2.

## B3 — Baselines

### Method

The always-no-refund baseline achieved 89.375% accuracy but missed all 85 positive test orders. The majority class therefore makes accuracy alone misleading; recall, F1 and ROC AUC describe the refund-detection task more clearly.

Fitted a training-only `StandardScaler`/logistic-regression pipeline with L2 regularization (`l1_ratio=0.0`), `C=1.0`, `solver=lbfgs`, `max_iter=2000` and seed 42. Used probability threshold 0.5, the positive class labelled 1, and zero for undefined precision/recall/F1. Saved the fitted baseline as `models/logistic_baseline.pkl`.

### Results

#### Test metrics

| model               | threshold | tn  | fp  | fn  | tp  | accuracy | precision | recall   | f1       | roc_auc  |
| ------------------- | --------- | --- | --- | --- | --- | -------- | --------- | -------- | -------- | -------- |
| always_no_refund    | 0.500000  | 715 | 0   | 85  | 0   | 0.893750 | 0.000000  | 0.000000 | 0.000000 | 0.500000 |
| logistic_regression | 0.500000  | 713 | 2   | 67  | 18  | 0.913750 | 0.900000  | 0.211765 | 0.342857 | 0.790111 |

#### Logistic confusion matrix

| actual        | predicted_no_refund (0) | predicted_refund (1) |
| ------------- | ----------------------- | -------------------- |
| no_refund (0) | TN=713                  | FP=2                 |
| refund (1)    | FN=67                   | TP=18                |

Rows are actual classes; columns are predicted classes. ROC AUC uses positive-class probabilities.

Fitted the scaler and logistic model on training rows only; the test set was used for evaluation.

## B4 — Ensemble baselines and stratified cross-validation

### Method

It imports shared helpers from `src/train.py`, validates the saved B2 split/schema and reuses the fitted B3 logistic pipeline. Its logistic settings are checked against the fresh CV specification. No full-training logistic refit is required in B4; CV uses fresh clones of the same pipeline configuration.

#### Fixed untuned model specifications

| Model               | Preprocessing                  | Fixed settings                                                                                                                                                 |
| ------------------- | ------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Logistic regression | StandardScaler inside pipeline | B3 L2 baseline: C=1.0, l1_ratio=0.0, lbfgs, max_iter=2000, seed=42                                                                                             |
| Random Forest       | Passthrough                    | 200 trees, max_depth=None, min_samples_leaf=1, max_features=sqrt, bootstrap=True, oob_score=True, seed=42, n_jobs=1                                            |
| XGBoost             | Passthrough                    | 200 trees, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, binary:logistic, logloss, hist, device=cpu, seed=42, n_jobs=1 |

These starting settings were fixed before examining ensemble test results. Tree models do not require scaling; logistic scaling stays inside its pipeline. Factories construct unfitted objects and make no network calls.

#### Evaluation method

`fit_ensemble_baselines` explicitly fits Random Forest and XGBoost on X_train and y_train only. `cross_validate_baselines` is also a training function: it runs 15 fresh fits, 3 models × 5 training folds, with StratifiedKFold(n_splits=5, shuffle=True, random_state=42), scoring=roc_auc and error_score=raise. All models reuse identical folds. Entire pipelines are cloned, so logistic scaling is fitted inside each training fold. Both CV and estimator workers are limited to one; CV standard deviation uses ddof=0.

`compare_baselines` performs prediction only. It reports each fitted model's test confusion counts, accuracy, precision, recall, F1 and probability-based ROC AUC at threshold 0.5, plus training ROC AUC, CV AUC mean/std and the training minus mean CV gap. Used the measured train–CV gaps below to assess overfitting. No model, hyperparameter or threshold is selected from test performance in B4.

The optional explicit export writes `models/baseline_comparison.pkl`, containing the three intermediate models, ordered feature names, measured comparison and CV results. The helper refuses replacement; the analysis includes prediction- only reload checks. This does not create final model_v1/v2 or registry entries. Exported this artifact and passed the experiment’s reload checks.

### Results

Test threshold=0.5. Five-fold stratified training-only CV: shuffle=True, random_state=42, scoring=roc_auc, std ddof=0; all workers=1.

#### Fold scores

| model               | fold_1   | fold_2   | fold_3   | fold_4   | fold_5   | cv_roc_auc_mean | cv_roc_auc_std |
| ------------------- | -------- | -------- | -------- | -------- | -------- | --------------- | -------------- |
| logistic_regression | 0.782497 | 0.769128 | 0.715652 | 0.779563 | 0.771365 | 0.763641        | 0.024502       |
| random_forest       | 0.758214 | 0.738135 | 0.704314 | 0.772177 | 0.721160 | 0.738800        | 0.024461       |
| xgboost             | 0.787845 | 0.764603 | 0.721745 | 0.760121 | 0.753319 | 0.757526        | 0.021326       |

#### Three-model comparison

| model               | threshold | test_tn | test_fp | test_fn | test_tp | test_accuracy | test_precision | test_recall | test_f1  | test_roc_auc | train_roc_auc | cv_roc_auc_mean | cv_roc_auc_std | train_minus_cv_auc |
| ------------------- | --------- | ------- | ------- | ------- | ------- | ------------- | -------------- | ----------- | -------- | ------------ | ------------- | --------------- | -------------- | ------------------ |
| logistic_regression | 0.500000  | 713     | 2       | 67      | 18      | 0.913750      | 0.900000       | 0.211765    | 0.342857 | 0.790111     | 0.786664      | 0.763641        | 0.024502       | 0.023023           |
| random_forest       | 0.500000  | 714     | 1       | 69      | 16      | 0.912500      | 0.941176       | 0.188235    | 0.313725 | 0.718963     | 1.000000      | 0.738800        | 0.024461       | 0.261200           |
| xgboost             | 0.500000  | 712     | 3       | 65      | 20      | 0.915000      | 0.869565       | 0.235294    | 0.370370 | 0.771551     | 0.912769      | 0.757526        | 0.021326       | 0.155242           |

#### Training versus CV assessment

- logistic_regression: training AUC 0.786664, mean CV AUC 0.763641, gap 0.023023. The modest gap is similar in magnitude to the 0.024502 fold standard deviation and suggests limited training optimism. It is the strongest untuned baseline because its mean training CV AUC is highest; test AUC is not used for this preference.
- random_forest: training AUC 1.000000, mean CV AUC 0.738800, gap 0.261200. This large gap, far exceeding its 0.024461 fold standard deviation, suggests severe overfitting. Its test recall, F1 and AUC are descriptive results, not reasons for model selection or rejection.
- xgboost: training AUC 0.912769, mean CV AUC 0.757526, gap 0.155242. This substantial gap exceeds its 0.021326 fold standard deviation and suggests overfitting worth investigating through training-only CV tuning in B5. Its higher test recall and F1 at threshold 0.5 are descriptive and do not determine selection.

Random Forest OOB accuracy: 0.904375.

Ran all ensemble fitting and CV manually. No model or hyperparameter was selected using test performance.

## B5 — Bounded tuning and CV-only model selection

### Method

Used the fixed B2 membership/schema and B4 untuned CV scores. Both searches fitted only the training folds and refitted their winning configuration on the full training set.

#### Fixed search design

| Search                     | Parameter space                                              | Candidate count | Five-fold fits | Final refits |
| -------------------------- | ------------------------------------------------------------ | --------------- | -------------- | ------------ |
| Random Forest GridSearchCV | n_estimators 100/200/300; max_depth 4/8/None                 | 9               | 45             | 1            |
| XGBoost RandomizedSearchCV | 3 choices each for 7 parameters; 2,187 possible combinations | 12 sampled      | 60             | 1            |

The XGBoost space is: n_estimators 100/200/300, max_depth 2/3/5, learning_rate 0.03/0.05/0.1, subsample 0.7/0.85/1.0, colsample_bytree 0.7/0.85/1.0, reg_lambda 1/5/10 and min_child_weight 1/5/10. All spaces are fixed before evaluating tuned test output. The randomized search uses n_iter=12 and seed 42. Its budget exceeds the small nine-candidate RF grid because its space is larger.

Both searches use the same five-fold stratified training partitions (shuffle True, seed 42), scoring roc_auc, refit True, return_train_score True and error_score raise. Search workers, estimator workers and pre_dispatch are all one. Random Forest retains OOB scoring; XGBoost remains CPU/hist. Pipelines are passed whole to the searches; no test data or early-stopping eval_set is supplied. The total planned workload is 105 fold fits plus 2 final refits, or 107 fits.

ROC AUC compares ranking across thresholds for the imbalanced refund target. Precision, recall and F1 are also reported because ranking does not directly express business cost or behavior at the fixed 0.5 reporting threshold.

#### Selection and reporting contracts

`select_tuning_models` identifies the best untuned baseline from B4's mean training CV AUC and chooses the tuned champion from the two searches' best_score_ values only. Its interface takes no test features, labels or metric table. Exact ties use alphabetical model name. The best untuned baseline supports later v1 versioning and the tuned champion supports later v2; no final version files or registry entries are produced in B5.

If the strongest untuned baseline exceeds the tuned champion's CV AUC, the report must disclose that limitation while retaining the brief's requirement to choose the champion among tuned models. No test-based exception is allowed. Selecting the best among searched CV scores can also make that CV estimate optimistic; it is not independent validation evidence.

`summarize_tuning` derives actual candidate counts from cv_results_, best_params_, best CV scores/std, fold-fit counts and threshold-0.5 test metrics from each best_estimator_. It performs prediction only after CV selection. No graph uses hypothetical tuned scores.

The optional explicit export writes `models/tuning_results.pkl`, preserving fitted searches, full cv_results_, baseline CV evidence, selected model names, feature order and measured summary. It refuses replacement and has prediction- only reload checks. Saved this artifact and passed the reload checks. Subsequently loaded it for prediction-only verification.

### Results

Both searches used five-fold stratified training-only CV, shuffle=True, seed=42, scoring=roc_auc and one worker; test threshold=0.5.

ROC AUC was chosen to compare ranking across thresholds on the imbalanced target. Precision, recall and F1 are also reported because ranking does not directly express business cost or the behavior at threshold 0.5.

#### Search summary

| model         | search             | candidates | cv_fits | final_refits | best_params                                                                                                                                                                                         | best_cv_roc_auc | best_cv_std | threshold | test_tn | test_fp | test_fn | test_tp | test_accuracy | test_precision | test_recall | test_f1  | test_roc_auc |
| ------------- | ------------------ | ---------- | ------- | ------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------- | ----------- | --------- | ------- | ------- | ------- | ------- | ------------- | -------------- | ----------- | -------- | ------------ |
| random_forest | GridSearchCV       | 9          | 45      | 1            | {"model__max_depth": 4, "model__n_estimators": 200}                                                                                                                                                 | 0.761813        | 0.034583    | 0.500000  | 715     | 0       | 70      | 15      | 0.912500      | 1.000000       | 0.176471    | 0.300000 | 0.776388     |
| xgboost       | RandomizedSearchCV | 12         | 60      | 1            | {"model__colsample_bytree": 1.0, "model__learning_rate": 0.03, "model__max_depth": 2, "model__min_child_weight": 1, "model__n_estimators": 300, "model__reg_lambda": 10.0, "model__subsample": 0.7} | 0.772457        | 0.026233    | 0.500000  | 714     | 1       | 66      | 19      | 0.916250      | 0.950000       | 0.223529    | 0.361905 | 0.792793     |

#### Untuned and tuned comparison

| model               | stage   | cv_roc_auc_mean | cv_roc_auc_std | test_precision | test_recall | test_f1  | test_roc_auc |
| ------------------- | ------- | --------------- | -------------- | -------------- | ----------- | -------- | ------------ |
| logistic_regression | untuned | 0.763641        | 0.024502       | 0.900000       | 0.211765    | 0.342857 | 0.790111     |
| random_forest       | untuned | 0.738800        | 0.024461       | 0.941176       | 0.188235    | 0.313725 | 0.718963     |
| xgboost             | untuned | 0.757526        | 0.021326       | 0.869565       | 0.235294    | 0.370370 | 0.771551     |
| random_forest       | tuned   | 0.761813        | 0.034583       | 1.000000       | 0.176471    | 0.300000 | 0.776388     |
| xgboost             | tuned   | 0.772457        | 0.026233       | 0.950000       | 0.223529    | 0.361905 | 0.792793     |

Best untuned baseline by training CV: logistic_regression (0.763641); saved as v1.

Tuned champion by training CV: xgboost (0.772457); saved as v2.

Tie rule: alphabetical model name for exact CV-score ties.

Test metrics were reported from best_estimator_ after CV selection and did not determine any model or hyperparameter choice. Selecting the best score among candidates makes the reported CV score optimistic; it is not an independent estimate.

## B6 — Business-cost threshold

### Method

Scored the tuned XGBoost champion on the fixed 800-order test set and compared the four prescribed thresholds without refitting.

### Results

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

Risk flags require human review; this synthetic analysis does not approve refunds or reject customers automatically.

## B7 — Regularization and feature interpretation

### Method

It loads the unchanged B2 split/schema and the saved **untuned B4 Random Forest**. The same forest supplies OOB accuracy, training impurity and test permutation importance; the tuned B5 XGBoost champion and B6 threshold are not changed. All reusable experiment/reporting functions live in `src/train.py`.

#### Paired L1/L2 experiment — configuration

Both models use separate train-only StandardScaler pipelines, identical B2 training rows, C=1.0, solver liblinear, max_iter=2000 and random_state=42. In the pinned scikit-learn 1.9 API, L1 uses l1_ratio=1.0 and L2 uses 0.0, avoiding deprecated penalty arguments. This solver supports both penalties, unlike lbfgs for L1. These fresh fits are an interpretation experiment; they do not replace the original B3 logistic baseline or reselect an inference model.

`regularization_report` validates matching solver/strength, binary class order and the exact 36-column input schema. It counts feature coefficients equal to zero exactly, excluding intercepts, and reports each L1-removed feature name. Tiny nonzero coefficients remain nonzero.

The run produced 8 exact-zero L1 feature coefficients and 0 exact-zero L2 coefficients. The exact removed names and matching-strength settings are recorded below; all model/scaler fits were performed.

The untuned Random Forest supplied both impurity and permutation importance. Its out-of-bag accuracy was 0.904375. Reported the same ten features under both methods.

#### Permutation importance

`forest_permutation_report` scores the fixed forest on the 800-row test set with scoring roc_auc, n_repeats=10, random_state=42 and n_jobs=1. It evaluates all 36 input columns (360 perturbed scores plus baseline), then reports the **same ten features selected earlier by training impurity**, in the same order. No feature is selected using test permutation scores and no model is refitted.

Reported values are the mean ROC AUC drop and shuffle standard deviation. Negative values are retained. The descriptive `mean <= std` flag indicates no clear positive marginal signal under that rule; it is not a significance test, confidence interval or proof of no causal effect. Correlated predictors can mask contributions, and shuffling a single one-hot column can create unusual category combinations. Interpret the actual measured results without calling uncertain features proven noise or changing the input schema.

The table is accompanied by paired impurity/permutation graphs on separate numeric scales. Ran the experiment and recorded the results below; did not repeat it during verification or use its results to select features.

### Results

L1 and L2: same B2 training rows, separate train-only StandardScaler fits, liblinear, C=1.0, max_iter=2000, seed=42. L1 l1_ratio=1.0; L2 l1_ratio=0.0. Exact-zero counts exclude intercepts.

#### L1/L2 coefficient sparsity

| penalty | solver    | C        | l1_ratio | feature_count | exact_zero_count | nonzero_count |
| ------- | --------- | -------- | -------- | ------------- | ---------------- | ------------- |
| L1      | liblinear | 1.000000 | 1.000000 | 36            | 8                | 28            |
| L2      | liblinear | 1.000000 | 0.000000 | 36            | 0                | 36            |

Exact L1-removed feature names: delivery_distance_km, promised_eta_min, value_per_item, cuisine_category_North Indian, payment_mode_Card, payment_mode_Wallet, segment_1, segment_2.

Forest source: B4 untuned Random Forest; OOB accuracy=0.904375.

#### Top ten impurity features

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

#### Permutation importance for the same ten features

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

Ran both logistic fits and permutation scoring manually. Test importance is reporting only; no input feature, model or threshold was selected or changed. The B5 champion and B6 threshold remain unchanged.

The optional explicit save creates `models/interpretation_results.pkl` with working L1/L2 pipelines, coefficient tables, forest OOB/importance evidence and permutation settings. It refuses replacement and includes reload checks. The forest is referenced from its B4 archive; it is not overwritten. No B7 artifact has been created during verification, and no final model_v1/v2 files are produced.

## B8 — City-tier fairness

### Method

Evaluated tuned XGBoost at threshold 0.2 on the fixed 800-order holdout.

### Results

| city_tier | sample_size | actual_positives | flagged_count | predicted_risky_share | recall   | precision | false_positive_rate | tn  | fp  | fn  | tp  |
| --------- | ----------- | ---------------- | ------------- | --------------------- | -------- | --------- | ------------------- | --- | --- | --- | --- |
| Metro     | 634         | 67               | 79            | 0.124606              | 0.447761 | 0.379747  | 0.086420            | 518 | 49  | 37  | 30  |
| Tier-2    | 166         | 18               | 32            | 0.192771              | 0.555556 | 0.312500  | 0.148649            | 126 | 22  | 8   | 10  |

#### Absolute gaps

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

## B9 — Model versioning and inference

### Method

Selected v1 logistic regression as the best untuned baseline and v2 tuned XGBoost as the champion using training CV. Each saved bundle contains the fitted pipeline, 36-column schema, threshold and metrics. Registry F1 uses 0.5; operational flags use 0.2.

`src/predict.py` implements `load_model(version)`, `predict_one(order_dict)` and `predict_batch(input_csv, output_csv)`. Inference validates complete cleaned fields/types, reuses `build_features`, looks up the saved customer segment, aligns all 36 features and calls the fitted v2 pipeline. Unknown customers and invalid fields are rejected. Optional target/supplied derived fields are ignored. Both modes use `>= RISK_THRESHOLD`. Batch returns `order_id`, `risk_probability` and boolean `flag` in original row order, writing the same values to a new CSV. Models/mapping are cached; `clear_prediction_cache()` explicitly refreshes them. No statistics are fitted during loading, export or inference.

versioning makes each result traceable to its model and feature contract. Matching single/batch outputs establishes consistent scoring for the later agent, API and offline review. A flag requests human review, never an automatic refund or rejection.

### Results

| version | file         | training_data                                             | model               | key_hyperparameters                                                                                                         | roc_auc  | f1       | evaluation_threshold | date       |
| ------- | ------------ | --------------------------------------------------------- | ------------------- | --------------------------------------------------------------------------------------------------------------------------- | -------- | -------- | -------------------- | ---------- |
| v1      | model_v1.pkl | data/processed/orders_model.csv (fixed 3200 training IDs) | logistic_regression | C=1.0, l1_ratio=0.0, solver=lbfgs, max_iter=2000                                                                            | 0.790111 | 0.342857 | 0.500000             | 2026-12-11 |
| v2      | model_v2.pkl | data/processed/orders_model.csv (fixed 3200 training IDs) | xgboost             | n_estimators=300, max_depth=2, learning_rate=0.03, subsample=0.7, colsample_bytree=1.0, reg_lambda=10.0, min_child_weight=1 | 0.792793 | 0.361905 | 0.500000             | 2026-12-11 |

Both versions loaded. Active model=v2; risk threshold=0.2 (>=). 20 fixed varied orders: maximum single/batch gap=0; CSV round-trip gap=0. Flags and row order agree.

saved versions preserve the exact fitted pipelines and 36-feature schema. Single-order and CSV predictions share stateless feature engineering and the saved customer-segment lookup; no training or refitting occurs. Unknown customers are rejected rather than guessed.

Models were selected by training CV only. Registry F1 uses 0.5; serving uses the B6 test-selected 0.2 threshold, which may be optimistic. Synthetic data, global cleaning/segmentation, customer overlap and post-delivery features limit generalization. High-risk flags require human review. Full timing/API checks belong to Part F.

## Limitations and inference contract

Full-customer scaling and clustering, before the later order split, are assignment-prescribed simplifications. They are not train-only preprocessing; later refund-model preprocessing must still be fitted inside training/CV folds. Part A cleaning also used full-data statistics. All data is synthetic.

Known customer IDs receive their saved segment by lookup. An unknown customer ID raises a controlled validation error; no arbitrary cluster or default segment is assigned. The saved pipeline contains both the scaler and K-Means for reproducibility. The export checks its labels against the mapping and refuses to overwrite existing B1 artifacts.
