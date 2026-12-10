# Refund-risk model registry

| version | file         | training_data                                             | model               | key_hyperparameters                                                                                                         | roc_auc  | f1       | evaluation_threshold | date       |
| ------- | ------------ | --------------------------------------------------------- | ------------------- | --------------------------------------------------------------------------------------------------------------------------- | -------- | -------- | -------------------- | ---------- |
| v1      | model_v1.pkl | data/processed/orders_model.csv (fixed 3200 training IDs) | logistic_regression | C=1.0, l1_ratio=0.0, solver=lbfgs, max_iter=2000                                                                            | 0.790111 | 0.342857 | 0.500000             | 2026-12-11 |
| v2      | model_v2.pkl | data/processed/orders_model.csv (fixed 3200 training IDs) | xgboost             | n_estimators=300, max_depth=2, learning_rate=0.03, subsample=0.7, colsample_bytree=1.0, reg_lambda=10.0, min_child_weight=1 | 0.792793 | 0.361905 | 0.500000             | 2026-12-11 |

I selected both versions by five-fold training ROC AUC only: v1 best untuned
baseline, v2 tuned champion. F1 above is measured at 0.5, matching B3/B5;
serving flags use the B6 test-cost threshold 0.2 (>=). Test threshold selection
is a prescribed exception and may be optimistic.

Each trusted joblib bundle stores the fitted pipeline, exact 36-column schema
and threshold. Feature engineering and known-customer segment lookup use
src/predict.py and data/processed/customer_segments.csv. Unknown customers are
rejected. No training occurs during export or inference. Synthetic data, global
cleaning/segmentation, repeated customers across the order split and
post-delivery features limit generalization. Flags require human review.
