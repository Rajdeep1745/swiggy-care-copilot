"""Part B split and model input contracts; importing this module fits nothing."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import PROJECT_ROOT, require_columns
from src.features import NOMINAL_CATEGORIES

TARGET = "refund_requested"
RANDOM_STATE = 42
TEST_SIZE = 0.2
# Labels belong to the reviewed B1 K=3 mapping; they have no ordinal meaning.
SEGMENT_VALUES = (0, 1, 2)
NUMERIC_FEATURES = (
    "order_hour",
    "items_count",
    "order_value_inr",
    "delivery_distance_km",
    "promised_eta_min",
    "actual_delivery_min",
    "restaurant_rating",
    "customer_age",
    "customer_tenure_days",
    "orders_last_90d",
    "avg_order_value_inr",
    "is_high_value_order",
    "order_month",
    "order_dayofweek",
    "is_weekend",
    "delay_min",
    "delay_ratio",
    "value_per_item",
    "membership_level_code",
)
NOMINAL_FEATURES = tuple(
    f"{name}_{category}"
    for name, categories in NOMINAL_CATEGORIES.items()
    for category in categories
)
SEGMENT_FEATURES = tuple(f"segment_{label}" for label in SEGMENT_VALUES)
MODEL_FEATURES = (*NUMERIC_FEATURES, *NOMINAL_FEATURES, *SEGMENT_FEATURES)
BASELINE_NAMES = ("logistic_regression", "random_forest", "xgboost")
RF_PARAMETER_GRID = {
    "model__n_estimators": [100, 200, 300],
    "model__max_depth": [4, 8, None],
}
XGB_PARAMETER_SPACE = {
    "model__n_estimators": [100, 200, 300],
    "model__max_depth": [2, 3, 5],
    "model__learning_rate": [0.03, 0.05, 0.1],
    "model__subsample": [0.7, 0.85, 1.0],
    "model__colsample_bytree": [0.7, 0.85, 1.0],
    "model__reg_lambda": [1.0, 5.0, 10.0],
    "model__min_child_weight": [1, 5, 10],
}
XGB_SEARCH_ITERATIONS = 12
RISK_THRESHOLDS = (0.2, 0.3, 0.4, 0.5)
FALSE_POSITIVE_COST_INR = 15
FALSE_NEGATIVE_COST_INR = 120
PERMUTATION_REPEATS = 10
FAIRNESS_REVIEW_TOLERANCE = 0.10
FAIRNESS_MEASURES = (
    "predicted_risky_share",
    "recall",
    "precision",
    "false_positive_rate",
)


def select_model_features(orders: pd.DataFrame) -> pd.DataFrame:
    """Return the fixed numeric schema with stateless segment one-hot encoding.

    Accept target-free inference tables. Raw categories and distance_band are
    excluded: A's encodings and continuous distance already represent them.
    No scaler, encoder, statistic or feature selection is fitted here.
    """
    require_columns(orders, (*NUMERIC_FEATURES, *NOMINAL_FEATURES, "segment"))
    if orders.empty:
        raise ValueError("Model input must not be empty")
    if not orders["segment"].isin(SEGMENT_VALUES).all():
        raise ValueError("segment must be a known B1 label: 0, 1 or 2")
    matrix = orders[[*NUMERIC_FEATURES, *NOMINAL_FEATURES]].apply(
        pd.to_numeric, errors="raise"
    )
    if not np.isfinite(matrix.to_numpy(dtype=float)).all():
        raise ValueError("Model features must contain only finite numeric values")
    for name, categories in NOMINAL_CATEGORIES.items():
        columns = [f"{name}_{category}" for category in categories]
        indicators = matrix[columns]
        if (
            not indicators.isin((0, 1)).all().all()
            or not indicators.sum(axis=1).eq(1).all()
        ):
            raise ValueError(f"{name} must have exactly one active one-hot column")
    for label in SEGMENT_VALUES:
        matrix[f"segment_{label}"] = orders["segment"].eq(label).astype(int)
    return matrix.loc[:, list(MODEL_FEATURES)].astype(float)


def _validate_split_input(orders: pd.DataFrame) -> None:
    require_columns(orders, ("order_id", "customer_id", "city_tier", TARGET))
    if orders.empty or orders["order_id"].isna().any():
        raise ValueError("Split requires nonempty orders with order_id values")
    if not orders["order_id"].is_unique:
        raise ValueError("order_id must be unique before splitting")
    if not orders[TARGET].isin((0, 1)).all() or orders[TARGET].nunique() != 2:
        raise ValueError("Split target must contain both binary classes 0 and 1")
    if orders[TARGET].value_counts().min() < 2:
        raise ValueError("Each target class needs at least two orders")


def split_orders(orders: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the prescribed fixed split, keeping IDs/group fields for audits.

    Pass orders_model.csv in its saved row order. All future B experiments
    must reuse these same memberships; this is an order-level split, so some
    customers can occur in both sets. No model or preprocessing is fitted.
    """
    _validate_split_input(orders)
    positions = np.arange(len(orders))
    train_positions, test_positions = train_test_split(
        positions,
        test_size=TEST_SIZE,
        stratify=orders[TARGET].to_numpy(),
        random_state=RANDOM_STATE,
    )
    return orders.iloc[train_positions].copy(), orders.iloc[test_positions].copy()


def split_summary(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Report actual class counts/rates for the supplied fixed split."""
    rows = []
    for name, frame in (("train", train), ("test", test)):
        require_columns(frame, (TARGET,))
        if frame.empty or not frame[TARGET].isin((0, 1)).all():
            raise ValueError("Summary requires nonempty binary target values")
        positives = int(frame[TARGET].sum())
        rows.append(
            {
                "split": name,
                "orders": len(frame),
                "no_refund": len(frame) - positives,
                "refund": positives,
                "refund_rate": positives / len(frame),
            }
        )
    return pd.DataFrame(rows)


def build_model_pipeline(estimator: BaseEstimator, *, scale: bool = True) -> Pipeline:
    """Construct an UNFITTED pipeline for a later student-run experiment.

    Call fit only on training inputs, or hand the entire pipeline to CV/search.
    Scaling then learns within each training fold. Trees can use scale=False.
    The input must be select_model_features output in MODEL_FEATURES order.
    """
    return Pipeline(
        [("scaler", StandardScaler() if scale else "passthrough"), ("model", estimator)]
    )


def save_split_contract(
    orders: pd.DataFrame,
    root: str | Path = PROJECT_ROOT,
) -> tuple[Path, Path]:
    """Explicitly persist split membership and ordered schema; never fit models.

    Refuse overwrites. A row-order-aware SHA-256 of the serialized input table plus
    the saved IDs makes later membership changes inspectable.
    """
    train, test = split_orders(orders)
    select_model_features(orders)
    manifest = pd.concat(
        [
            train[["order_id"]].assign(split="train"),
            test[["order_id"]].assign(split="test"),
        ],
        ignore_index=True,
    )
    source_digest = hashlib.sha256(
        orders.to_csv(index=False, lineterminator="\n").encode("utf-8")
    ).hexdigest()
    contract = {
        "source": "data/processed/orders_model.csv",
        "source_table_sha256": source_digest,
        "source_hash_format": "pandas CSV, index=False, LF, UTF-8; parsed-table hash",
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "stratify": TARGET,
        "segment_values": list(SEGMENT_VALUES),
        "features": list(MODEL_FEATURES),
        "dtype": "float64",
        "excluded": [
            "order_id",
            "customer_id",
            TARGET,
            "order_date",
            "city",
            *NOMINAL_CATEGORIES,
            "membership_level",
            "distance_band",
            "segment",
        ],
        "preprocessing": "Stateless fixed one-hot schema; scaler fitted only inside training/CV pipeline",
        "split_summary": split_summary(train, test).to_dict(orient="records"),
    }
    root = Path(root)
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    paths = (
        root / "data/processed/order_split.csv",
        root / "data/processed/model_feature_schema.json",
    )
    if any(path.exists() for path in paths):
        raise FileExistsError("B2 split/schema already exist; inspect before replacing")
    paths[0].parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(paths[0], index=False, encoding="utf-8")
    paths[1].write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")
    return paths


def load_fixed_split(
    orders: pd.DataFrame, root: str | Path = PROJECT_ROOT
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load B2 memberships and reject changed source, schema or split settings.

    The deterministic split is recomputed only to validate the saved manifest;
    returned rows follow the saved membership order. No estimator is fitted.
    """
    root = Path(root)
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    directory = root / "data/processed"
    contract = json.loads(
        (directory / "model_feature_schema.json").read_text(encoding="utf-8")
    )
    digest = hashlib.sha256(
        orders.to_csv(index=False, lineterminator="\n").encode("utf-8")
    ).hexdigest()
    if contract.get("source_table_sha256") != digest:
        raise ValueError("Order table differs from the saved B2 split source")
    if (
        contract.get("features") != list(MODEL_FEATURES)
        or contract.get("random_state") != RANDOM_STATE
        or contract.get("test_size") != TEST_SIZE
        or contract.get("stratify") != TARGET
    ):
        raise ValueError("Saved B2 feature schema or split settings disagree")
    manifest = pd.read_csv(directory / "order_split.csv", encoding="utf-8")
    require_columns(manifest, ("order_id", "split"))
    if (
        not manifest["order_id"].is_unique
        or len(manifest) != len(orders)
        or set(manifest["order_id"]) != set(orders["order_id"])
        or not manifest["split"].isin(("train", "test")).all()
    ):
        raise ValueError("Saved B2 manifest must cover each order exactly once")
    expected = split_orders(orders)
    for name, frame in zip(("train", "test"), expected):
        ids = manifest.loc[manifest["split"].eq(name), "order_id"].tolist()
        if ids != frame["order_id"].tolist():
            raise ValueError("Saved B2 membership differs from the prescribed split")
    return expected


def make_logistic_baseline() -> Pipeline:
    """Create an UNFITTED scaled L2 logistic baseline with fixed settings.

    scikit-learn 1.9 expresses pure L2 through l1_ratio=0.0; the deprecated
    penalty argument is intentionally omitted. No test-dependent tuning occurs.
    """
    estimator = LogisticRegression(
        C=1.0, l1_ratio=0.0, solver="lbfgs", max_iter=2000, random_state=RANDOM_STATE
    )
    return build_model_pipeline(estimator)


def _binary_target(values: pd.Series | np.ndarray) -> np.ndarray:
    target = np.asarray(values)
    if target.ndim != 1 or len(target) == 0 or not np.isin(target, (0, 1)).all():
        raise ValueError("Target must be a nonempty one-dimensional binary array")
    return target.astype(int)


def _validate_model_matrix(features: pd.DataFrame) -> None:
    if features.columns.tolist() != list(MODEL_FEATURES):
        raise ValueError("Model features must match the ordered B2 schema")
    if features.empty or not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError("Model features must be nonempty and finite")


def fit_logistic_baseline(features: pd.DataFrame, target: pd.Series) -> Pipeline:
    """TRAINING: student explicitly fits scaler and logistic model on train only.

    Pass only X_train/y_train obtained from the fixed B2 membership. Importing
    or constructing the pipeline never invokes this training function.
    """
    labels = _training_labels(features, target)
    model = make_logistic_baseline()
    model.fit(features, labels)
    return model


def binary_classification_metrics(
    target: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float | int]:
    """Measure binary predictions; ROC AUC always uses positive-class scores.

    Flags use probability >= threshold. Undefined precision/recall/F1 use zero.
    Both true classes are required because ROC AUC is otherwise undefined.
    """
    labels = _binary_target(target)
    scores = np.asarray(probabilities, dtype=float)
    if (
        scores.ndim != 1
        or len(scores) != len(labels)
        or not np.isfinite(scores).all()
        or ((scores < 0) | (scores > 1)).any()
    ):
        raise ValueError(
            "Probabilities must be finite values in [0, 1] matching target"
        )
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be finite and in [0, 1]")
    if set(labels) != {0, 1}:
        raise ValueError("ROC AUC requires both true target classes")
    predicted = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "accuracy": float(accuracy_score(labels, predicted)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, scores)),
    }


def positive_class_probabilities(model: Pipeline, features: pd.DataFrame) -> np.ndarray:
    """Score an already fitted pipeline, selecting class 1 by its actual label."""
    _validate_model_matrix(features)
    classes = list(model.classes_)
    if set(classes) != {0, 1}:
        raise ValueError("Expected a fitted binary classifier with classes 0 and 1")
    return model.predict_proba(features)[:, classes.index(1)]


def save_logistic_baseline(
    model: Pipeline,
    test_features: pd.DataFrame,
    test_target: pd.Series,
    root: str | Path = PROJECT_ROOT,
) -> Path:
    """Explicitly save the student's fitted intermediate baseline, without fitting.

    This is not model_v1/v2: those are selected by CV in later B tasks.
    Metrics are recomputed from this pipeline's predictions before saving.
    """
    probabilities = positive_class_probabilities(model, test_features)
    metrics = binary_classification_metrics(test_target, probabilities)
    root = Path(root)
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    path = root / "models/logistic_baseline.pkl"
    if path.exists():
        raise FileExistsError(
            "Intermediate logistic baseline already exists; inspect before replacing"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"pipeline": model, "features": list(MODEL_FEATURES), "test_metrics": metrics},
        path,
    )
    return path


def _training_labels(features: pd.DataFrame, target: pd.Series) -> np.ndarray:
    """Validate paired training/CV/evaluation inputs without performing fitting."""
    _validate_model_matrix(features)
    labels = _binary_target(target)
    if len(labels) != len(features) or set(labels) != {0, 1}:
        raise ValueError("Training inputs need matching lengths and both classes")
    if isinstance(target, pd.Series) and not features.index.equals(target.index):
        raise ValueError("Training feature and target row indexes must agree")
    return labels


def make_baseline_models() -> dict[str, Pipeline]:
    """Construct three UNFITTED baselines with fixed settings and bounded CPU use."""
    from xgboost import XGBClassifier

    forest = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_leaf=1,
        max_features="sqrt",
        bootstrap=True,
        oob_score=True,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    boosted = XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        device="cpu",
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    return {
        "logistic_regression": make_logistic_baseline(),
        "random_forest": build_model_pipeline(forest, scale=False),
        "xgboost": build_model_pipeline(boosted, scale=False),
    }


def make_stratified_cv() -> StratifiedKFold:
    """Return identical, reproducible five-fold training partitions for all models."""
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def fit_ensemble_baselines(
    features: pd.DataFrame, target: pd.Series
) -> dict[str, Pipeline]:
    """TRAINING: student fits the fixed RF/XGBoost baselines on training rows only."""
    labels = _training_labels(features, target)
    specifications = make_baseline_models()
    fitted = {}
    for name in BASELINE_NAMES[1:]:
        model = specifications[name]
        model.fit(features, labels)
        fitted[name] = model
    return fitted


def cross_validate_baselines(features: pd.DataFrame, target: pd.Series) -> pd.DataFrame:
    """TRAINING: student runs 15 fresh fits on training data (3 models × 5 folds).

    cross_val_score clones each entire pipeline, so logistic scaling is learned
    inside each fold. Test data is never passed here. Fold and estimator workers
    are both limited to one. Standard deviation uses ddof=0.
    """
    labels = _training_labels(features, target)
    if np.bincount(labels, minlength=2).min() < 5:
        raise ValueError("Five-fold stratification needs at least five rows per class")
    rows = []
    for name, specification in make_baseline_models().items():
        scores = cross_val_score(
            specification,
            features,
            labels,
            cv=make_stratified_cv(),
            scoring="roc_auc",
            n_jobs=1,
            error_score="raise",
        )
        rows.append(
            {
                "model": name,
                **{
                    f"fold_{index}": float(score)
                    for index, score in enumerate(scores, 1)
                },
                "cv_roc_auc_mean": float(np.mean(scores)),
                "cv_roc_auc_std": float(np.std(scores, ddof=0)),
            }
        )
    return pd.DataFrame(rows)


def compare_baselines(
    fitted: dict[str, Pipeline],
    cv_results: pd.DataFrame,
    train_features: pd.DataFrame,
    train_target: pd.Series,
    test_features: pd.DataFrame,
    test_target: pd.Series,
) -> pd.DataFrame:
    """Compare fitted baselines and CV evidence without any additional fitting."""
    if set(fitted) != set(BASELINE_NAMES):
        raise ValueError("Comparison requires all three named baseline models")
    require_columns(cv_results, ("model", "cv_roc_auc_mean", "cv_roc_auc_std"))
    if not cv_results["model"].is_unique or set(cv_results["model"]) != set(
        BASELINE_NAMES
    ):
        raise ValueError("CV results must contain exactly one row per baseline")
    cv_by_model = cv_results.set_index("model")
    rows = []
    for name in BASELINE_NAMES:
        train_scores = positive_class_probabilities(fitted[name], train_features)
        test_scores = positive_class_probabilities(fitted[name], test_features)
        training = binary_classification_metrics(train_target, train_scores)
        metrics = binary_classification_metrics(test_target, test_scores)
        cv_mean = float(cv_by_model.loc[name, "cv_roc_auc_mean"])
        cv_std = float(cv_by_model.loc[name, "cv_roc_auc_std"])
        rows.append(
            {
                "model": name,
                "threshold": metrics["threshold"],
                **{
                    f"test_{key}": value
                    for key, value in metrics.items()
                    if key != "threshold"
                },
                "train_roc_auc": training["roc_auc"],
                "cv_roc_auc_mean": cv_mean,
                "cv_roc_auc_std": cv_std,
                "train_minus_cv_auc": training["roc_auc"] - cv_mean,
            }
        )
    return pd.DataFrame(rows)


def save_baseline_comparison(
    fitted: dict[str, Pipeline],
    comparison: pd.DataFrame,
    cv_results: pd.DataFrame,
    root: str | Path = PROJECT_ROOT,
) -> Path:
    """Explicitly save intermediate B4 models and measured tables; never fit."""
    if set(fitted) != set(BASELINE_NAMES):
        raise ValueError("Export requires all three named baseline models")
    for table in (comparison, cv_results):
        require_columns(table, ("model",))
        if not table["model"].is_unique or set(table["model"]) != set(BASELINE_NAMES):
            raise ValueError("Export tables must contain exactly one row per baseline")
    root = Path(root)
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    path = root / "models/baseline_comparison.pkl"
    if path.exists():
        raise FileExistsError(
            "Baseline comparison already exists; inspect before replacing"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "models": fitted,
            "features": list(MODEL_FEATURES),
            "comparison": comparison,
            "cv_results": cv_results,
        },
        path,
    )
    return path


def make_tuning_searches() -> dict[str, GridSearchCV | RandomizedSearchCV]:
    """Create UNFITTED B5 searches; student calls fit on the fixed training set.

    RF evaluates 3 × 3 = 9 candidates; XGBoost samples 12 from 3**7 settings.
    Each uses five folds and one final best-estimator refit, all on train only.
    """
    models = make_baseline_models()
    shared = {
        "scoring": "roc_auc",
        "refit": True,
        "n_jobs": 1,
        "pre_dispatch": 1,
        "return_train_score": True,
        "error_score": "raise",
    }
    return {
        "random_forest": GridSearchCV(
            models["random_forest"],
            param_grid={
                name: values.copy() for name, values in RF_PARAMETER_GRID.items()
            },
            cv=make_stratified_cv(),
            **shared,
        ),
        "xgboost": RandomizedSearchCV(
            models["xgboost"],
            param_distributions={
                name: values.copy() for name, values in XGB_PARAMETER_SPACE.items()
            },
            n_iter=XGB_SEARCH_ITERATIONS,
            random_state=RANDOM_STATE,
            cv=make_stratified_cv(),
            **shared,
        ),
    }


def _validate_fitted_searches(searches: dict) -> None:
    if set(searches) != set(BASELINE_NAMES[1:]):
        raise ValueError("Expected both Random Forest and XGBoost searches")
    for search in searches.values():
        required = (
            "best_score_",
            "best_estimator_",
            "best_params_",
            "cv_results_",
            "best_index_",
            "n_splits_",
        )
        if not all(hasattr(search, name) for name in required):
            raise ValueError("Run both search fits manually before reading results")
        if not np.isfinite(search.best_score_) or not 0 <= search.best_score_ <= 1:
            raise ValueError("Best CV ROC AUC must be finite and in [0, 1]")


def _best_cv_name(scores: dict[str, float]) -> str:
    """Use descending CV score, then alphabetical model name for exact ties."""
    if not scores or not all(
        np.isfinite(value) and 0 <= value <= 1 for value in scores.values()
    ):
        raise ValueError("CV scores must be finite ROC AUC values in [0, 1]")
    return min(scores, key=lambda name: (-scores[name], name))


def select_tuning_models(baseline_cv: pd.DataFrame, searches: dict) -> dict:
    """Identify the untuned v1 candidate and tuned champion using ONLY train CV.

    No test features, labels or metrics are accepted. The champion is chosen
    from the two tuned models even if the best untuned model scores higher.
    These names support B9 versioning; no final version files are created here.
    """
    _validate_fitted_searches(searches)
    require_columns(baseline_cv, ("model", "cv_roc_auc_mean"))
    if not baseline_cv["model"].is_unique or set(baseline_cv["model"]) != set(
        BASELINE_NAMES
    ):
        raise ValueError("Baseline CV must contain exactly the three untuned models")
    baseline_scores = dict(
        zip(baseline_cv["model"], baseline_cv["cv_roc_auc_mean"].astype(float))
    )
    tuned_scores = {
        name: float(search.best_score_) for name, search in searches.items()
    }
    best_untuned = _best_cv_name(baseline_scores)
    champion = _best_cv_name(tuned_scores)
    return {
        "best_untuned": best_untuned,
        "best_untuned_cv_auc": baseline_scores[best_untuned],
        "tuned_champion": champion,
        "tuned_champion_cv_auc": tuned_scores[champion],
        "untuned_exceeds_tuned": baseline_scores[best_untuned] > tuned_scores[champion],
        "tie_rule": "alphabetical model name for exact CV-score ties",
        "selection_metric": "five-fold training ROC AUC",
    }


def summarize_tuning(
    searches: dict, test_features: pd.DataFrame, test_target: pd.Series
) -> pd.DataFrame:
    """Report real search counts, CV winners and best_estimator_ test metrics.

    This function predicts only. Model/hyperparameter selection has already
    occurred through training CV; test output cannot change either winner.
    """
    _validate_fitted_searches(searches)
    rows = []
    for name in BASELINE_NAMES[1:]:
        search = searches[name]
        probabilities = positive_class_probabilities(
            search.best_estimator_, test_features
        )
        metrics = binary_classification_metrics(test_target, probabilities)
        candidates = len(search.cv_results_["params"])
        rows.append(
            {
                "model": name,
                "search": (
                    "GridSearchCV" if name == "random_forest" else "RandomizedSearchCV"
                ),
                "candidates": candidates,
                "cv_fits": candidates * int(search.n_splits_),
                "final_refits": 1,
                "best_params": json.dumps(search.best_params_, sort_keys=True),
                "best_cv_roc_auc": float(search.best_score_),
                "best_cv_std": float(
                    search.cv_results_["std_test_score"][search.best_index_]
                ),
                "threshold": metrics["threshold"],
                **{
                    f"test_{key}": value
                    for key, value in metrics.items()
                    if key != "threshold"
                },
            }
        )
    return pd.DataFrame(rows)


def save_tuning_results(
    searches: dict,
    baseline_cv: pd.DataFrame,
    summary: pd.DataFrame,
    root: str | Path = PROJECT_ROOT,
) -> Path:
    """Explicitly save fitted searches and CV selection evidence; never fit."""
    selection = select_tuning_models(baseline_cv, searches)
    require_columns(summary, ("model",))
    if not summary["model"].is_unique or set(summary["model"]) != set(
        BASELINE_NAMES[1:]
    ):
        raise ValueError("Tuning summary must contain exactly the two tuned models")
    root = Path(root)
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    path = root / "models/tuning_results.pkl"
    if path.exists():
        raise FileExistsError("Tuning results already exist; inspect before replacing")
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "searches": searches,
            "baseline_cv": baseline_cv,
            "summary": summary,
            "selection": selection,
            "features": list(MODEL_FEATURES),
        },
        path,
    )
    return path


def threshold_cost_table(
    target: pd.Series | np.ndarray, probabilities: np.ndarray
) -> pd.DataFrame:
    """Evaluate the four prescribed thresholds; no fitting or extra threshold search.

    Per the brief, this uses the champion's fixed holdout scores. Threshold
    selection on this test set is an explicit exception and may be optimistic.
    """
    rows = []
    for threshold in RISK_THRESHOLDS:
        metrics = binary_classification_metrics(target, probabilities, threshold)
        positive_cost = FALSE_POSITIVE_COST_INR * metrics["fp"]
        negative_cost = FALSE_NEGATIVE_COST_INR * metrics["fn"]
        rows.append(
            {
                **metrics,
                "fp_cost_inr": positive_cost,
                "fn_cost_inr": negative_cost,
                "total_cost_inr": positive_cost + negative_cost,
            }
        )
    return pd.DataFrame(rows)


def select_risk_threshold(table: pd.DataFrame) -> dict:
    """Choose minimum measured cost, preferring the lower threshold in a tie."""
    require_columns(table, ("threshold", "fp", "fn", "total_cost_inr"))
    if (
        len(table) != len(RISK_THRESHOLDS)
        or not table["threshold"].is_unique
        or set(table["threshold"]) != set(RISK_THRESHOLDS)
    ):
        raise ValueError("Cost table must cover exactly thresholds 0.2, 0.3, 0.4, 0.5")
    counts = table[["fp", "fn", "total_cost_inr"]].to_numpy(dtype=float)
    if (
        not np.isfinite(counts).all()
        or (counts < 0).any()
        or not (counts == np.floor(counts)).all()
    ):
        raise ValueError(
            "Confusion counts and costs must be finite nonnegative integers"
        )
    expected = (
        counts[:, 0] * FALSE_POSITIVE_COST_INR + counts[:, 1] * FALSE_NEGATIVE_COST_INR
    )
    if not np.array_equal(expected, counts[:, 2]):
        raise ValueError("Cost must equal INR 15*FP + INR 120*FN")
    minimum = int(counts[:, 2].min())
    tied = sorted(
        table.loc[counts[:, 2] == minimum, "threshold"].astype(float).tolist()
    )
    return {
        "selected_threshold": tied[0],
        "total_cost_inr": minimum,
        "tied_thresholds": tied,
        "tie_rule": "choose the lower threshold among equal minimum costs",
        "selection_scope": "test-set threshold selection required by the brief; may yield optimistic estimates",
    }


def save_threshold_selection(
    table: pd.DataFrame, champion: str, root: str | Path = PROJECT_ROOT
) -> Path:
    """Explicitly export measured B6 evidence without fitting or replacing files."""
    if champion not in BASELINE_NAMES[1:]:
        raise ValueError("Threshold evidence must refer to a B5 tuned champion")
    selection = select_risk_threshold(table)
    root = Path(root)
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    path = root / "data/processed/risk_threshold_selection.json"
    if path.exists():
        raise FileExistsError(
            "Threshold evidence already exists; inspect before replacing"
        )
    payload = {
        "champion": champion,
        "source": "models/tuning_results.pkl",
        "false_positive_cost_inr": FALSE_POSITIVE_COST_INR,
        "false_negative_cost_inr": FALSE_NEGATIVE_COST_INR,
        "flag_rule": "positive-class probability >= threshold",
        **selection,
        "cost_table": table.to_dict(orient="records"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def make_regularization_models() -> dict[str, Pipeline]:
    """Construct UNFITTED L1/L2 pipelines with matching strength and solver."""
    return {
        penalty: build_model_pipeline(
            LogisticRegression(
                C=1.0,
                l1_ratio=ratio,
                solver="liblinear",
                max_iter=2000,
                random_state=RANDOM_STATE,
            )
        )
        for penalty, ratio in (("L1", 1.0), ("L2", 0.0))
    }


def fit_regularization_models(
    features: pd.DataFrame, target: pd.Series
) -> dict[str, Pipeline]:
    """TRAINING: student fits both scaled logistic models on identical train rows."""
    labels = _training_labels(features, target)
    models = make_regularization_models()
    for model in models.values():
        model.fit(features, labels)
    return models


def regularization_report(
    models: dict[str, Pipeline]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Report exact feature-coefficient zeros, excluding the fitted intercept.

    Coefficients are mapped to the scaler/pipeline's input schema. These are
    standardized-feature coefficients; no fit, scoring or feature selection
    takes place here, and neither model replaces the saved B3 baseline.
    """
    if set(models) != {"L1", "L2"}:
        raise ValueError("Regularization report requires both L1 and L2 models")
    coefficient_table = pd.DataFrame({"feature": MODEL_FEATURES})
    rows = []
    strengths = []
    for penalty, ratio in (("L1", 1.0), ("L2", 0.0)):
        pipeline = models[penalty]
        estimator = pipeline.named_steps["model"]
        if estimator.solver != "liblinear" or estimator.l1_ratio != ratio:
            raise ValueError("Compare L1/L2 using liblinear and the declared penalties")
        names = list(pipeline.feature_names_in_)
        values = np.asarray(estimator.coef_, dtype=float)
        if names != list(MODEL_FEATURES) or values.shape != (1, len(names)):
            raise ValueError("Coefficient shape/names must match the ordered B2 schema")
        if list(pipeline.classes_) != [0, 1] or not np.isfinite(values).all():
            raise ValueError("Expected finite binary class-1 logistic coefficients")
        zero_count = int(np.count_nonzero(values[0] == 0.0))
        coefficient_table[f"{penalty}_coefficient"] = values[0]
        rows.append(
            {
                "penalty": penalty,
                "solver": estimator.solver,
                "C": float(estimator.C),
                "l1_ratio": float(estimator.l1_ratio),
                "feature_count": len(names),
                "exact_zero_count": zero_count,
                "nonzero_count": len(names) - zero_count,
            }
        )
        strengths.append(float(estimator.C))
    if strengths[0] != strengths[1]:
        raise ValueError("L1/L2 must use the same regularization strength C")
    coefficient_table["L1_removed"] = coefficient_table["L1_coefficient"].eq(0.0)
    return pd.DataFrame(rows), coefficient_table


def forest_top_features(forest_pipeline: Pipeline) -> pd.DataFrame:
    """Read the saved forest's ten largest impurity importances with exact names."""
    forest = forest_pipeline.named_steps["model"]
    names = list(forest.feature_names_in_)
    values = np.asarray(forest.feature_importances_, dtype=float)
    if names != list(MODEL_FEATURES) or values.shape != (len(names),):
        raise ValueError("Forest feature names/importances must match the B2 schema")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Forest impurity importances must be finite and nonnegative")
    table = pd.DataFrame({"feature": names, "impurity_importance": values})
    return (
        table.sort_values(["impurity_importance", "feature"], ascending=[False, True])
        .head(10)
        .reset_index(drop=True)
    )


def forest_permutation_report(
    forest_pipeline: Pipeline, features: pd.DataFrame, target: pd.Series
) -> pd.DataFrame:
    """MANUAL EVALUATION: score fixed-forest test shuffles; never fit an estimator.

    Compute all 36 columns with ROC AUC, ten repeats, seed 42 and one worker;
    report only the SAME ten features selected by training impurity beforehand.
    The mean<=std flag is a descriptive no-clear-positive-signal heuristic,
    not a confidence interval, significance test or causal-effect claim.
    """
    labels = _training_labels(features, target)
    top_features = forest_top_features(forest_pipeline)
    result = permutation_importance(
        forest_pipeline,
        features,
        labels,
        scoring="roc_auc",
        n_repeats=PERMUTATION_REPEATS,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    means = np.asarray(result.importances_mean, dtype=float)
    stds = np.asarray(result.importances_std, dtype=float)
    if means.shape != (len(MODEL_FEATURES),) or stds.shape != means.shape:
        raise ValueError("Permutation importance dimensions must match the B2 schema")
    if not np.isfinite(means).all() or not np.isfinite(stds).all() or (stds < 0).any():
        raise ValueError(
            "Permutation importance means/stds must be finite, with nonnegative stds"
        )
    permutation_table = pd.DataFrame(
        {
            "feature": MODEL_FEATURES,
            "permutation_auc_mean": means,
            "permutation_auc_std": stds,
            "no_clear_positive_signal": means <= stds,
        }
    )
    return top_features.merge(
        permutation_table, on="feature", how="left", validate="one_to_one", sort=False
    )


def save_interpretation_results(
    models: dict[str, Pipeline],
    forest_importances: pd.DataFrame,
    forest_oob_accuracy: float,
    root: str | Path = PROJECT_ROOT,
) -> Path:
    """Explicitly save student-run B7 evidence and working models, never fitting."""
    summary, coefficients = regularization_report(models)
    require_columns(
        forest_importances,
        (
            "feature",
            "impurity_importance",
            "permutation_auc_mean",
            "permutation_auc_std",
            "no_clear_positive_signal",
        ),
    )
    if len(forest_importances) != 10 or not forest_importances["feature"].is_unique:
        raise ValueError("Interpretation export requires ten distinct forest features")
    if not np.isfinite(forest_oob_accuracy) or not 0 <= forest_oob_accuracy <= 1:
        raise ValueError("OOB accuracy must be finite and in [0, 1]")
    root = Path(root)
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    path = root / "models/interpretation_results.pkl"
    if path.exists():
        raise FileExistsError(
            "Interpretation results already exist; inspect before replacing"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "regularization_models": models,
            "regularization_summary": summary,
            "coefficients": coefficients,
            "forest_importances": forest_importances,
            "forest_oob_accuracy": float(forest_oob_accuracy),
            "forest_source": "models/baseline_comparison.pkl:random_forest",
            "permutation_settings": {
                "scoring": "roc_auc",
                "n_repeats": PERMUTATION_REPEATS,
                "random_state": RANDOM_STATE,
                "n_jobs": 1,
            },
            "features": list(MODEL_FEATURES),
        },
        path,
    )
    return path


def city_tier_fairness(
    target: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    city_tier: pd.Series | np.ndarray,
    threshold: float,
) -> pd.DataFrame:
    """Measure the fixed champion's two city-tier groups without fitting.

    Undefined precision/recall/FPR are NaN, never silently treated as zero.
    Both city-tier groups must be represented to make a comparison.
    """
    labels = _binary_target(target)
    scores = np.asarray(probabilities, dtype=float)
    tiers = np.asarray(city_tier)
    if (
        scores.ndim != 1
        or tiers.ndim != 1
        or len(scores) != len(labels)
        or len(tiers) != len(labels)
    ):
        raise ValueError(
            "Fairness targets, scores and city tiers must have matching lengths"
        )
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Fairness probabilities must be finite values in [0, 1]")
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Fairness threshold must be finite and in [0, 1]")
    if set(tiers) != {"Metro", "Tier-2"}:
        raise ValueError(
            "Fairness comparison requires both Metro and Tier-2 groups only"
        )
    if (
        isinstance(target, pd.Series)
        and isinstance(city_tier, pd.Series)
        and not target.index.equals(city_tier.index)
    ):
        raise ValueError("Fairness target and city-tier row indexes must agree")
    flagged = scores >= threshold
    rows = []
    for tier in ("Metro", "Tier-2"):
        mask = tiers == tier
        truth, prediction = labels[mask], flagged[mask]
        tn, fp, fn, tp = map(
            int, confusion_matrix(truth, prediction, labels=[0, 1]).ravel()
        )
        rows.append(
            {
                "city_tier": tier,
                "sample_size": int(mask.sum()),
                "actual_positives": int(truth.sum()),
                "flagged_count": int(prediction.sum()),
                "predicted_risky_share": float(prediction.mean()),
                "recall": tp / (tp + fn) if tp + fn else np.nan,
                "precision": tp / (tp + fp) if tp + fp else np.nan,
                "false_positive_rate": fp / (fp + tn) if fp + tn else np.nan,
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
            }
        )
    return pd.DataFrame(rows)


def fairness_gap_table(
    groups: pd.DataFrame, tolerance: float = FAIRNESS_REVIEW_TOLERANCE
) -> pd.DataFrame:
    """Assess absolute gaps under an explicit illustrative rule, not a fairness proof."""
    require_columns(groups, ("city_tier", *FAIRNESS_MEASURES))
    if not groups["city_tier"].is_unique or set(groups["city_tier"]) != {
        "Metro",
        "Tier-2",
    }:
        raise ValueError("Gap calculation requires exactly one row per city tier")
    if not np.isfinite(tolerance) or not 0 <= tolerance <= 1:
        raise ValueError("Review tolerance must be finite and in [0, 1]")
    indexed = groups.set_index("city_tier")
    rows = []
    for measure in FAIRNESS_MEASURES:
        metro, tier_two = map(float, indexed.loc[["Metro", "Tier-2"], measure])
        if any(
            not np.isnan(value) and (not np.isfinite(value) or not 0 <= value <= 1)
            for value in (metro, tier_two)
        ):
            raise ValueError("Fairness rates must be [0, 1] or undefined (NaN)")
        gap = abs(metro - tier_two)
        assessment = (
            "not evaluable"
            if np.isnan(gap)
            else (
                "acceptable under review rule"
                if gap <= tolerance
                else "unacceptable under review rule"
            )
        )
        rows.append(
            {
                "measure": measure,
                "metro": metro,
                "tier_2": tier_two,
                "absolute_gap": gap,
                "gap_percentage_points": 100 * gap,
                "review_tolerance": tolerance,
                "assessment": assessment,
            }
        )
    return pd.DataFrame(rows)


def save_fairness_report(
    groups: pd.DataFrame,
    threshold: float,
    champion: str,
    tolerance: float = FAIRNESS_REVIEW_TOLERANCE,
    root: str | Path = PROJECT_ROOT,
) -> Path:
    """Explicitly save fairness evidence, representing undefined rates as JSON null."""
    if (
        champion not in BASELINE_NAMES[1:]
        or not np.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise ValueError("Expected a tuned champion name and valid threshold")
    gaps = fairness_gap_table(groups, tolerance)
    root = Path(root)
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    path = root / "data/processed/city_tier_fairness.json"
    if path.exists():
        raise FileExistsError(
            "Fairness evidence already exists; inspect before replacing"
        )
    payload = {
        "champion": champion,
        "source": "models/tuning_results.pkl",
        "threshold": float(threshold),
        "review_tolerance": float(tolerance),
        "review_rule": "illustrative absolute-gap tolerance; not a fairness guarantee",
        "groups": groups.astype(object)
        .where(groups.notna(), None)
        .to_dict(orient="records"),
        "gaps": gaps.astype(object).where(gaps.notna(), None).to_dict(orient="records"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return path
