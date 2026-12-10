"""Notebook-only plots from measured tables and predictions; never fit models."""

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

MODEL_LABELS = {
    "always_no_refund": "Always no refund",
    "logistic_regression": "Logistic regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "tuned_random_forest": "Tuned Random Forest",
    "tuned_xgboost": "Tuned XGBoost",
}
MODEL_COLORS = {
    "always_no_refund": "#6b7280",
    "logistic_regression": "#2563eb",
    "random_forest": "#0f766e",
    "xgboost": "#b45309",
    "tuned_random_forest": "#0f766e",
    "tuned_xgboost": "#b45309",
}


def _style_axis(axis: plt.Axes, *, grid: bool = True) -> None:
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.set_axisbelow(True)
    if grid:
        axis.grid(axis="y", alpha=0.18)


def plot_metric_comparison(
    table: pd.DataFrame, columns: Sequence[str], *, title: str
) -> Figure:
    """Compare actual metric values on a shared zero-to-one score scale."""
    values = table[list(columns)].to_numpy(dtype=float)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Comparison metrics must be finite values in [0, 1]")
    figure, axis = plt.subplots(figsize=(10, 4.6), layout="constrained")
    positions = np.arange(len(columns))
    width = 0.78 / len(table)
    for index, (_, row) in enumerate(table.iterrows()):
        name = row["model"]
        bars = axis.bar(
            positions + (index - (len(table) - 1) / 2) * width,
            row[list(columns)].to_numpy(dtype=float),
            width=width,
            label=MODEL_LABELS.get(name, name),
            color=MODEL_COLORS.get(name),
        )
        axis.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    metric_labels = {
        "accuracy": "Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1",
        "roc_auc": "ROC AUC",
    }
    labels = [metric_labels.get(name.removeprefix("test_"), name) for name in columns]
    axis.set_xticks(positions, labels)
    axis.set_ylim(0, 1.12)
    axis.set_yticks(np.linspace(0, 1, 6))
    axis.set_ylabel("Score (higher is better)")
    axis.set_title(title, pad=14)
    axis.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.1), ncols=len(table), frameon=False
    )
    _style_axis(axis)
    return figure


def plot_confusion_comparison(
    target: np.ndarray, scores: Mapping[str, np.ndarray], *, threshold: float = 0.5
) -> Figure:
    """Show labelled raw confusion counts with a shared colour scale."""
    matrices = {
        name: confusion_matrix(target, np.asarray(values) >= threshold, labels=[0, 1])
        for name, values in scores.items()
    }
    figure, axes = plt.subplots(
        1,
        len(matrices),
        figsize=(4.5 * len(matrices), 4),
        layout="constrained",
        squeeze=False,
    )
    maximum = max(int(matrix.max()) for matrix in matrices.values())
    image = None
    for axis, (name, matrix) in zip(axes.flat, matrices.items()):
        image = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=maximum)
        for (row, column), value in np.ndenumerate(matrix):
            tag = (("TN", "FP"), ("FN", "TP"))[row][column]
            axis.text(
                column,
                row,
                f"{tag} = {value}",
                ha="center",
                va="center",
                color="white" if value > maximum / 2 else "#111827",
                fontsize=12,
            )
        axis.set_xticks([0, 1], ["No refund", "Refund"])
        axis.set_yticks([0, 1], ["No refund", "Refund"])
        axis.set_xlabel("Predicted class")
        axis.set_ylabel("Actual class")
        axis.set_title(MODEL_LABELS.get(name, name))
    figure.colorbar(
        image, ax=list(axes.flat), shrink=0.8, label="Order count (same scale)"
    )
    figure.suptitle(f"Test confusion matrices at threshold {threshold:g}")
    return figure


def plot_roc_and_precision_recall(
    target: np.ndarray, scores: Mapping[str, np.ndarray]
) -> Figure:
    """Plot actual probability ranking; reference lines use the same holdout."""
    figure, (roc_axis, pr_axis) = plt.subplots(
        1, 2, figsize=(11, 4.6), layout="constrained"
    )
    for name, values in scores.items():
        label = MODEL_LABELS.get(name, name)
        color = MODEL_COLORS.get(name)
        false_positive, true_positive, _ = roc_curve(target, values)
        precision, recall, _ = precision_recall_curve(target, values)
        auc = roc_auc_score(target, values)
        ap = average_precision_score(target, values)
        roc_axis.plot(
            false_positive, true_positive, color=color, label=f"{label}: AUC {auc:.3f}"
        )
        pr_axis.step(
            recall, precision, where="post", color=color, label=f"{label}: AP {ap:.3f}"
        )
    roc_axis.plot(
        [0, 1], [0, 1], linestyle="--", color="#9ca3af", label="Chance ranking"
    )
    prevalence = float(np.mean(target))
    pr_axis.axhline(
        prevalence,
        linestyle="--",
        color="#9ca3af",
        label=f"Refund prevalence: {prevalence:.3f}",
    )
    roc_axis.set(
        xlabel="False positive rate",
        ylabel="True positive rate (recall)",
        title="Test ROC curves",
    )
    pr_axis.set(
        xlabel="Recall", ylabel="Precision", title="Test precision–recall curves"
    )
    for axis in (roc_axis, pr_axis):
        axis.set(xlim=(0, 1), ylim=(0, 1.04))
        _style_axis(axis)
    roc_axis.legend(loc="lower right", fontsize=8, framealpha=0.95)
    pr_axis.legend(loc="upper right", fontsize=8, framealpha=0.95)
    return figure


def plot_auc_comparison(comparison: pd.DataFrame) -> Figure:
    """Compare measured training/CV/test AUC; CV error bars are fold std, not CI."""
    figure, axis = plt.subplots(figsize=(9, 4.8), layout="constrained")
    positions = np.arange(len(comparison))
    for offset, column, label, color in (
        (-1, "train_roc_auc", "Training", "#2563eb"),
        (0, "cv_roc_auc_mean", "CV mean ± fold std", "#b45309"),
        (1, "test_roc_auc", "Test", "#0f766e"),
    ):
        bars = axis.bar(
            positions + offset * 0.24,
            comparison[column],
            width=0.24,
            yerr=comparison["cv_roc_auc_std"] if offset == 0 else None,
            capsize=4,
            color=color,
            label=label,
        )
        axis.bar_label(bars, fmt="%.3f", padding=12 if offset == 0 else 3, fontsize=9)
    axis.set_xticks(
        positions, [MODEL_LABELS.get(name, name) for name in comparison["model"]]
    )
    axis.set_ylim(0, 1.12)
    axis.set_yticks(np.linspace(0, 1, 6))
    axis.set_ylabel("ROC AUC")
    axis.set_title("Training, cross-validation and test ranking")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncols=3, frameon=False)
    _style_axis(axis)
    return figure


def plot_tuning_cv(baseline_cv: pd.DataFrame, tuned_summary: pd.DataFrame) -> Figure:
    """Compare actual untuned/tuned training CV scores; bars show fold std."""
    names = tuned_summary["model"].tolist()
    baseline = baseline_cv.set_index("model").loc[names]
    figure, axis = plt.subplots(figsize=(8.5, 4.8), layout="constrained")
    positions = np.arange(len(names))
    for offset, values, errors, label, color in (
        (
            -1,
            baseline["cv_roc_auc_mean"],
            baseline["cv_roc_auc_std"],
            "Untuned CV mean ± std",
            "#6b7280",
        ),
        (
            1,
            tuned_summary["best_cv_roc_auc"],
            tuned_summary["best_cv_std"],
            "Tuned CV mean ± std",
            "#0f766e",
        ),
    ):
        bars = axis.bar(
            positions + offset * 0.18,
            values,
            width=0.36,
            yerr=errors,
            capsize=4,
            color=color,
            label=label,
        )
        axis.bar_label(bars, fmt="%.3f", padding=14, fontsize=9)
    best = baseline_cv.sort_values(
        ["cv_roc_auc_mean", "model"], ascending=[False, True]
    ).iloc[0]
    axis.axhline(
        float(best["cv_roc_auc_mean"]),
        linestyle="--",
        color=MODEL_COLORS.get(best["model"], "#2563eb"),
        label=f"Best untuned: {MODEL_LABELS.get(best['model'], best['model'])}",
    )
    axis.set_xticks(positions, [MODEL_LABELS.get(name, name) for name in names])
    axis.set_ylim(0, 1.12)
    axis.set_yticks(np.linspace(0, 1, 6))
    axis.set_ylabel("Mean training CV ROC AUC")
    axis.set_title("Untuned versus tuned CV performance (fold std, not CI)")
    axis.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False, fontsize=9
    )
    _style_axis(axis)
    return figure


def plot_threshold_costs(table: pd.DataFrame, selected: float) -> Figure:
    """Show actual FP/FN cost components for the prescribed threshold comparison."""
    figure, axis = plt.subplots(figsize=(9, 4.6), layout="constrained")
    positions = np.arange(len(table))
    axis.bar(
        positions, table["fp_cost_inr"], color="#2563eb", label="False-positive cost"
    )
    axis.bar(
        positions,
        table["fn_cost_inr"],
        bottom=table["fp_cost_inr"],
        color="#b45309",
        label="Missed-refund cost",
    )
    maximum = float(table["total_cost_inr"].max())
    for position, value in zip(positions, table["total_cost_inr"]):
        axis.text(
            position, value + maximum * 0.02, f"{value:,.0f}", ha="center", va="bottom"
        )
    axis.set_xticks(
        positions,
        [
            f"{threshold:g}" + ("\nselected" if threshold == selected else "")
            for threshold in table["threshold"]
        ],
    )
    axis.set_ylim(0, max(1.0, maximum * 1.18))
    axis.set_xlabel("Risk threshold")
    axis.set_ylabel("Total test cost (INR)")
    axis.set_title("Threshold costs: FP × INR 15 + FN × INR 120")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=2, frameon=False)
    _style_axis(axis)
    return figure


def plot_threshold_tradeoffs(table: pd.DataFrame, selected: float) -> Figure:
    """Pair measured metric changes with FP/FN counts; do not fit or select."""
    figure, (metrics_axis, counts_axis) = plt.subplots(
        1, 2, figsize=(11, 4.6), layout="constrained"
    )
    for column, label, color in (
        ("precision", "Precision", "#2563eb"),
        ("recall", "Recall", "#0f766e"),
        ("f1", "F1", "#b45309"),
    ):
        metrics_axis.plot(
            table["threshold"], table[column], marker="o", color=color, label=label
        )
    for column, label, color in (
        ("fp", "False positives", "#2563eb"),
        ("fn", "Missed refunds (FN)", "#b45309"),
    ):
        counts_axis.plot(
            table["threshold"], table[column], marker="o", color=color, label=label
        )
    for axis in (metrics_axis, counts_axis):
        axis.axvline(selected, color="#9ca3af", linestyle="--", linewidth=1)
        axis.set_xticks(table["threshold"])
        axis.set_xlabel("Risk threshold")
        axis.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.14), ncols=2, frameon=False
        )
        _style_axis(axis)
    metrics_axis.set_ylim(0, 1.05)
    metrics_axis.set_ylabel("Score")
    metrics_axis.set_title("Precision, recall and F1")
    counts_axis.set_ylim(bottom=0)
    counts_axis.set_ylabel("Test orders")
    counts_axis.set_title("False positives and missed refunds")
    return figure
