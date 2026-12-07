"""Metrics, the cost based alarm threshold, and the plots the README shows."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display in CI

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)

THRESHOLD_GRID = np.round(np.arange(0.01, 1.00, 0.01), 2)


def ranking_metrics(y_true: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    """Threshold free quality: how well the ranking separates failures.

    Average precision is the headline rather than accuracy, because a model that never
    raises an alarm is 96.6 percent accurate and useless.
    """
    return {
        "average_precision": round(float(average_precision_score(y_true, probabilities)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probabilities)), 4),
    }


def metrics_at_threshold(
    y_true: np.ndarray, probabilities: np.ndarray, threshold: float
) -> dict[str, float | int]:
    """Confusion counts and the derived rates at one alarm threshold."""
    predicted = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "threshold": round(float(threshold), 4),
        "true_positive": int(tp),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_negative": int(tn),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
    }


def expected_cost(
    stats: dict[str, float | int], inspection_cost: float, missed_failure_cost: float
) -> float:
    """Expected maintenance cost of one operating point, in currency units."""
    return round(
        float(stats["false_positive"]) * inspection_cost
        + float(stats["false_negative"]) * missed_failure_cost,
        2,
    )


def choose_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    inspection_cost: float,
    missed_failure_cost: float,
) -> dict[str, float | int]:
    """Pick the alarm threshold that minimises expected maintenance cost.

    A false alarm costs an inspection. A missed failure costs the repair plus the
    downtime the failure causes, and it is the expensive side by a wide margin. With
    the defaults here, 50 against 2500, an alarm is worth raising if it is more than
    about one in fifty likely to be real.
    """
    best: dict[str, float | int] | None = None
    for threshold in THRESHOLD_GRID:
        stats = metrics_at_threshold(y_true, probabilities, float(threshold))
        cost = expected_cost(stats, inspection_cost, missed_failure_cost)
        if best is None or cost < best["expected_cost"]:
            best = {**stats, "expected_cost": cost}

    assert best is not None
    return best


def save_pr_curve(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    path: Path,
    title: str,
) -> None:
    """Precision recall curve, with the operating point marked."""
    precision, recall, _ = precision_recall_curve(y_true, probabilities)
    ap = average_precision_score(y_true, probabilities)
    chosen = metrics_at_threshold(y_true, probabilities, threshold)

    figure, axes = plt.subplots(figsize=(6.0, 4.2), dpi=140)
    axes.plot(recall, precision, color="#1f4e79", linewidth=2, label=f"average precision {ap:.3f}")
    axes.scatter(
        [chosen["recall"]],
        [chosen["precision"]],
        color="#b03a2e",
        zorder=3,
        label=f"alarm at {threshold:.2f}",
    )
    baseline = float(np.mean(y_true))
    axes.axhline(baseline, color="#888888", linestyle="--", linewidth=1,
                 label=f"always alarm ({baseline:.3f})")
    axes.set_xlabel("recall, failures caught")
    axes.set_ylabel("precision, alarms that were real")
    axes.set_title(title)
    axes.set_xlim(0, 1.02)
    axes.set_ylim(0, 1.02)
    axes.grid(alpha=0.3)
    axes.legend(loc="lower left", fontsize=8)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def save_confusion_matrix(
    y_true: np.ndarray, probabilities: np.ndarray, threshold: float, path: Path
) -> None:
    """Confusion matrix at the operating point, counts and labels."""
    predicted = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(y_true, predicted, labels=[0, 1])

    figure, axes = plt.subplots(figsize=(4.2, 3.6), dpi=140)
    image = axes.imshow(matrix, cmap="Blues")
    for row in range(2):
        for column in range(2):
            axes.text(
                column,
                row,
                f"{matrix[row, column]:,}",
                ha="center",
                va="center",
                color="white" if matrix[row, column] > matrix.max() / 2 else "#111111",
                fontsize=12,
            )
    axes.set_xticks([0, 1], ["no alarm", "alarm"])
    axes.set_yticks([0, 1], ["healthy", "failed"])
    axes.set_xlabel(f"prediction at {threshold:.2f}")
    axes.set_ylabel("actual")
    axes.set_title("Test set, cost tuned threshold")
    figure.colorbar(image, ax=axes, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def save_feature_importance(
    model, matrix, y_true: np.ndarray, path: Path, seed: int, top: int = 10
) -> list[dict[str, float]]:
    """Permutation importance on the test set.

    Permutation rather than split gain, because it measures the drop in the metric
    actually reported, and it works the same way for the linear baseline.
    """
    result = permutation_importance(
        model, matrix, y_true, n_repeats=5, random_state=seed, scoring="average_precision"
    )
    names = list(matrix.columns)
    order = np.argsort(result.importances_mean)[::-1][:top]
    ranking = [
        {"feature": names[index], "importance": round(float(result.importances_mean[index]), 4)}
        for index in order
    ]

    figure, axes = plt.subplots(figsize=(6.4, 4.0), dpi=140)
    positions = np.arange(len(ranking))[::-1]
    axes.barh(
        positions,
        [item["importance"] for item in ranking],
        color="#1f4e79",
    )
    axes.set_yticks(positions, [item["feature"] for item in ranking], fontsize=9)
    axes.set_xlabel("drop in average precision when shuffled")
    axes.set_title("What the model actually uses")
    axes.grid(axis="x", alpha=0.3)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)
    return ranking
