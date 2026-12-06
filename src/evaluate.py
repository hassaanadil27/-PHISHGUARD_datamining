"""Evaluation metrics and professional plots.

Every metric reported by the pipeline is computed here from real predictions on
a held-out partition. Nothing is hard-coded.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from . import config as C  # noqa: E402

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 130,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9,
    }
)

NAVY = "#0f172a"
CRIMSON = "#e11d48"
TEAL = "#0d9488"


def compute_metrics(
    y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5
) -> dict:
    """Full metric set for a binary phishing detector."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y_true)),
        "n_phishing": int(y_true.sum()),
        "n_legitimate": int((y_true == 0).sum()),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "brier": float(brier_score_loss(y_true, y_score)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "false_positive_rate": float(fp / max(fp + tn, 1)),
        "false_negative_rate": float(fn / max(fn + tp, 1)),
        "missed_phish_per_1000": float(1000 * fn / max(fn + tp, 1)),
        "false_alarms_per_1000": float(1000 * fp / max(fp + tn, 1)),
    }


def best_f2_threshold(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, list[dict]]:
    """Pick the threshold that maximises F2 (recall-weighted) on validation."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    rows = []
    for thr in np.round(np.arange(0.05, 0.951, 0.01), 2):
        pred = (y_score >= thr).astype(int)
        tp = int(((pred == 1) & (y_true == 1)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())
        tn = int(((pred == 0) & (y_true == 0)).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f2 = 5 * prec * rec / max(4 * prec + rec, 1e-12)
        rows.append(
            {
                "threshold": float(thr),
                "precision": prec,
                "recall": rec,
                "f2": f2,
                "missed_phish_per_1000": 1000 * fn / max(fn + tp, 1),
                "false_alarms_per_1000": 1000 * fp / max(fp + tn, 1),
            }
        )
    best = max(rows, key=lambda r: (r["f2"], r["recall"]))
    return best["threshold"], rows


def save_metrics(metrics: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")


def plot_confusion_roc(
    y_true: np.ndarray, y_score: np.ndarray, threshold: float, title: str, path: Path
) -> None:
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_score) >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc = roc_auc_score(y_true, y_score)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    im = ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center",
                color="white" if v > cm.max() / 2 else NAVY, fontsize=10)
    ax.set_xticks([0, 1], ["legitimate", "phishing"])
    ax.set_yticks([0, 1], ["legitimate", "phishing"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix @ {threshold:.2f}")
    ax.grid(False)

    ax = axes[1]
    ax.plot(fpr, tpr, color=CRIMSON, lw=2, label=f"ROC-AUC = {auc:.5f}")
    ax.plot([0, 1], [0, 1], "--", color="#94a3b8", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve")
    ax.legend(loc="lower right")

    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_precision_recall(
    y_true: np.ndarray, y_score: np.ndarray, title: str, path: Path
) -> None:
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    ap = average_precision_score(y_true, y_score)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.plot(recall, precision, color=TEAL, lw=2, label=f"PR-AUC = {ap:.5f}")
    ax.set_xlabel("Recall (phishing caught)")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="lower left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_reliability(
    y_true: np.ndarray, y_score: np.ndarray, title: str, path: Path, n_bins: int = 12
) -> None:
    """Reliability diagram plus Brier score."""
    from sklearn.calibration import calibration_curve

    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    prob_true, prob_pred = calibration_curve(y_true, y_score, n_bins=n_bins, strategy="quantile")
    brier = brier_score_loss(y_true, y_score)
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.plot([0, 1], [0, 1], "--", color="#94a3b8", lw=1, label="Perfect calibration")
    ax.plot(prob_pred, prob_true, marker="o", color=TEAL, lw=2,
            label=f"Model (Brier = {brier:.5f})")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed phishing frequency")
    ax.set_title(title)
    ax.legend(loc="upper left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def results_to_frame(results: list[dict]) -> "object":
    import pandas as pd

    return pd.DataFrame(results)
