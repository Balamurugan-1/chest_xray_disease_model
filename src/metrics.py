"""Evaluation metrics, threshold optimisation and diagnostic plots.

Everything operates on NumPy arrays of shape ``NxC`` (probabilities/targets),
so this module is independent of the training framework.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def _safe_auroc(targets: np.ndarray, probs: np.ndarray) -> float:
    """ROC AUC that returns NaN when a class has a single label present."""
    if len(np.unique(targets)) < 2:
        return float("nan")
    return float(roc_auc_score(targets, probs))


def compute_auroc(
    targets: np.ndarray, probs: np.ndarray, class_names: List[str]
) -> Dict[str, float]:
    """Compute per-class, macro and micro AUROC.

    Args:
        targets: ``NxC`` binary ground truth.
        probs: ``NxC`` predicted probabilities.
        class_names: Names for each of the ``C`` columns.

    Returns:
        Dict with ``per_class`` (mapping), ``macro_auroc`` and ``micro_auroc``.
    """
    per_class = {
        name: _safe_auroc(targets[:, i], probs[:, i])
        for i, name in enumerate(class_names)
    }
    valid = [v for v in per_class.values() if not np.isnan(v)]
    macro = float(np.mean(valid)) if valid else float("nan")
    try:
        micro = float(roc_auc_score(targets, probs, average="micro"))
    except ValueError:
        micro = float("nan")
    return {"per_class": per_class, "macro_auroc": macro, "micro_auroc": micro}


def optimize_thresholds(
    targets: np.ndarray, probs: np.ndarray, num_steps: int = 200
) -> np.ndarray:
    """Search the F1-optimal decision threshold per class.

    Args:
        targets: ``NxC`` binary ground truth.
        probs: ``NxC`` predicted probabilities.
        num_steps: Number of candidate thresholds in (0, 1).

    Returns:
        ``C``-length array of optimal thresholds (defaults to 0.5 for classes
        with no positives).
    """
    num_classes = targets.shape[1]
    thresholds = np.full(num_classes, 0.5, dtype=np.float32)
    candidates = np.linspace(0.01, 0.99, num_steps)
    for c in range(num_classes):
        if targets[:, c].sum() == 0:
            continue
        best_f1, best_thr = -1.0, 0.5
        for thr in candidates:
            preds = (probs[:, c] >= thr).astype(np.int32)
            score = f1_score(targets[:, c], preds, zero_division=0)
            if score > best_f1:
                best_f1, best_thr = score, thr
        thresholds[c] = best_thr
    return thresholds


def compute_classification_metrics(
    targets: np.ndarray,
    probs: np.ndarray,
    thresholds: np.ndarray,
    class_names: List[str],
) -> Dict[str, object]:
    """Compute precision/recall/F1 (per-class + averaged) at given thresholds."""
    preds = (probs >= thresholds[None, :]).astype(np.int32)
    per_class: Dict[str, Dict[str, float]] = {}
    for i, name in enumerate(class_names):
        per_class[name] = {
            "precision": float(precision_score(targets[:, i], preds[:, i], zero_division=0)),
            "recall": float(recall_score(targets[:, i], preds[:, i], zero_division=0)),
            "f1": float(f1_score(targets[:, i], preds[:, i], zero_division=0)),
            "threshold": float(thresholds[i]),
        }
    return {
        "per_class": per_class,
        "macro_precision": float(precision_score(targets, preds, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(targets, preds, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(targets, preds, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(targets, preds, average="micro", zero_division=0)),
    }


def plot_training_curves(history: Dict[str, List[float]], out_path: str | Path) -> None:
    """Plot train/val loss and the monitored AUROC across epochs."""
    epochs = range(1, len(history.get("train_loss", [])) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(epochs, history.get("train_loss", []), label="Train loss")
    axes[0].plot(epochs, history.get("val_loss", []), label="Val loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss curves")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history.get("macro_auroc", []), label="Macro AUROC", color="C2")
    axes[1].plot(epochs, history.get("micro_auroc", []), label="Micro AUROC", color="C3")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("AUROC")
    axes[1].set_title("Validation AUROC")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_lr_schedule(lrs: List[float], out_path: str | Path) -> None:
    """Plot the realised learning-rate schedule."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(range(1, len(lrs) + 1), lrs, color="C0")
    ax.set_xlabel("Step")
    ax.set_ylabel("Learning rate")
    ax.set_title("Learning rate schedule")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_per_class_auroc(
    per_class: Dict[str, float], out_path: str | Path
) -> None:
    """Bar chart of per-class AUROC."""
    names = list(per_class.keys())
    values = [0.0 if np.isnan(v) else v for v in per_class.values()]
    order = np.argsort(values)
    names = [names[i] for i in order]
    values = [values[i] for i in order]

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(names, values, color="C0")
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("AUROC")
    ax.set_title("Per-class AUROC")
    for i, v in enumerate(values):
        ax.text(min(v + 0.01, 0.98), i, f"{v:.3f}", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_roc_curves(
    targets: np.ndarray,
    probs: np.ndarray,
    class_names: List[str],
    out_path: str | Path,
) -> None:
    """Overlay per-class ROC curves on a single axis."""
    fig, ax = plt.subplots(figsize=(9, 8))
    for i, name in enumerate(class_names):
        if len(np.unique(targets[:, i])) < 2:
            continue
        fpr, tpr, _ = roc_curve(targets[:, i], probs[:, i])
        ax.plot(fpr, tpr, label=f"{name} ({auc(fpr, tpr):.3f})", linewidth=1.0)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_pr_curves(
    targets: np.ndarray,
    probs: np.ndarray,
    class_names: List[str],
    out_path: str | Path,
) -> None:
    """Overlay per-class precision-recall curves."""
    fig, ax = plt.subplots(figsize=(9, 8))
    for i, name in enumerate(class_names):
        if targets[:, i].sum() == 0:
            continue
        precision, recall, _ = precision_recall_curve(targets[:, i], probs[:, i])
        ax.plot(recall, precision, label=f"{name} ({auc(recall, precision):.3f})", linewidth=1.0)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curves")
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrices(
    targets: np.ndarray,
    probs: np.ndarray,
    thresholds: np.ndarray,
    class_names: List[str],
    out_path: str | Path,
) -> None:
    """Plot a grid of per-class 2x2 confusion matrices."""
    preds = (probs >= thresholds[None, :]).astype(np.int32)
    n = len(class_names)
    cols = 5
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 2.6))
    axes = np.array(axes).reshape(-1)
    for i, name in enumerate(class_names):
        cm = confusion_matrix(targets[:, i], preds[:, i], labels=[0, 1])
        ax = axes[i]
        ax.imshow(cm, cmap="Blues")
        ax.set_title(name, fontsize=8)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["0", "1"], fontsize=7)
        ax.set_yticklabels(["0", "1"], fontsize=7)
        thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
        for r in range(2):
            for c in range(2):
                ax.text(
                    c, r, str(cm[r, c]), ha="center", va="center", fontsize=8,
                    color="white" if cm[r, c] > thresh else "black",
                )
    for j in range(n, len(axes)):
        axes[j].axis("off")
    fig.suptitle("Per-class confusion matrices", y=1.0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_metrics_markdown(
    auroc: Dict[str, object],
    cls_metrics: Dict[str, object],
    class_names: List[str],
    out_path: str | Path,
    title: str = "Per-class metrics",
) -> None:
    """Write a Markdown table of per-class AUROC/precision/recall/F1."""
    per_class_auroc: Dict[str, float] = auroc["per_class"]
    per_class_cls: Dict[str, Dict[str, float]] = cls_metrics["per_class"]
    lines = [
        f"# {title}",
        "",
        f"- **Macro AUROC:** {auroc['macro_auroc']:.4f}",
        f"- **Micro AUROC:** {auroc['micro_auroc']:.4f}",
        f"- **Macro F1:** {cls_metrics['macro_f1']:.4f}",
        f"- **Micro F1:** {cls_metrics['micro_f1']:.4f}",
        "",
        "| Class | AUROC | Precision | Recall | F1 | Threshold |",
        "|-------|------:|----------:|-------:|---:|----------:|",
    ]
    for name in class_names:
        m = per_class_cls[name]
        auc_val = per_class_auroc[name]
        auc_str = "n/a" if np.isnan(auc_val) else f"{auc_val:.4f}"
        lines.append(
            f"| {name} | {auc_str} | {m['precision']:.4f} | "
            f"{m['recall']:.4f} | {m['f1']:.4f} | {m['threshold']:.3f} |"
        )
    Path(out_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
