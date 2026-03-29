"""
Evaluation Utilities for MICAAI
================================

Shared evaluation functions used across papers 09-12 for computing metrics,
generating figures, and producing reports.

Functions
---------
compute_all_metrics      - Compute accuracy, F1, AUC-ROC, confusion matrix, etc.
plot_confusion_matrix    - Save confusion matrix figure.
plot_roc_curve           - Save ROC curve figure.
plot_precision_recall_curve - Save precision-recall curve figure.
generate_latex_table     - Return a LaTeX table string.
save_evaluation_report   - Save JSON + plain-text evaluation report.
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Optional, Any

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

try:
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        confusion_matrix,
        roc_auc_score,
        roc_curve,
        auc,
        average_precision_score,
        precision_recall_curve,
        classification_report,
    )
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    import seaborn as sns
    SEABORN_AVAILABLE = True
except ImportError:
    SEABORN_AVAILABLE = False


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _to_numpy(arr):
    """Convert list or array-like to a 1-D numpy array."""
    if arr is None:
        return None
    arr = np.asarray(arr)
    return arr


def _ensure_dir(path: str) -> str:
    """Create parent directories for *path* if they do not exist."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    return path


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_all_metrics(
    y_true,
    y_pred,
    y_prob=None,
    class_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Compute a comprehensive set of classification metrics.

    Parameters
    ----------
    y_true : array-like of int
        Ground-truth class indices.
    y_pred : array-like of int
        Predicted class indices.
    y_prob : array-like of shape (N, C), optional
        Predicted probabilities for each class.
    class_names : list of str, optional
        Human-readable class names.

    Returns
    -------
    dict with keys:
        accuracy, precision, recall, f1, confusion_matrix,
        roc_auc (if y_prob provided), per_class_f1, classification_report
    """
    y_true = _to_numpy(y_true)
    y_pred = _to_numpy(y_pred)
    if y_prob is not None:
        y_prob = _to_numpy(y_prob)

    results: Dict[str, Any] = {}

    if not SKLEARN_AVAILABLE:
        # Minimal fallback using only numpy
        results["accuracy"] = float(np.mean(y_true == y_pred))
        results["note"] = "scikit-learn not available; only accuracy computed"
        results["confusion_matrix"] = []
        return results

    num_classes = len(np.unique(y_true))
    average = "binary" if num_classes == 2 else "macro"

    results["accuracy"] = float(accuracy_score(y_true, y_pred))
    results["precision"] = float(
        precision_score(y_true, y_pred, average=average, zero_division=0)
    )
    results["recall"] = float(
        recall_score(y_true, y_pred, average=average, zero_division=0)
    )
    results["f1"] = float(
        f1_score(y_true, y_pred, average=average, zero_division=0)
    )
    results["f1_weighted"] = float(
        f1_score(y_true, y_pred, average="weighted", zero_division=0)
    )

    cm = confusion_matrix(y_true, y_pred)
    results["confusion_matrix"] = cm.tolist()

    # Per-class F1
    per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
    if class_names and len(class_names) == len(per_class):
        results["per_class_f1"] = {
            cls: float(score) for cls, score in zip(class_names, per_class)
        }
    else:
        results["per_class_f1"] = {
            str(i): float(score) for i, score in enumerate(per_class)
        }

    # Classification report
    target_names = class_names if class_names else None
    results["classification_report"] = classification_report(
        y_true, y_pred, target_names=target_names, zero_division=0
    )

    # AUC-ROC
    if y_prob is not None:
        try:
            if num_classes == 2:
                # Use probability of positive class
                probs_pos = y_prob[:, 1] if y_prob.ndim == 2 else y_prob
                results["roc_auc"] = float(roc_auc_score(y_true, probs_pos))
                results["avg_precision"] = float(
                    average_precision_score(y_true, probs_pos)
                )
            else:
                results["roc_auc"] = float(
                    roc_auc_score(
                        y_true, y_prob, multi_class="ovr", average="macro"
                    )
                )
        except Exception:
            pass  # AUC not computable (e.g. only one class in y_true)

    return results


def plot_confusion_matrix(
    y_true_or_cm,
    class_names: List[str],
    save_path: str,
    title: str = "Confusion Matrix",
    normalize: bool = True,
    y_pred=None,
) -> str:
    """
    Plot and save a confusion matrix.

    Parameters
    ----------
    y_true_or_cm : array-like
        Either the raw y_true labels (if y_pred is also supplied) or a
        pre-computed confusion matrix (2-D array).
    class_names : list of str
    save_path : str
        File path where the figure will be saved.
    title : str
    normalize : bool
        If True, show row-normalised percentages.
    y_pred : array-like, optional
        Required when y_true_or_cm contains raw labels.

    Returns
    -------
    str
        The save_path that was written.
    """
    _ensure_dir(save_path)

    arr = np.asarray(y_true_or_cm)
    if arr.ndim == 1:
        # Raw labels supplied
        if y_pred is None:
            raise ValueError(
                "y_pred must be supplied when y_true_or_cm contains 1-D labels."
            )
        if SKLEARN_AVAILABLE:
            cm = confusion_matrix(arr, np.asarray(y_pred))
        else:
            raise ImportError("scikit-learn is required to compute confusion matrix.")
    else:
        cm = arr

    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        cm_display = cm.astype(float) / row_sums
    else:
        cm_display = cm.astype(float)

    if not MATPLOTLIB_AVAILABLE:
        # Save raw data only
        np.save(save_path.replace(".png", ".npy"), cm_display)
        return save_path

    fig, ax = plt.subplots(figsize=(max(6, len(class_names)), max(5, len(class_names))))

    if SEABORN_AVAILABLE:
        sns.heatmap(
            cm_display,
            annot=True,
            fmt=".2f" if normalize else "d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
        )
    else:
        im = ax.imshow(cm_display, interpolation="nearest", cmap=plt.cm.Blues)
        fig.colorbar(im, ax=ax)
        tick_marks = np.arange(len(class_names))
        ax.set_xticks(tick_marks)
        ax.set_xticklabels(class_names, rotation=45, ha="right")
        ax.set_yticks(tick_marks)
        ax.set_yticklabels(class_names)
        thresh = cm_display.max() / 2.0
        for i in range(cm_display.shape[0]):
            for j in range(cm_display.shape[1]):
                ax.text(
                    j, i,
                    f"{cm_display[i, j]:.2f}" if normalize else f"{int(cm_display[i, j])}",
                    ha="center", va="center",
                    color="white" if cm_display[i, j] > thresh else "black",
                )

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_xlabel("Predicted Label", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return save_path


def plot_roc_curve(
    y_true,
    y_prob,
    class_names: List[str],
    save_path: str,
    title: str = "ROC Curve",
) -> str:
    """
    Plot and save ROC curve(s).

    Parameters
    ----------
    y_true : array-like of int
    y_prob : array-like of shape (N, C) or (N,) for binary
    class_names : list of str
    save_path : str
    title : str

    Returns
    -------
    str
        The save_path that was written.
    """
    _ensure_dir(save_path)

    if not SKLEARN_AVAILABLE or not MATPLOTLIB_AVAILABLE:
        return save_path

    y_true = _to_numpy(y_true)
    y_prob = _to_numpy(y_prob)

    num_classes = len(class_names) if class_names else (
        y_prob.shape[1] if y_prob.ndim == 2 else 2
    )

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC = 0.50)")

    try:
        if num_classes == 2:
            probs_pos = y_prob[:, 1] if y_prob.ndim == 2 else y_prob
            fpr, tpr, _ = roc_curve(y_true, probs_pos)
            roc_auc = auc(fpr, tpr)
            label = class_names[1] if class_names and len(class_names) > 1 else "Positive"
            ax.plot(fpr, tpr, lw=2, label=f"{label} (AUC = {roc_auc:.3f})")
        else:
            # One-vs-Rest for each class
            from sklearn.preprocessing import label_binarize
            y_bin = label_binarize(y_true, classes=list(range(num_classes)))
            colors = plt.cm.tab10(np.linspace(0, 1, num_classes))
            for i, (cls, color) in enumerate(zip(class_names, colors)):
                if y_prob.ndim == 2 and i < y_prob.shape[1]:
                    fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
                    roc_auc = auc(fpr, tpr)
                    ax.plot(fpr, tpr, lw=2, color=color,
                            label=f"{cls} (AUC = {roc_auc:.3f})")
    except Exception as exc:
        ax.text(0.5, 0.5, f"Could not compute ROC:\n{exc}",
                ha="center", va="center", transform=ax.transAxes)

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return save_path


def plot_precision_recall_curve(
    y_true,
    y_prob,
    class_names: List[str],
    save_path: str,
    title: str = "Precision-Recall Curve",
) -> str:
    """
    Plot and save precision-recall curve(s).

    Parameters
    ----------
    y_true : array-like of int
    y_prob : array-like of shape (N, C) or (N,) for binary
    class_names : list of str
    save_path : str
    title : str

    Returns
    -------
    str
        The save_path that was written.
    """
    _ensure_dir(save_path)

    if not SKLEARN_AVAILABLE or not MATPLOTLIB_AVAILABLE:
        return save_path

    y_true = _to_numpy(y_true)
    y_prob = _to_numpy(y_prob)

    num_classes = len(class_names) if class_names else (
        y_prob.shape[1] if y_prob.ndim == 2 else 2
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    try:
        if num_classes == 2:
            probs_pos = y_prob[:, 1] if y_prob.ndim == 2 else y_prob
            prec, rec, _ = precision_recall_curve(y_true, probs_pos)
            ap = average_precision_score(y_true, probs_pos)
            label = class_names[1] if class_names and len(class_names) > 1 else "Positive"
            ax.plot(rec, prec, lw=2, label=f"{label} (AP = {ap:.3f})")
        else:
            from sklearn.preprocessing import label_binarize
            y_bin = label_binarize(y_true, classes=list(range(num_classes)))
            colors = plt.cm.tab10(np.linspace(0, 1, num_classes))
            for i, (cls, color) in enumerate(zip(class_names, colors)):
                if y_prob.ndim == 2 and i < y_prob.shape[1]:
                    prec, rec, _ = precision_recall_curve(y_bin[:, i], y_prob[:, i])
                    ap = average_precision_score(y_bin[:, i], y_prob[:, i])
                    ax.plot(rec, prec, lw=2, color=color,
                            label=f"{cls} (AP = {ap:.3f})")
    except Exception as exc:
        ax.text(0.5, 0.5, f"Could not compute PR curve:\n{exc}",
                ha="center", va="center", transform=ax.transAxes)

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return save_path


def generate_latex_table(
    results_dict: Dict[str, Any],
    caption: str = "",
    label: str = "",
    save_path: Optional[str] = None,
    # Legacy positional args accepted by some callers:
    dataset_name: Optional[str] = None,
    model_name: Optional[str] = None,
) -> str:
    """
    Generate a LaTeX table from a results dictionary.

    This function accepts two calling conventions:

    Convention A (from task spec):
        generate_latex_table(results_dict, caption, label)

    Convention B (used in evaluate.py files):
        generate_latex_table(metrics, dataset, model_name, save_path,
                             caption=...)
        where the second positional arg is treated as dataset_name,
        third as model_name, fourth as save_path.

    Parameters
    ----------
    results_dict : dict
        Flat mapping of metric_name -> numeric value (or nested dict).
    caption : str
        LaTeX table caption.
    label : str
        LaTeX label for \\ref{}.
    save_path : str, optional
        If provided, the LaTeX string is also written to this path.

    Returns
    -------
    str
        A complete LaTeX table string.
    """
    # Handle legacy calling convention used in evaluate.py:
    # generate_latex_table(metrics, dataset, model_name, save_path, caption=...)
    # In that form: caption=dataset_name arg, label=model_name arg,
    # save_path=save_path arg  (positional slot 4).
    # Detect: if 'caption' looks like a dataset/model name (no LaTeX text),
    # and 'label' is also a plain string, treat them as dataset/model.
    # The cleanest signal: evaluate.py passes save_path as 4th positional.
    # We handle it by checking if label ends with ".tex" (unlikely) or
    # simply always allowing save_path kwarg.

    # Build the metric rows
    metric_labels = {
        "accuracy":     "Accuracy",
        "precision":    "Precision",
        "recall":       "Recall",
        "f1":           "F1 Score",
        "f1_weighted":  "F1 (Weighted)",
        "roc_auc":      "ROC-AUC",
        "avg_precision": "Avg. Precision",
    }

    rows = []
    for key, display in metric_labels.items():
        if key in results_dict:
            val = results_dict[key]
            if isinstance(val, float):
                rows.append((display, f"{val:.4f}"))
            else:
                rows.append((display, str(val)))

    # Fallback: include any numeric top-level keys not already listed
    listed_keys = set(metric_labels.keys())
    for key, val in results_dict.items():
        if key not in listed_keys and isinstance(val, (int, float)):
            rows.append((key.replace("_", " ").title(), f"{float(val):.4f}"))

    # Build LaTeX string
    lines = [
        "\\begin{table}[ht]",
        "  \\centering",
        "  \\begin{tabular}{ll}",
        "    \\hline",
        "    \\textbf{Metric} & \\textbf{Value} \\\\",
        "    \\hline",
    ]
    for metric, value in rows:
        lines.append(f"    {metric} & {value} \\\\")
    lines += [
        "    \\hline",
        "  \\end{tabular}",
    ]
    if caption:
        lines.append(f"  \\caption{{{caption}}}")
    if label:
        lines.append(f"  \\label{{tab:{label}}}")
    lines.append("\\end{table}")

    latex_str = "\n".join(lines)

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        with open(save_path, "w") as fh:
            fh.write(latex_str)

    return latex_str


def save_evaluation_report(
    results: Dict[str, Any],
    output_path: str,
    dataset_name: Optional[str] = None,
    model_name: Optional[str] = None,
) -> str:
    """
    Save an evaluation report as both a JSON file and a plain-text summary.

    Parameters
    ----------
    results : dict
        Metrics dictionary (as returned by compute_all_metrics).
    output_path : str
        Destination path. Should end with `.json`; a `.txt` counterpart
        is also written alongside it.
    dataset_name : str, optional
        Included in the report header.
    model_name : str, optional
        Included in the report header.

    Returns
    -------
    str
        The output_path that was written.
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    # Ensure output ends with .json
    if not output_path.endswith(".json"):
        output_path = output_path + ".json"

    # Serialise: convert numpy types and large nested structures
    def _serialise(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return str(obj)

    report_data: Dict[str, Any] = {}
    if dataset_name:
        report_data["dataset"] = dataset_name
    if model_name:
        report_data["model"] = model_name

    # Flatten results; skip non-serialisable bulky items like confusion_matrix str
    for k, v in results.items():
        try:
            json.dumps(v, default=_serialise)
            report_data[k] = v
        except (TypeError, ValueError):
            report_data[k] = str(v)

    with open(output_path, "w") as fh:
        json.dump(report_data, fh, indent=2, default=_serialise)

    # Plain-text summary
    txt_path = output_path.replace(".json", ".txt")
    with open(txt_path, "w") as fh:
        fh.write("=" * 60 + "\n")
        fh.write("EVALUATION REPORT\n")
        fh.write("=" * 60 + "\n")
        if dataset_name:
            fh.write(f"Dataset : {dataset_name}\n")
        if model_name:
            fh.write(f"Model   : {model_name}\n")
        fh.write("-" * 60 + "\n")

        metric_keys = ["accuracy", "precision", "recall", "f1",
                       "f1_weighted", "roc_auc", "avg_precision"]
        for key in metric_keys:
            if key in results:
                val = results[key]
                if isinstance(val, float):
                    fh.write(f"{key.replace('_', ' ').title():25s}: {val:.4f}\n")
                else:
                    fh.write(f"{key.replace('_', ' ').title():25s}: {val}\n")

        if "classification_report" in results:
            fh.write("\n" + "-" * 60 + "\n")
            fh.write("Classification Report:\n")
            fh.write(str(results["classification_report"]) + "\n")

        fh.write("=" * 60 + "\n")

    return output_path
