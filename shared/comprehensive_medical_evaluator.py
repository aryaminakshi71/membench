"""
Comprehensive, Rigorous Evaluation Engine for MiCAAAI Medical Imaging Papers.
Computes ALL metrics needed for top-tier conference submission (IEEE EMBC, ISBI, BIBM).
Includes anti-fabrication sanity checks, bootstrap CIs, and statistical tests.

Usage:
    evaluator = ComprehensiveMedicalEvaluator(model, model_name="FoundationModel")
    results = evaluator.run_full_evaluation(datasets, baselines)
    evaluator.save_results(results, output_dir)
"""

import json
import time
import logging
import warnings
import numpy as np
import os
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, field, asdict
import datetime

logger = logging.getLogger("ComprehensiveMedicalEvaluator")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

try:
    from sklearn.metrics import (
        accuracy_score, balanced_accuracy_score,
        f1_score, precision_score, recall_score,
        roc_auc_score, average_precision_score,
        confusion_matrix, classification_report,
        cohen_kappa_score, matthews_corrcoef,
        brier_score_loss, log_loss,
    )
    from sklearn.calibration import calibration_curve
    from sklearn.model_selection import StratifiedKFold
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    logger.error("scikit-learn not available — install it for full evaluation")

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# ─────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────
BOOTSTRAP_N = 1000
SEEDS = [42, 123, 456]
N_FOLDS = 5
EPSILON = 1e-10
PERFECT_THRESHOLD = 0.99   # Above this, warn
SUSPICIOUS_STD = 1e-6      # Below this, std is suspicious


# ─────────────────────────────────────────────────────────
# Data classes
# ─────────────────────────────────────────────────────────
@dataclass
class PerClassMetrics:
    class_id: int
    class_name: str
    precision: float = 0.0
    recall: float = 0.0      # sensitivity
    specificity: float = 0.0
    f1: float = 0.0
    npv: float = 0.0         # negative predictive value
    auc_roc: float = 0.0
    auprc: float = 0.0       # area under precision-recall curve
    support: int = 0


@dataclass
class CalibrationMetrics:
    ece: float = 0.0          # Expected Calibration Error
    mce: float = 0.0          # Maximum Calibration Error
    brier_score: float = 0.0
    negative_log_likelihood: float = 0.0


@dataclass
class ClassificationBundle:
    """All classification metrics for one (dataset, fold, seed)."""
    accuracy: float = 0.0
    balanced_accuracy: float = 0.0
    macro_f1: float = 0.0
    micro_f1: float = 0.0
    weighted_f1: float = 0.0
    macro_precision: float = 0.0
    macro_recall: float = 0.0
    weighted_precision: float = 0.0
    weighted_recall: float = 0.0
    macro_auc_roc: float = 0.0
    weighted_auc_roc: float = 0.0
    macro_auprc: float = 0.0
    cohen_kappa: float = 0.0
    mcc: float = 0.0           # Matthews Correlation Coefficient
    per_class: List[PerClassMetrics] = field(default_factory=list)
    calibration: CalibrationMetrics = field(default_factory=CalibrationMetrics)
    confusion_matrix: List[List[int]] = field(default_factory=list)
    inference_time_ms: float = 0.0
    n_params: int = 0


@dataclass
class DatasetResult:
    dataset: str
    n_samples: int
    n_classes: int
    class_names: List[str]
    # Aggregated metrics (mean ± std across seeds × folds)
    metrics_mean: ClassificationBundle = field(default_factory=ClassificationBundle)
    metrics_std: ClassificationBundle = field(default_factory=ClassificationBundle)
    # 95% and 99% bootstrap CI for key metrics
    ci_95: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    ci_99: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    # Per-fold results (for statistical tests)
    fold_results: List[ClassificationBundle] = field(default_factory=list)
    # Aggregated confusion matrix (sum over all folds)
    aggregate_confusion_matrix: List[List[int]] = field(default_factory=list)
    # Sanity flags
    sanity_issues: List[str] = field(default_factory=list)


@dataclass
class BaselineComparison:
    baseline_name: str
    dataset: str
    metrics_mean: ClassificationBundle = field(default_factory=ClassificationBundle)
    metrics_std: ClassificationBundle = field(default_factory=ClassificationBundle)
    stat_tests: Dict[str, Any] = field(default_factory=dict)


@dataclass
class FullMedicalEvaluationResult:
    model_name: str
    timestamp: str
    dataset_results: Dict[str, DatasetResult] = field(default_factory=dict)
    baseline_comparisons: Dict[str, Dict[str, BaselineComparison]] = field(default_factory=dict)
    ablation_results: Dict[str, Dict[str, DatasetResult]] = field(default_factory=dict)
    sanity_check_log: List[str] = field(default_factory=list)
    passed_sanity: bool = True


# ─────────────────────────────────────────────────────────
# Calibration metrics
# ─────────────────────────────────────────────────────────
def compute_ece(y_true: np.ndarray, y_proba: np.ndarray, n_bins: int = 10) -> Tuple[float, float]:
    """Expected Calibration Error and Maximum Calibration Error."""
    n_classes = y_proba.shape[1] if y_proba.ndim > 1 else 2
    ece_total = 0.0
    mce_total = 0.0
    n = len(y_true)

    for c in range(n_classes):
        if y_proba.ndim > 1:
            probs = y_proba[:, c]
        else:
            probs = y_proba if c == 1 else 1 - y_proba
        labels_c = (y_true == c).astype(int)

        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        ece_c = 0.0
        mce_c = 0.0
        for lo, hi in zip(bin_boundaries[:-1], bin_boundaries[1:]):
            mask = (probs >= lo) & (probs < hi)
            if mask.sum() == 0:
                continue
            acc_bin = labels_c[mask].mean()
            conf_bin = probs[mask].mean()
            bin_ece = abs(acc_bin - conf_bin) * mask.sum() / n
            ece_c += bin_ece
            mce_c = max(mce_c, abs(acc_bin - conf_bin))
        ece_total += ece_c
        mce_total = max(mce_total, mce_c)

    return ece_total / n_classes, mce_total


# ─────────────────────────────────────────────────────────
# Core metric computation
# ─────────────────────────────────────────────────────────
def compute_classification_bundle(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray],
    class_names: Optional[List[str]] = None,
    inference_time_ms: float = 0.0,
    n_params: int = 0,
) -> ClassificationBundle:
    """Compute the full classification metric bundle."""
    if not SKLEARN_AVAILABLE:
        raise ImportError("scikit-learn required")

    bundle = ClassificationBundle()
    bundle.inference_time_ms = inference_time_ms
    bundle.n_params = n_params

    classes = sorted(np.unique(y_true))
    n_classes = len(classes)
    if class_names is None:
        class_names = [str(c) for c in classes]

    # Basic metrics
    bundle.accuracy = float(accuracy_score(y_true, y_pred))
    bundle.balanced_accuracy = float(balanced_accuracy_score(y_true, y_pred))

    average_modes = ["macro", "micro", "weighted"]
    bundle.macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    bundle.micro_f1 = float(f1_score(y_true, y_pred, average="micro", zero_division=0))
    bundle.weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    bundle.macro_precision = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    bundle.macro_recall = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    bundle.weighted_precision = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    bundle.weighted_recall = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    bundle.cohen_kappa = float(cohen_kappa_score(y_true, y_pred))
    bundle.mcc = float(matthews_corrcoef(y_true, y_pred))

    # AUC metrics (need probabilities)
    if y_proba is not None:
        try:
            multi_class_mode = "ovr" if n_classes > 2 else "raise"
            if n_classes == 2:
                proba_pos = y_proba[:, 1] if y_proba.ndim > 1 else y_proba
                bundle.macro_auc_roc = float(roc_auc_score(y_true, proba_pos))
                bundle.weighted_auc_roc = bundle.macro_auc_roc
                bundle.macro_auprc = float(average_precision_score(y_true, proba_pos))
            else:
                bundle.macro_auc_roc = float(
                    roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro")
                )
                bundle.weighted_auc_roc = float(
                    roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted")
                )
        except Exception as e:
            logger.warning(f"AUC computation failed: {e}")

        # Calibration
        try:
            ece, mce = compute_ece(y_true, y_proba if y_proba.ndim > 1 else np.column_stack([1-y_proba, y_proba]))
            bundle.calibration.ece = float(ece)
            bundle.calibration.mce = float(mce)
            if n_classes == 2:
                proba_pos = y_proba[:, 1] if y_proba.ndim > 1 else y_proba
                bundle.calibration.brier_score = float(brier_score_loss(y_true, proba_pos))
            bundle.calibration.negative_log_likelihood = float(
                log_loss(y_true, y_proba if y_proba.ndim > 1 else np.column_stack([1-y_proba, y_proba]))
            )
        except Exception as e:
            logger.warning(f"Calibration computation failed: {e}")

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    bundle.confusion_matrix = cm.tolist()

    # Per-class metrics
    for i, c in enumerate(classes):
        y_true_c = (y_true == c).astype(int)
        y_pred_c = (y_pred == c).astype(int)
        tp = int(((y_true_c == 1) & (y_pred_c == 1)).sum())
        tn = int(((y_true_c == 0) & (y_pred_c == 0)).sum())
        fp = int(((y_true_c == 0) & (y_pred_c == 1)).sum())
        fn = int(((y_true_c == 1) & (y_pred_c == 0)).sum())

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # sensitivity
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0

        auc_c = 0.0
        auprc_c = 0.0
        if y_proba is not None and n_classes > 2:
            try:
                auc_c = float(roc_auc_score(y_true_c, y_proba[:, i]))
                auprc_c = float(average_precision_score(y_true_c, y_proba[:, i]))
            except Exception:
                pass

        bundle.per_class.append(PerClassMetrics(
            class_id=int(c),
            class_name=class_names[i] if i < len(class_names) else str(c),
            precision=float(prec),
            recall=float(rec),
            specificity=float(spec),
            f1=float(f1),
            npv=float(npv),
            auc_roc=float(auc_c),
            auprc=float(auprc_c),
            support=int(y_true_c.sum()),
        ))

    return bundle


# ─────────────────────────────────────────────────────────
# Bootstrap CI
# ─────────────────────────────────────────────────────────
def _bootstrap_ci(values: List[float], n: int = BOOTSTRAP_N,
                  alpha: float = 0.05) -> Tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    arr = np.array(values)
    if len(arr) < 2:
        return (float(arr[0]), float(arr[0]))
    boots = np.array([np.mean(np.random.choice(arr, size=len(arr), replace=True))
                      for _ in range(n)])
    return (float(np.percentile(boots, 100 * alpha / 2)),
            float(np.percentile(boots, 100 * (1 - alpha / 2))))


# ─────────────────────────────────────────────────────────
# Sanity checks for confusion matrix
# ─────────────────────────────────────────────────────────
def verify_confusion_matrix(cm: List[List[int]], reported_accuracy: float,
                             dataset_name: str = "") -> List[str]:
    issues = []
    cm_array = np.array(cm)
    total = int(cm_array.sum())
    if total == 0:
        issues.append(f"ERROR: {dataset_name} confusion matrix is all zeros")
        return issues
    correct = int(np.diag(cm_array).sum())
    computed_acc = correct / total
    if abs(computed_acc - reported_accuracy) > 0.005:
        issues.append(
            f"ERROR: {dataset_name} confusion matrix accuracy={computed_acc:.4f} "
            f"!= reported accuracy={reported_accuracy:.4f}"
        )
    return issues


# ─────────────────────────────────────────────────────────
# Main Evaluator
# ─────────────────────────────────────────────────────────
class ComprehensiveMedicalEvaluator:
    """
    Rigorous 5-fold cross-validation evaluator for medical image classification.

    The model must implement:
        model.fit(X_train, y_train) OR model.train_on_dataset(train_loader)
        model.predict(X) -> np.ndarray of class predictions
        model.predict_proba(X) -> np.ndarray of shape (n, n_classes)
        model.count_parameters() -> int  (optional)
    """

    def __init__(self, model_factory, model_name: str, n_folds: int = N_FOLDS):
        """
        model_factory: callable that returns a fresh model instance (for CV)
        """
        self.model_factory = model_factory
        self.model_name = model_name
        self.n_folds = n_folds

    def _run_cv_on_dataset(self, X, y, class_names: List[str],
                           seed: int) -> Tuple[List[ClassificationBundle], np.ndarray]:
        """Run N-fold stratified CV for a single seed."""
        skf = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=seed)
        fold_bundles = []
        agg_cm = np.zeros((len(class_names), len(class_names)), dtype=int)

        for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y)):
            logger.info(f"    Fold {fold_idx+1}/{self.n_folds} (seed={seed})")
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            # Data leakage check
            overlap = set(train_idx) & set(test_idx)
            if overlap:
                raise ValueError(f"DATA LEAKAGE: {len(overlap)} samples in both train and test!")

            model = self.model_factory()
            np.random.seed(seed + fold_idx)
            if hasattr(model, "set_seed"):
                model.set_seed(seed + fold_idx)

            t0 = time.perf_counter()
            model.fit(X_train, y_train)
            t_infer_start = time.perf_counter()
            y_pred = model.predict(X_test)
            t_infer_end = time.perf_counter()

            y_proba = None
            if hasattr(model, "predict_proba"):
                try:
                    y_proba = model.predict_proba(X_test)
                except Exception:
                    pass

            n_params = 0
            if hasattr(model, "count_parameters"):
                n_params = model.count_parameters()

            inference_ms = (t_infer_end - t_infer_start) * 1000 / len(y_test)
            bundle = compute_classification_bundle(
                y_test, y_pred, y_proba, class_names, inference_ms, n_params
            )
            fold_bundles.append(bundle)

            # Accumulate confusion matrix
            cm_fold = np.array(bundle.confusion_matrix)
            if cm_fold.shape == agg_cm.shape:
                agg_cm += cm_fold

        return fold_bundles, agg_cm

    def evaluate_dataset(self, X, y, dataset_name: str,
                         class_names: Optional[List[str]] = None) -> DatasetResult:
        """Run full 5-fold CV × 3 seeds evaluation."""
        classes = sorted(np.unique(y))
        n_classes = len(classes)
        if class_names is None:
            class_names = [str(c) for c in classes]

        logger.info(f"Evaluating '{dataset_name}': n={len(y)}, classes={n_classes}, seeds={SEEDS}")

        all_fold_bundles = []
        aggregate_cm = np.zeros((n_classes, n_classes), dtype=int)

        for seed in SEEDS:
            logger.info(f"  Seed {seed}...")
            fold_bundles, seed_cm = self._run_cv_on_dataset(X, y, class_names, seed)
            all_fold_bundles.extend(fold_bundles)
            aggregate_cm += seed_cm

        # Aggregate metrics
        def _mean_std(values):
            return float(np.mean(values)), float(np.std(values))

        acc_vals = [b.accuracy for b in all_fold_bundles]
        bacc_vals = [b.balanced_accuracy for b in all_fold_bundles]
        mf1_vals = [b.macro_f1 for b in all_fold_bundles]
        wf1_vals = [b.weighted_f1 for b in all_fold_bundles]
        kappa_vals = [b.cohen_kappa for b in all_fold_bundles]
        mcc_vals = [b.mcc for b in all_fold_bundles]
        mauc_vals = [b.macro_auc_roc for b in all_fold_bundles]
        ece_vals = [b.calibration.ece for b in all_fold_bundles]
        brier_vals = [b.calibration.brier_score for b in all_fold_bundles]

        mean_b = ClassificationBundle(
            accuracy=float(np.mean(acc_vals)),
            balanced_accuracy=float(np.mean(bacc_vals)),
            macro_f1=float(np.mean(mf1_vals)),
            weighted_f1=float(np.mean(wf1_vals)),
            macro_precision=float(np.mean([b.macro_precision for b in all_fold_bundles])),
            macro_recall=float(np.mean([b.macro_recall for b in all_fold_bundles])),
            weighted_precision=float(np.mean([b.weighted_precision for b in all_fold_bundles])),
            weighted_recall=float(np.mean([b.weighted_recall for b in all_fold_bundles])),
            macro_auc_roc=float(np.mean(mauc_vals)),
            weighted_auc_roc=float(np.mean([b.weighted_auc_roc for b in all_fold_bundles])),
            cohen_kappa=float(np.mean(kappa_vals)),
            mcc=float(np.mean(mcc_vals)),
            inference_time_ms=float(np.mean([b.inference_time_ms for b in all_fold_bundles])),
            confusion_matrix=aggregate_cm.tolist(),
        )
        mean_b.calibration.ece = float(np.mean(ece_vals))
        mean_b.calibration.brier_score = float(np.mean(brier_vals))

        std_b = ClassificationBundle(
            accuracy=float(np.std(acc_vals)),
            balanced_accuracy=float(np.std(bacc_vals)),
            macro_f1=float(np.std(mf1_vals)),
            weighted_f1=float(np.std(wf1_vals)),
            macro_precision=float(np.std([b.macro_precision for b in all_fold_bundles])),
            macro_recall=float(np.std([b.macro_recall for b in all_fold_bundles])),
            macro_auc_roc=float(np.std(mauc_vals)),
            cohen_kappa=float(np.std(kappa_vals)),
            mcc=float(np.std(mcc_vals)),
        )

        # Bootstrap CIs on pooled fold values
        np.random.seed(42)
        ci_95 = {
            "accuracy": _bootstrap_ci(acc_vals, BOOTSTRAP_N, 0.05),
            "balanced_accuracy": _bootstrap_ci(bacc_vals, BOOTSTRAP_N, 0.05),
            "macro_f1": _bootstrap_ci(mf1_vals, BOOTSTRAP_N, 0.05),
            "macro_auc_roc": _bootstrap_ci(mauc_vals, BOOTSTRAP_N, 0.05),
            "mcc": _bootstrap_ci(mcc_vals, BOOTSTRAP_N, 0.05),
            "cohen_kappa": _bootstrap_ci(kappa_vals, BOOTSTRAP_N, 0.05),
        }
        ci_99 = {
            "accuracy": _bootstrap_ci(acc_vals, BOOTSTRAP_N, 0.01),
            "macro_f1": _bootstrap_ci(mf1_vals, BOOTSTRAP_N, 0.01),
        }

        # Confusion matrix verification
        total_correct = int(aggregate_cm.diagonal().sum())
        total_samples = int(aggregate_cm.sum())
        computed_acc = total_correct / total_samples if total_samples > 0 else 0.0
        sanity_issues = []
        if abs(computed_acc - mean_b.accuracy) > 0.01:
            sanity_issues.append(
                f"WARN: aggregate CM accuracy={computed_acc:.4f} vs reported mean={mean_b.accuracy:.4f}"
            )

        # Suspicious std checks
        for metric_name, vals in [("accuracy", acc_vals), ("macro_f1", mf1_vals)]:
            std = np.std(vals)
            if std < 1e-10 and len(vals) > 1:
                sanity_issues.append(
                    f"ERROR: {metric_name} std={std:.2e} is machine epsilon across folds — fabricated?"
                )

        ds_result = DatasetResult(
            dataset=dataset_name,
            n_samples=len(y),
            n_classes=n_classes,
            class_names=class_names,
            metrics_mean=mean_b,
            metrics_std=std_b,
            ci_95=ci_95,
            ci_99=ci_99,
            fold_results=all_fold_bundles,
            aggregate_confusion_matrix=aggregate_cm.tolist(),
            sanity_issues=sanity_issues,
        )

        return ds_result

    def evaluate_baseline(self, baseline_factory, baseline_name: str,
                          X, y, dataset_name: str,
                          class_names: Optional[List[str]] = None) -> BaselineComparison:
        logger.info(f"  Baseline '{baseline_name}' on '{dataset_name}'...")
        orig_factory = self.model_factory
        self.model_factory = baseline_factory
        ds_result = self.evaluate_dataset(X, y, dataset_name, class_names)
        self.model_factory = orig_factory

        return BaselineComparison(
            baseline_name=baseline_name,
            dataset=dataset_name,
            metrics_mean=ds_result.metrics_mean,
            metrics_std=ds_result.metrics_std,
        )

    def statistical_comparison(
            self,
            model_fold_vals: List[float],
            baseline_fold_vals: List[float],
            metric_name: str,
    ) -> Dict[str, Any]:
        """Paired t-test + Wilcoxon + effect size."""
        from scipy.stats import ttest_rel, wilcoxon

        result = {
            "metric": metric_name,
            "model_mean": float(np.mean(model_fold_vals)),
            "baseline_mean": float(np.mean(baseline_fold_vals)),
            "model_std": float(np.std(model_fold_vals)),
            "baseline_std": float(np.std(baseline_fold_vals)),
            "delta": float(np.mean(model_fold_vals) - np.mean(baseline_fold_vals)),
        }

        if len(model_fold_vals) >= 2 and len(model_fold_vals) == len(baseline_fold_vals):
            try:
                t_stat, p_val = ttest_rel(model_fold_vals, baseline_fold_vals)
                result["paired_t_stat"] = float(t_stat)
                result["paired_t_pvalue"] = float(p_val)
            except Exception as e:
                result["paired_t_pvalue"] = None
                result["paired_t_error"] = str(e)

            try:
                diffs = np.array(model_fold_vals) - np.array(baseline_fold_vals)
                if np.all(diffs == 0):
                    result["wilcoxon_pvalue"] = 1.0
                else:
                    w_stat, w_p = wilcoxon(model_fold_vals, baseline_fold_vals)
                    result["wilcoxon_stat"] = float(w_stat)
                    result["wilcoxon_pvalue"] = float(w_p)
            except Exception as e:
                result["wilcoxon_pvalue"] = None

            pooled = np.sqrt((np.std(model_fold_vals)**2 + np.std(baseline_fold_vals)**2) / 2)
            result["cohens_d"] = float(result["delta"] / pooled) if pooled > EPSILON else 0.0
            result["significant_p005"] = (result.get("paired_t_pvalue") or 1.0) < 0.05
            result["significant_p001"] = (result.get("paired_t_pvalue") or 1.0) < 0.01

        return result

    def run_full_evaluation(
            self,
            dataset_loader,  # callable: (dataset_name) -> (X, y, class_names)
            dataset_names: List[str],
            baseline_factories: Optional[Dict[str, Any]] = None,
            ablation_factories: Optional[Dict[str, Any]] = None,
    ) -> FullMedicalEvaluationResult:
        result = FullMedicalEvaluationResult(
            model_name=self.model_name,
            timestamp=datetime.datetime.utcnow().isoformat() + "Z",
        )

        # Determine worker count.  Medical models are CPU-heavy (training per fold),
        # so use threads (safe: each dataset loads its own data + creates model via factory).
        n_workers = min(
            len(dataset_names),
            int(os.environ.get("EVAL_WORKERS", str(min(len(dataset_names), os.cpu_count() or 4))))
        )
        logger.info(f"Parallel dataset workers: {n_workers} (set EVAL_WORKERS to override)")

        # 1. Main model — parallel across datasets
        logger.info(f"=== Main evaluation: {self.model_name} ===")

        def _eval_main_ds(ds_name):
            X, y, class_names = dataset_loader(ds_name)
            ds_result = self.evaluate_dataset(X, y, ds_name, class_names)
            logger.info(f"  [worker] {ds_name} done")
            return ds_name, ds_result

        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futures = {pool.submit(_eval_main_ds, ds): ds for ds in dataset_names}
            for fut in as_completed(futures):
                ds_name, ds_result = fut.result()
                result.dataset_results[ds_name] = ds_result
                for issue in ds_result.sanity_issues:
                    result.sanity_check_log.append(issue)

        # 2. Baselines — parallel: (dataset × baseline) pairs
        if baseline_factories:
            logger.info("=== Baseline comparisons ===")

            def _eval_bl(ds_name, bl_name, bl_factory):
                X, y, class_names = dataset_loader(ds_name)
                bc = self.evaluate_baseline(bl_factory, bl_name, X, y, ds_name, class_names)
                return ds_name, bl_name, bc

            bl_tasks = [
                (ds_name, bl_name, bl_factory)
                for ds_name in dataset_names
                for bl_name, bl_factory in baseline_factories.items()
            ]
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                futures = {pool.submit(_eval_bl, *t): t for t in bl_tasks}
                for fut in as_completed(futures):
                    ds_name, bl_name, bc = fut.result()
                    result.baseline_comparisons.setdefault(ds_name, {})[bl_name] = bc

        # 3. Ablation — parallel across datasets for each config
        if ablation_factories:
            logger.info("=== Ablation ===")

            def _eval_abl(config_name, abl_factory, ds_name):
                orig = self.model_factory
                self.model_factory = abl_factory
                X, y, class_names = dataset_loader(ds_name)
                ds_result = self.evaluate_dataset(X, y, f"{ds_name}_ablation_{config_name}", class_names)
                self.model_factory = orig
                return config_name, ds_name, ds_result

            abl_tasks = [
                (cfg, fac, ds)
                for cfg, fac in ablation_factories.items()
                for ds in dataset_names
            ]
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                futures = {pool.submit(_eval_abl, *t): t for t in abl_tasks}
                for fut in as_completed(futures):
                    cfg, ds_name, ds_result = fut.result()
                    result.ablation_results.setdefault(cfg, {})[ds_name] = ds_result

        # 4. Cross-dataset identical check
        all_accs = {k: v.metrics_mean.accuracy for k, v in result.dataset_results.items()}
        unique_accs = set(f"{v:.8f}" for v in all_accs.values())
        if len(unique_accs) == 1 and len(all_accs) > 1:
            msg = (f"ERROR: All datasets have identical accuracy={list(all_accs.values())[0]:.8f}"
                   " — copy-paste detected!")
            result.sanity_check_log.append(msg)
            result.passed_sanity = False
            logger.error(msg)

        # 5. Perfect score warning
        for ds_name, ds_result in result.dataset_results.items():
            if ds_result.metrics_mean.accuracy >= PERFECT_THRESHOLD:
                msg = (f"WARNING: {ds_name} accuracy={ds_result.metrics_mean.accuracy:.4f} "
                       f">= {PERFECT_THRESHOLD}. Check for data leakage.")
                result.sanity_check_log.append(msg)
                logger.warning(msg)

        if result.passed_sanity and not any("ERROR" in s for s in result.sanity_check_log):
            logger.info("All sanity checks passed.")
        else:
            result.passed_sanity = False
            logger.error("Sanity checks FAILED — check sanity_check_log before submitting paper!")

        return result

    def save_results(self, result: FullMedicalEvaluationResult, output_dir: str):
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        def _to_serializable(obj):
            if hasattr(obj, "__dataclass_fields__"):
                return {k: _to_serializable(v) for k, v in asdict(obj).items()}
            if isinstance(obj, dict):
                return {str(k): _to_serializable(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [_to_serializable(v) for v in obj]
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj

        data = _to_serializable(result)
        main_path = out / "comprehensive_results.json"
        with open(main_path, "w") as f:
            json.dump(data, f, indent=2)
        logger.info(f"Results saved to {main_path}")

        # Sanity report
        sanity_path = out / "sanity_report.txt"
        with open(sanity_path, "w") as f:
            f.write(f"SANITY CHECK: {'PASSED' if result.passed_sanity else 'FAILED'}\n\n")
            for issue in result.sanity_check_log:
                f.write(issue + "\n")

        # Human-readable summary
        self._write_summary(result, out / "results_summary.txt")

    def _write_summary(self, result: FullMedicalEvaluationResult, path: Path):
        lines = [
            f"=== {result.model_name} — Medical Evaluation Summary ===",
            f"Timestamp: {result.timestamp}",
            f"Seeds: {SEEDS} | Folds: {self.n_folds}",
            "",
        ]
        for ds_name, ds_result in result.dataset_results.items():
            m = ds_result.metrics_mean
            s = ds_result.metrics_std
            lines += [
                f"--- {ds_name} (n={ds_result.n_samples}, classes={ds_result.n_classes}) ---",
                f"  Accuracy:        {m.accuracy:.4f} ± {s.accuracy:.4f}  "
                f"95%CI={ds_result.ci_95.get('accuracy', ('?','?'))}",
                f"  Balanced Acc:    {m.balanced_accuracy:.4f} ± {s.balanced_accuracy:.4f}",
                f"  Macro F1:        {m.macro_f1:.4f} ± {s.macro_f1:.4f}  "
                f"95%CI={ds_result.ci_95.get('macro_f1', ('?','?'))}",
                f"  Weighted F1:     {m.weighted_f1:.4f} ± {s.weighted_f1:.4f}",
                f"  Macro AUC-ROC:   {m.macro_auc_roc:.4f} ± {s.macro_auc_roc:.4f}",
                f"  Cohen's Kappa:   {m.cohen_kappa:.4f} ± {s.cohen_kappa:.4f}",
                f"  MCC:             {m.mcc:.4f} ± {s.mcc:.4f}",
                f"  ECE:             {m.calibration.ece:.4f}",
                f"  Brier Score:     {m.calibration.brier_score:.4f}",
                f"  Inference (ms):  {m.inference_time_ms:.2f}",
                "",
            ]
            if ds_result.sanity_issues:
                for issue in ds_result.sanity_issues:
                    lines.append(f"  [!] {issue}")
                lines.append("")

        lines.append("=== Sanity Checks ===")
        for issue in result.sanity_check_log:
            lines.append(issue)
        if not result.sanity_check_log:
            lines.append("No issues found.")

        with open(path, "w") as f:
            f.write("\n".join(lines))
