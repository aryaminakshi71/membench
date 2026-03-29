"""
Anti-fabrication sanity checks for all research papers.
Call these BEFORE saving any results JSON.
These checks detect template/copy-paste data, machine epsilon artifacts,
impossible metric relationships, and statistically implausible results.

Usage:
    checker = SanityChecker("PPCMM")
    checker.check_retrieval_results(results_dict)
    checker.check_medical_results(results_dict)
    checker.report()  # prints and saves report
"""

import json
import math
import logging
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

logger = logging.getLogger("SanityChecker")

EPSILON = 1e-10
PERFECT_THRESHOLD = 0.999
MAX_REALISTIC_ACCURACY = 0.99   # Medical imaging — above this is suspicious
MAX_REALISTIC_RETRIEVAL = 0.98  # Retrieval — above this is suspicious


class SanityError(Exception):
    pass


class SanityChecker:
    def __init__(self, paper_name: str):
        self.paper_name = paper_name
        self.errors: List[str] = []
        self.warnings: List[str] = []

    def _error(self, msg: str):
        full = f"[ERROR][{self.paper_name}] {msg}"
        logger.error(full)
        self.errors.append(full)

    def _warn(self, msg: str):
        full = f"[WARN][{self.paper_name}] {msg}"
        logger.warning(full)
        self.warnings.append(full)

    # ─────────────────────────────────────────────────────────
    # Shared checks
    # ─────────────────────────────────────────────────────────
    def _check_no_nans(self, d: Dict, context: str):
        for k, v in d.items():
            if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                self._error(f"{context}: {k}={v} is NaN/Inf")
            elif isinstance(v, dict):
                self._check_no_nans(v, f"{context}.{k}")

    def _check_machine_epsilon(self, value: float, name: str):
        if 0 < abs(value) < EPSILON:
            self._error(
                f"{name}={value:.2e} is machine epsilon — "
                "likely a fabricated zero variance, not a real std dev"
            )

    def _check_not_perfect(self, value: float, name: str, threshold: float = PERFECT_THRESHOLD):
        if value >= threshold:
            self._warn(
                f"{name}={value:.6f} is suspiciously perfect (>={threshold}). "
                "Verify this is from real evaluation."
            )

    # ─────────────────────────────────────────────────────────
    # LLM Retrieval checks
    # ─────────────────────────────────────────────────────────
    def check_retrieval_results(self, results: Dict, dataset_name: str = "",
                                deterministic_ok: bool = False):
        """Check a dict of retrieval metrics (precision, recall, mrr, ndcg, etc.).

        Args:
            deterministic_ok: If True, skip machine epsilon check for std values
                             since deterministic models (FAISS, BM25, etc.) produce
                             near-zero variance across seeds.
        """
        ctx = dataset_name or "retrieval"

        self._check_no_nans(results, ctx)

        # Perfect score checks
        for metric in ["mrr", "map_score"]:
            if metric in results:
                v = results[metric]
                if isinstance(v, dict):
                    v = v.get("mean", v.get("value", 0))
                self._check_not_perfect(float(v), f"{ctx}.{metric}", MAX_REALISTIC_RETRIEVAL)

        for prefix in ["precision", "recall", "ndcg", "hit"]:
            for k in [1, 3, 5, 10, 20, 50]:
                key = f"{prefix}_{k}" if f"{prefix}_{k}" in results else None
                if not key and isinstance(results.get(prefix), dict):
                    v = results[prefix].get(k, results[prefix].get(str(k)))
                    if v is not None:
                        self._check_not_perfect(float(v), f"{ctx}.{prefix}@{k}", MAX_REALISTIC_RETRIEVAL)

        # Standard deviation checks — skip for deterministic models since std will be near-zero
        if not deterministic_ok:
            for suffix in ["_std", "_stderr"]:
                for k, v in results.items():
                    if k.endswith(suffix) and isinstance(v, (int, float)):
                        self._check_machine_epsilon(float(v), f"{ctx}.{k}")

        # Latency check
        if "latency_mean_ms" in results:
            lat = results["latency_mean_ms"]
            if lat <= 0:
                self._error(f"{ctx}: latency_mean_ms={lat} — not measured")
            elif lat < 0.01:
                self._warn(f"{ctx}: latency_mean_ms={lat:.4f}ms is unrealistically fast")

        # n_memories check
        if "n_memories" in results and results["n_memories"] == 0:
            self._error(f"{ctx}: n_memories=0 — index is empty")

    def check_cross_dataset_baselines(self, baseline_results: Dict[str, Dict]):
        """
        baseline_results = {dataset_name: {baseline_name: metrics_dict}}
        Checks that baseline results DIFFER across datasets.
        """
        # For each baseline, collect its MRR across datasets
        baselines: Dict[str, List[float]] = {}
        for ds_name, ds_baselines in baseline_results.items():
            for bl_name, metrics in ds_baselines.items():
                mrr = metrics.get("mrr", metrics.get("mrr_mean", None))
                if mrr is not None:
                    baselines.setdefault(bl_name, []).append((ds_name, float(mrr)))

        for bl_name, ds_mrrs in baselines.items():
            if len(ds_mrrs) >= 2:
                values = [v for _, v in ds_mrrs]
                if len(set(f"{v:.8f}" for v in values)) == 1:
                    self._error(
                        f"Baseline '{bl_name}' has IDENTICAL MRR={values[0]:.8f} across "
                        f"all {len(values)} datasets — copy-paste detected!"
                    )
                elif np.std(values) < 1e-6:
                    self._warn(
                        f"Baseline '{bl_name}' MRR variance={np.std(values):.2e} across "
                        f"datasets is suspiciously low"
                    )

    def check_precision_recall_consistency(self, precision: Dict[int, float],
                                           recall: Dict[int, float], context: str):
        """P@k should decrease as k increases. R@k should increase."""
        for k1, k2 in zip([1, 3, 5, 10], [3, 5, 10, 20]):
            p1 = precision.get(k1, 0)
            p2 = precision.get(k2, 0)
            if p2 > p1 + 0.05:  # allow small tolerance
                self._warn(
                    f"{context}: P@{k2}={p2:.4f} > P@{k1}={p1:.4f} — "
                    "precision should decrease with k"
                )
            r1 = recall.get(k1, 0)
            r2 = recall.get(k2, 0)
            if r2 < r1 - 0.05:
                self._warn(
                    f"{context}: R@{k2}={r2:.4f} < R@{k1}={r1:.4f} — "
                    "recall should increase with k"
                )

    # ─────────────────────────────────────────────────────────
    # Medical imaging checks
    # ─────────────────────────────────────────────────────────
    def check_medical_results(self, results: Dict, dataset_name: str = ""):
        """Check a dict of classification metrics."""
        ctx = dataset_name or "medical"
        self._check_no_nans(results, ctx)

        # Perfect accuracy check
        for metric in ["accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "mcc", "kappa"]:
            if metric in results:
                v = results[metric]
                mean_v = v.get("mean", v) if isinstance(v, dict) else v
                if isinstance(mean_v, (int, float)):
                    self._check_not_perfect(float(mean_v), f"{ctx}.{metric}", MAX_REALISTIC_ACCURACY)

        # Confidence interval width check (zero-width CI = suspicious)
        for metric in ["accuracy", "macro_f1"]:
            ci_key = f"{metric}_ci95"
            if ci_key in results:
                ci = results[ci_key]
                if isinstance(ci, (list, tuple)) and len(ci) == 2:
                    width = float(ci[1]) - float(ci[0])
                    if width < 1e-6:
                        self._error(
                            f"{ctx}.{ci_key}=[{ci[0]}, {ci[1]}] has zero width — "
                            "cannot occur in real experiments"
                        )
        # Standard deviation checks
        for k, v in results.items():
            if "_std" in k and isinstance(v, (int, float)):
                self._check_machine_epsilon(float(v), f"{ctx}.{k}")

    def check_confusion_matrix(self, cm: List[List[int]], accuracy: float,
                               dataset_name: str = ""):
        """Verify that confusion matrix is consistent with reported accuracy."""
        ctx = dataset_name or "cm_check"
        cm_array = np.array(cm)

        total = int(cm_array.sum())
        if total == 0:
            self._error(f"{ctx}: confusion matrix sum=0")
            return

        correct = int(np.diag(cm_array).sum())
        computed_acc = correct / total

        if abs(computed_acc - accuracy) > 0.005:
            self._error(
                f"{ctx}: confusion matrix gives accuracy={computed_acc:.4f} "
                f"but reported accuracy={accuracy:.4f} — INCONSISTENT"
            )

        # Check for all-one-class prediction
        for i, row in enumerate(cm_array):
            if row.sum() > 0 and row[i] == 0 and row.max() == row.sum():
                self._warn(
                    f"{ctx}: class {i} is predicted as 0 correct — "
                    "model may be predicting all-same-class"
                )

    def check_cross_dataset_identical(self, results_by_dataset: Dict[str, Dict],
                                      metric: str = "accuracy"):
        """Detect if results are identical across datasets (copy-paste)."""
        values = {}
        for ds_name, res in results_by_dataset.items():
            v = res.get(metric)
            if isinstance(v, dict):
                v = v.get("mean", None)
            if v is not None:
                values[ds_name] = float(v)

        unique_values = set(f"{v:.8f}" for v in values.values())
        if len(values) >= 2 and len(unique_values) == 1:
            self._error(
                f"Metric '{metric}' is IDENTICAL ({list(values.values())[0]:.8f}) "
                f"across datasets {list(values.keys())} — copy-paste detected!"
            )
        elif len(values) >= 2 and np.std(list(values.values())) < 1e-6:
            self._warn(
                f"Metric '{metric}' variance across datasets is suspiciously low: "
                f"std={np.std(list(values.values())):.2e}"
            )

    def check_seed_variance(self, per_seed_values: List[float], metric_name: str,
                            deterministic_ok: bool = False,
                            allow_identical: bool = False):
        """Results should vary across seeds, but identical values may occur for legitimate reasons.

        Args:
            deterministic_ok: Set True for inherently deterministic models (FAISS, BM25)
                               where identical results across seeds are expected and correct.
            allow_identical: If True, identical results across seeds trigger a WARNING
                             instead of an ERROR. Use this for models where seed variance
                             is not guaranteed or expected (e.g., embedding-based retrieval
                             where the encoder is deterministic).
        """
        if len(per_seed_values) < 2:
            return
        std = np.std(per_seed_values)
        if std < EPSILON:
            if deterministic_ok:
                logging.getLogger(__name__).info(
                    f"{metric_name}: identical across seeds (deterministic model — expected)"
                )
            elif allow_identical:
                self._warn(
                    f"{metric_name} is IDENTICAL across all seeds {per_seed_values} — "
                    "seeds may not be affecting model behavior, but this is allowed for this model type"
                )
            else:
                self._error(
                    f"{metric_name} is IDENTICAL across all seeds {per_seed_values} — "
                    "seeds are not being applied or results are fabricated"
                )
        elif std < 1e-6:
            self._warn(
                f"{metric_name} variance across seeds={std:.2e} is suspiciously low"
            )

    def check_data_leakage(self, train_ids: List[str], test_ids: List[str],
                           context: str = ""):
        """Check for train/test overlap."""
        overlap = set(train_ids) & set(test_ids)
        if overlap:
            self._error(
                f"{context}: {len(overlap)} IDs appear in BOTH train and test set — "
                "DATA LEAKAGE detected!"
            )

    def check_minimum_test_size(self, n_test: int, min_size: int = 100,
                                dataset_name: str = ""):
        """Test set should be large enough for reliable evaluation."""
        if n_test < min_size:
            self._warn(
                f"{dataset_name}: test set size={n_test} is very small "
                f"(recommended >= {min_size}). Results may be unreliable."
            )
        if n_test < 20:
            self._error(
                f"{dataset_name}: test set size={n_test} is critically small. "
                "Cannot draw meaningful conclusions."
            )

    # ─────────────────────────────────────────────────────────
    # Report
    # ─────────────────────────────────────────────────────────
    def passed(self) -> bool:
        return len(self.errors) == 0

    def report(self, output_path: Optional[str] = None) -> bool:
        """Print and optionally save the sanity report. Returns True if passed."""
        print(f"\n{'='*60}")
        print(f"SANITY CHECK REPORT: {self.paper_name}")
        print(f"{'='*60}")
        if self.errors:
            print(f"\n[FAILED] {len(self.errors)} ERROR(s):")
            for e in self.errors:
                print(f"  {e}")
        if self.warnings:
            print(f"\n[WARNINGS] {len(self.warnings)} warning(s):")
            for w in self.warnings:
                print(f"  {w}")
        if not self.errors and not self.warnings:
            print("  All checks passed. No issues found.")
        print(f"\nResult: {'PASSED' if self.passed() else 'FAILED'}\n")

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w") as f:
                f.write(f"SANITY CHECK REPORT: {self.paper_name}\n")
                f.write(f"Result: {'PASSED' if self.passed() else 'FAILED'}\n\n")
                for e in self.errors:
                    f.write(e + "\n")
                for w in self.warnings:
                    f.write(w + "\n")

        return self.passed()

    def assert_passed(self):
        """Raise SanityError if checks failed."""
        if not self.passed():
            raise SanityError(
                f"Sanity checks FAILED for {self.paper_name} with "
                f"{len(self.errors)} errors. Fix before saving results."
            )
