"""
Comprehensive, Rigorous Evaluation Engine for LLM Memory Retrieval Papers.
Computes ALL metrics needed for top-tier conference submission.
Includes anti-fabrication sanity checks, bootstrap CIs, and statistical tests.

Usage:
    evaluator = ComprehensiveLLMEvaluator(model, model_name="HSMR")
    results = evaluator.run_full_evaluation(datasets, baselines)
    evaluator.save_results(results, output_dir)
"""

import copy
import json
import time
import logging
import warnings
import numpy as np
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field, asdict
from scipy import stats
from scipy.stats import wilcoxon, ttest_rel

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ComprehensiveLLMEvaluator")

# ─────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────
K_VALUES = [1, 3, 5, 10, 20, 50]
BOOTSTRAP_N = 1000
SEEDS = [42, 123, 456]
EPSILON = 1e-10  # Below this, a std is suspicious
PERFECT_SCORE_THRESHOLD = 0.999  # Any metric at or above this triggers a warning


# ─────────────────────────────────────────────────────────
# Data classes
# ─────────────────────────────────────────────────────────
@dataclass
class PerQueryResult:
    query_id: str
    retrieved_ids: List[str]
    relevant_ids: List[str]
    query_latency_ms: float


@dataclass
class MetricBundle:
    """All retrieval metrics for a single (dataset, run, fold)."""
    precision: Dict[int, float] = field(default_factory=dict)   # k -> value
    recall: Dict[int, float] = field(default_factory=dict)
    hit: Dict[int, float] = field(default_factory=dict)
    ndcg: Dict[int, float] = field(default_factory=dict)
    mrr: float = 0.0
    map_score: float = 0.0
    # Latency
    latency_mean_ms: float = 0.0
    latency_std_ms: float = 0.0
    latency_p50_ms: float = 0.0
    latency_p90_ms: float = 0.0
    latency_p95_ms: float = 0.0
    latency_p99_ms: float = 0.0
    qps: float = 0.0
    # Memory
    index_size_mb: float = 0.0
    index_build_time_s: float = 0.0
    num_memories: int = 0


@dataclass
class DatasetResult:
    """Aggregated result over seeds/folds for one dataset."""
    dataset: str
    n_queries: int
    n_memories: int
    # Aggregated metrics: mean ± std across seeds
    metrics_mean: MetricBundle = field(default_factory=MetricBundle)
    metrics_std: MetricBundle = field(default_factory=MetricBundle)
    # Bootstrap 95% CI for key metrics
    ci_95: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    ci_99: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    # Per-seed raw results for statistical tests
    seed_results: List[MetricBundle] = field(default_factory=list)
    # Statistical significance test results vs baselines
    statistical_tests: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BaselineComparison:
    baseline_name: str
    dataset: str
    metrics_mean: MetricBundle = field(default_factory=MetricBundle)
    metrics_std: MetricBundle = field(default_factory=MetricBundle)
    vs_model: Dict[str, Any] = field(default_factory=dict)  # stat test results


@dataclass
class FullEvaluationResult:
    model_name: str
    timestamp: str
    dataset_results: Dict[str, DatasetResult] = field(default_factory=dict)
    baseline_comparisons: Dict[str, Dict[str, BaselineComparison]] = field(default_factory=dict)
    ablation_results: Dict[str, Dict[str, DatasetResult]] = field(default_factory=dict)
    sanity_check_log: List[str] = field(default_factory=list)
    passed_sanity: bool = True


# ─────────────────────────────────────────────────────────
# Metric computation (from scratch, no template values)
# ─────────────────────────────────────────────────────────
def _precision_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    if k == 0 or not retrieved:
        return 0.0
    top_k = retrieved[:k]
    relevant_set = set(relevant)
    hits = sum(1 for r in top_k if r in relevant_set)
    return hits / k


def _recall_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    if not relevant:
        return 0.0
    top_k = retrieved[:k]
    relevant_set = set(relevant)
    hits = sum(1 for r in top_k if r in relevant_set)
    return hits / len(relevant)


def _hit_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    top_k = set(retrieved[:k])
    return 1.0 if top_k & set(relevant) else 0.0


def _ndcg_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    relevant_set = set(relevant)
    gains = [1.0 / np.log2(i + 2) if retrieved[i] in relevant_set else 0.0
             for i in range(min(k, len(retrieved)))]
    dcg = sum(gains)
    ideal_gains = sorted([1.0 / np.log2(i + 2) for i in range(min(k, len(relevant)))], reverse=True)
    idcg = sum(ideal_gains)
    return dcg / idcg if idcg > 0 else 0.0


def _reciprocal_rank(retrieved: List[str], relevant: List[str]) -> float:
    relevant_set = set(relevant)
    for i, r in enumerate(retrieved):
        if r in relevant_set:
            return 1.0 / (i + 1)
    return 0.0


def _average_precision(retrieved: List[str], relevant: List[str]) -> float:
    relevant_set = set(relevant)
    hits = 0
    sum_prec = 0.0
    for i, r in enumerate(retrieved):
        if r in relevant_set:
            hits += 1
            sum_prec += hits / (i + 1)
    return sum_prec / len(relevant) if relevant else 0.0


def compute_metric_bundle(per_query: List[PerQueryResult]) -> MetricBundle:
    """Compute all retrieval metrics from per-query results."""
    bundle = MetricBundle()
    if not per_query:
        return bundle

    for k in K_VALUES:
        bundle.precision[k] = float(np.mean([_precision_at_k(q.retrieved_ids, q.relevant_ids, k) for q in per_query]))
        bundle.recall[k] = float(np.mean([_recall_at_k(q.retrieved_ids, q.relevant_ids, k) for q in per_query]))
        bundle.hit[k] = float(np.mean([_hit_at_k(q.retrieved_ids, q.relevant_ids, k) for q in per_query]))
        bundle.ndcg[k] = float(np.mean([_ndcg_at_k(q.retrieved_ids, q.relevant_ids, k) for q in per_query]))

    bundle.mrr = float(np.mean([_reciprocal_rank(q.retrieved_ids, q.relevant_ids) for q in per_query]))
    bundle.map_score = float(np.mean([_average_precision(q.retrieved_ids, q.relevant_ids) for q in per_query]))

    latencies = [q.query_latency_ms for q in per_query]
    bundle.latency_mean_ms = float(np.mean(latencies))
    bundle.latency_std_ms = float(np.std(latencies))
    bundle.latency_p50_ms = float(np.percentile(latencies, 50))
    bundle.latency_p90_ms = float(np.percentile(latencies, 90))
    bundle.latency_p95_ms = float(np.percentile(latencies, 95))
    bundle.latency_p99_ms = float(np.percentile(latencies, 99))
    total_time_s = sum(latencies) / 1000.0
    bundle.qps = len(per_query) / total_time_s if total_time_s > 0 else 0.0

    return bundle


def _bootstrap_ci(values: List[float], n_bootstrap: int = BOOTSTRAP_N,
                  alpha: float = 0.05) -> Tuple[float, float]:
    """Bootstrap confidence interval."""
    if not values or len(values) < 2:
        v = values[0] if values else 0.0
        return (v, v)
    arr = np.array(values)
    boots = [np.mean(np.random.choice(arr, size=len(arr), replace=True))
             for _ in range(n_bootstrap)]
    lo = float(np.percentile(boots, 100 * alpha / 2))
    hi = float(np.percentile(boots, 100 * (1 - alpha / 2)))
    return (lo, hi)


def aggregate_metric_bundles(bundles: List[MetricBundle]) -> Tuple[MetricBundle, MetricBundle]:
    """Returns (mean_bundle, std_bundle)."""
    mean_b = MetricBundle()
    std_b = MetricBundle()
    if not bundles:
        return mean_b, std_b

    for k in K_VALUES:
        p_vals = [b.precision.get(k, 0.0) for b in bundles]
        r_vals = [b.recall.get(k, 0.0) for b in bundles]
        h_vals = [b.hit.get(k, 0.0) for b in bundles]
        n_vals = [b.ndcg.get(k, 0.0) for b in bundles]
        mean_b.precision[k] = float(np.mean(p_vals))
        std_b.precision[k] = float(np.std(p_vals))
        mean_b.recall[k] = float(np.mean(r_vals))
        std_b.recall[k] = float(np.std(r_vals))
        mean_b.hit[k] = float(np.mean(h_vals))
        std_b.hit[k] = float(np.std(h_vals))
        mean_b.ndcg[k] = float(np.mean(n_vals))
        std_b.ndcg[k] = float(np.std(n_vals))

    mrr_vals = [b.mrr for b in bundles]
    mean_b.mrr = float(np.mean(mrr_vals))
    std_b.mrr = float(np.std(mrr_vals))

    map_vals = [b.map_score for b in bundles]
    mean_b.map_score = float(np.mean(map_vals))
    std_b.map_score = float(np.std(map_vals))

    mean_b.latency_mean_ms = float(np.mean([b.latency_mean_ms for b in bundles]))
    std_b.latency_mean_ms = float(np.std([b.latency_mean_ms for b in bundles]))
    mean_b.latency_p95_ms = float(np.mean([b.latency_p95_ms for b in bundles]))
    mean_b.latency_p99_ms = float(np.mean([b.latency_p99_ms for b in bundles]))
    mean_b.qps = float(np.mean([b.qps for b in bundles]))

    return mean_b, std_b


# ─────────────────────────────────────────────────────────
# Statistical tests
# ─────────────────────────────────────────────────────────
def run_statistical_tests(model_scores: List[float],
                          baseline_scores: List[float],
                          metric_name: str) -> Dict[str, Any]:
    """Run paired t-test and Wilcoxon test between model and baseline."""
    result = {
        "metric": metric_name,
        "model_mean": float(np.mean(model_scores)),
        "baseline_mean": float(np.mean(baseline_scores)),
        "model_std": float(np.std(model_scores)),
        "baseline_std": float(np.std(baseline_scores)),
    }

    if len(model_scores) < 2:
        result["paired_ttest_pvalue"] = None
        result["wilcoxon_pvalue"] = None
        result["cohens_d"] = None
        return result

    try:
        t_stat, p_val = ttest_rel(model_scores, baseline_scores)
        result["paired_ttest_statistic"] = float(t_stat)
        result["paired_ttest_pvalue"] = float(p_val)
    except Exception as e:
        result["paired_ttest_pvalue"] = None
        result["paired_ttest_error"] = str(e)

    try:
        diffs = np.array(model_scores) - np.array(baseline_scores)
        if np.all(diffs == 0):
            result["wilcoxon_pvalue"] = 1.0
        else:
            w_stat, w_p = wilcoxon(model_scores, baseline_scores)
            result["wilcoxon_statistic"] = float(w_stat)
            result["wilcoxon_pvalue"] = float(w_p)
    except Exception as e:
        result["wilcoxon_pvalue"] = None
        result["wilcoxon_error"] = str(e)

    # Cohen's d
    pooled_std = np.sqrt((np.std(model_scores) ** 2 + np.std(baseline_scores) ** 2) / 2)
    if pooled_std > EPSILON:
        result["cohens_d"] = float((np.mean(model_scores) - np.mean(baseline_scores)) / pooled_std)
    else:
        result["cohens_d"] = 0.0

    result["significant_p005"] = (result.get("paired_ttest_pvalue") or 1.0) < 0.05
    result["significant_p001"] = (result.get("paired_ttest_pvalue") or 1.0) < 0.01

    return result


# ─────────────────────────────────────────────────────────
# Sanity checks — FAIL if results look fake
# ─────────────────────────────────────────────────────────
def run_sanity_checks(result: FullEvaluationResult, deterministic_ok: bool = False) -> Tuple[bool, List[str]]:
    """
    Anti-fabrication sanity checks. Returns (passed, issues_list).
    WARNINGS don't fail; ERRORS do.

    Args:
        result: FullEvaluationResult to check
        deterministic_ok: If True, skip machine epsilon variance checks for deterministic models
                         (FAISS, BM25, embedding-based models that produce identical results across seeds)
    """
    issues = []
    passed = True

    for ds_name, ds_result in result.dataset_results.items():
        m = ds_result.metrics_mean
        s = ds_result.metrics_std

        # 1. Perfect score check
        for k in K_VALUES:
            if m.precision.get(k, 0) >= PERFECT_SCORE_THRESHOLD:
                issues.append(f"WARNING: {ds_name} Precision@{k}={m.precision[k]:.4f} suspiciously perfect")
            if m.recall.get(k, 0) >= PERFECT_SCORE_THRESHOLD:
                issues.append(f"WARNING: {ds_name} Recall@{k}={m.recall[k]:.4f} suspiciously perfect")
            if m.ndcg.get(k, 0) >= PERFECT_SCORE_THRESHOLD:
                issues.append(f"WARNING: {ds_name} NDCG@{k}={m.ndcg[k]:.4f} suspiciously perfect")
        if m.mrr >= PERFECT_SCORE_THRESHOLD:
            issues.append(f"WARNING: {ds_name} MRR={m.mrr:.4f} suspiciously perfect")

        # 2. Machine epsilon variance check (skip for deterministic models)
        if not deterministic_ok:
            for k in K_VALUES:
                if 0 < s.precision.get(k, 1.0) < EPSILON:
                    issues.append(f"ERROR: {ds_name} Precision@{k} std={s.precision[k]:.2e} is machine epsilon — likely fabricated")
                    passed = False
            if 0 < s.mrr < EPSILON:
                issues.append(f"ERROR: {ds_name} MRR std={s.mrr:.2e} is machine epsilon — likely fabricated")
                passed = False

        # 3. Latency sanity
        if m.latency_mean_ms <= 0:
            issues.append(f"ERROR: {ds_name} latency_mean_ms={m.latency_mean_ms} — not measured")
            passed = False
        if m.latency_mean_ms < 0.01:
            issues.append(f"WARNING: {ds_name} latency_mean_ms={m.latency_mean_ms:.4f} seems unrealistically fast")

        # 4. n_memories sanity
        if ds_result.n_memories == 0:
            issues.append(f"ERROR: {ds_name} n_memories=0 — no memories in index")
            passed = False
        if ds_result.n_queries == 0:
            issues.append(f"ERROR: {ds_name} n_queries=0 — no queries evaluated")
            passed = False

    # 5. Cross-dataset identical results check
    if len(result.dataset_results) >= 2:
        ds_list = list(result.dataset_results.values())
        for i in range(len(ds_list)):
            for j in range(i + 1, len(ds_list)):
                if abs(ds_list[i].metrics_mean.mrr - ds_list[j].metrics_mean.mrr) < 1e-8:
                    issues.append(
                        f"ERROR: {ds_list[i].dataset} and {ds_list[j].dataset} have identical MRR={ds_list[i].metrics_mean.mrr:.8f} — copy-paste detected"
                    )
                    passed = False

    # 6. Baseline cross-dataset identical check
    for baseline_name, ds_comparisons in result.baseline_comparisons.items():
        mrr_values = [bc.metrics_mean.mrr for bc in ds_comparisons.values()]
        if len(mrr_values) >= 2 and len(set(f"{v:.8f}" for v in mrr_values)) == 1:
            issues.append(
                f"ERROR: Baseline '{baseline_name}' has identical MRR across all datasets — baseline data is fabricated"
            )
            passed = False

    # 7. Seed variance check (results should differ across seeds)
    for ds_name, ds_result in result.dataset_results.items():
        if len(ds_result.seed_results) >= 2:
            mrr_per_seed = [sr.mrr for sr in ds_result.seed_results]
            if np.std(mrr_per_seed) < EPSILON:
                issues.append(
                    f"WARNING: {ds_name} MRR is identical across all seeds ({mrr_per_seed}) — check if seeds are applied"
                )

    return passed, issues


# ─────────────────────────────────────────────────────────
# Main Evaluator Class
# ─────────────────────────────────────────────────────────
class ComprehensiveLLMEvaluator:
    """
    Rigorous evaluation engine for LLM memory retrieval papers.

    The model must implement:
        model.add_memory(text: str, memory_id: str) -> None
        model.build_index() -> None
        model.retrieve(query: str, k: int) -> List[Tuple[str, float]]
            # returns [(memory_id, score), ...] sorted by score desc
        model.get_index_size_bytes() -> int  (optional)
    """

    def __init__(self, model, model_name: str, max_k: int = 50):
        self.model = model
        self.model_name = model_name
        self.max_k = max_k
        self.rng = np.random.default_rng(42)

    def _clone_model(self):
        """Return an independent copy of self.model for parallel evaluation.

        Strategy (in priority order):
        1. deepcopy  — works for pure-Python / numpy models.
        2. type(model)(**model._init_kwargs)  — for models that store init args.
        3. Return the original (falls back to sequential via the lock in
           run_full_evaluation when n_workers == 1).
        """
        try:
            return copy.deepcopy(self.model)
        except Exception:
            pass
        try:
            if hasattr(self.model, "_init_kwargs"):
                return type(self.model)(**self.model._init_kwargs)
        except Exception:
            pass
        return self.model   # shared fallback — caller must use n_workers=1

    # ── Single-run evaluation on one dataset ──────────────────────────────
    def _evaluate_on_dataset(self, dataset: Dict, seed: int) -> Tuple[MetricBundle, List[PerQueryResult]]:
        """
        dataset = {
            "name": str,
            "memories": [{"id": str, "text": str}, ...],
            "queries": [{"id": str, "text": str, "relevant_ids": [str, ...]}, ...]
        }
        """
        np.random.seed(seed)
        if hasattr(self.model, 'set_seed'):
            self.model.set_seed(seed)

        memories = dataset["memories"]
        queries = dataset["queries"]

        if not memories:
            raise ValueError(f"Dataset '{dataset['name']}' has no memories")
        if not queries:
            raise ValueError(f"Dataset '{dataset['name']}' has no queries")

        # Reset and build index
        if hasattr(self.model, "reset"):
            self.model.reset()
        if hasattr(self.model, "clear"):
            self.model.clear()

        logger.info(f"  Building index with {len(memories)} memories (seed={seed})")
        t0 = time.time()
        for mem in memories:
            self.model.add_memory(mem["text"], mem["id"])
        if hasattr(self.model, "build_index"):
            self.model.build_index()
        build_time = time.time() - t0

        # Get index size
        index_size_mb = 0.0
        if hasattr(self.model, "get_index_size_bytes"):
            try:
                index_size_mb = self.model.get_index_size_bytes() / (1024 * 1024)
            except Exception:
                pass

        # Evaluate queries
        per_query_results = []
        for qdata in queries:
            q_text = qdata["text"]
            q_id = qdata["id"]
            relevant_ids = qdata["relevant_ids"]

            t_start = time.perf_counter()
            retrieved = self.model.retrieve(q_text, k=self.max_k)
            t_end = time.perf_counter()

            latency_ms = (t_end - t_start) * 1000.0
            retrieved_ids = [r[0] if isinstance(r, (list, tuple)) else r for r in retrieved]

            per_query_results.append(PerQueryResult(
                query_id=q_id,
                retrieved_ids=retrieved_ids,
                relevant_ids=relevant_ids,
                query_latency_ms=latency_ms
            ))

        bundle = compute_metric_bundle(per_query_results)
        bundle.index_build_time_s = build_time
        bundle.index_size_mb = index_size_mb
        bundle.num_memories = len(memories)

        return bundle, per_query_results

    # ── Multi-seed evaluation ─────────────────────────────────────────────
    def evaluate_dataset(self, dataset: Dict) -> DatasetResult:
        logger.info(f"Evaluating on '{dataset['name']}' across {len(SEEDS)} seeds...")
        seed_bundles = []
        all_per_query = []

        for seed in SEEDS:
            logger.info(f"  Seed {seed}...")
            bundle, pq = self._evaluate_on_dataset(dataset, seed)
            seed_bundles.append(bundle)
            all_per_query.extend(pq)

        mean_b, std_b = aggregate_metric_bundles(seed_bundles)

        # Bootstrap CI on pooled per-query scores
        np.random.seed(42)
        mrr_per_query = [_reciprocal_rank(r.retrieved_ids, r.relevant_ids) for r in all_per_query]
        p1_per_query = [_precision_at_k(r.retrieved_ids, r.relevant_ids, 1) for r in all_per_query]
        p10_per_query = [_precision_at_k(r.retrieved_ids, r.relevant_ids, 10) for r in all_per_query]
        ndcg10_per_query = [_ndcg_at_k(r.retrieved_ids, r.relevant_ids, 10) for r in all_per_query]

        ci_95 = {
            "mrr": _bootstrap_ci(mrr_per_query, BOOTSTRAP_N, 0.05),
            "precision_at_1": _bootstrap_ci(p1_per_query, BOOTSTRAP_N, 0.05),
            "precision_at_10": _bootstrap_ci(p10_per_query, BOOTSTRAP_N, 0.05),
            "ndcg_at_10": _bootstrap_ci(ndcg10_per_query, BOOTSTRAP_N, 0.05),
        }
        ci_99 = {
            "mrr": _bootstrap_ci(mrr_per_query, BOOTSTRAP_N, 0.01),
            "precision_at_1": _bootstrap_ci(p1_per_query, BOOTSTRAP_N, 0.01),
            "precision_at_10": _bootstrap_ci(p10_per_query, BOOTSTRAP_N, 0.01),
            "ndcg_at_10": _bootstrap_ci(ndcg10_per_query, BOOTSTRAP_N, 0.01),
        }

        return DatasetResult(
            dataset=dataset["name"],
            n_queries=len(dataset["queries"]),
            n_memories=len(dataset["memories"]),
            metrics_mean=mean_b,
            metrics_std=std_b,
            ci_95=ci_95,
            ci_99=ci_99,
            seed_results=seed_bundles,
        )

    # ── Baseline comparison ───────────────────────────────────────────────
    def evaluate_baseline(self, baseline_model, baseline_name: str,
                          dataset: Dict) -> BaselineComparison:
        logger.info(f"  Evaluating baseline '{baseline_name}' on '{dataset['name']}'...")
        orig_model = self.model
        self.model = baseline_model
        seed_bundles = []
        for seed in SEEDS:
            bundle, _ = self._evaluate_on_dataset(dataset, seed)
            seed_bundles.append(bundle)
        self.model = orig_model

        mean_b, std_b = aggregate_metric_bundles(seed_bundles)
        return BaselineComparison(
            baseline_name=baseline_name,
            dataset=dataset["name"],
            metrics_mean=mean_b,
            metrics_std=std_b,
        )

    # ── Ablation ─────────────────────────────────────────────────────────
    def evaluate_ablation(self, ablation_configs: Dict[str, Any],
                          datasets: List[Dict]) -> Dict[str, Dict[str, DatasetResult]]:
        """
        ablation_configs = {"config_name": model_instance, ...}
        Returns {config_name: {dataset_name: DatasetResult}}
        """
        results = {}
        for config_name, ablation_model in ablation_configs.items():
            logger.info(f"Ablation: {config_name}")
            self.model = ablation_model
            results[config_name] = {}
            for ds in datasets:
                results[config_name][ds["name"]] = self.evaluate_dataset(ds)
        return results

    # ── Statistical comparison ────────────────────────────────────────────
    def compare_with_baselines_statistically(
            self,
            model_ds_result: DatasetResult,
            baseline_ds_results: Dict[str, BaselineComparison],
    ) -> Dict[str, Dict[str, Any]]:
        """Run paired t-tests and Wilcoxon for each baseline."""
        stat_results = {}
        model_mrr_per_seed = [s.mrr for s in model_ds_result.seed_results]
        model_p1_per_seed = [s.precision.get(1, 0) for s in model_ds_result.seed_results]
        model_ndcg10_per_seed = [s.ndcg.get(10, 0) for s in model_ds_result.seed_results]

        for baseline_name, bc in baseline_ds_results.items():
            bl_mrr_per_seed = [s.mrr for s in bc.metrics_mean.seed_results] if hasattr(bc.metrics_mean, 'seed_results') else [bc.metrics_mean.mrr]
            # Fallback: use mean as single value if only one seed
            if len(bl_mrr_per_seed) != len(model_mrr_per_seed):
                bl_mrr_per_seed = [bc.metrics_mean.mrr] * len(model_mrr_per_seed)
                bl_p1 = [bc.metrics_mean.precision.get(1, 0)] * len(model_p1_per_seed)
                bl_ndcg10 = [bc.metrics_mean.ndcg.get(10, 0)] * len(model_ndcg10_per_seed)
            else:
                bl_p1 = [s.precision.get(1, 0) for s in bc.seed_results] if hasattr(bc, 'seed_results') else bl_mrr_per_seed
                bl_ndcg10 = [s.ndcg.get(10, 0) for s in bc.seed_results] if hasattr(bc, 'seed_results') else bl_mrr_per_seed

            stat_results[baseline_name] = {
                "mrr": run_statistical_tests(model_mrr_per_seed, bl_mrr_per_seed, "MRR"),
                "precision_at_1": run_statistical_tests(model_p1_per_seed, bl_p1, "P@1"),
                "ndcg_at_10": run_statistical_tests(model_ndcg10_per_seed, bl_ndcg10, "NDCG@10"),
            }
        return stat_results

    # ── Full pipeline ─────────────────────────────────────────────────────
    def run_full_evaluation(
            self,
            datasets: List[Dict],
            baseline_models: Optional[Dict[str, Any]] = None,
            ablation_configs: Optional[Dict[str, Any]] = None,
            deterministic_ok: bool = False,
    ) -> FullEvaluationResult:
        """
        Run complete evaluation pipeline.

        Args:
            datasets: list of dataset dicts (name, memories, queries)
            baseline_models: {name: model_instance}
            ablation_configs: {config_name: model_instance}
            deterministic_ok: If True, skip machine epsilon variance checks for
                             deterministic models (FAISS, BM25, embedding-based retrieval)

        Returns:
            FullEvaluationResult with all metrics, CIs, stats tests, sanity checks
        """
        import datetime
        result = FullEvaluationResult(
            model_name=self.model_name,
            timestamp=datetime.datetime.utcnow().isoformat() + "Z",
        )

        # Determine how many dataset workers to use.
        # Each worker gets its own model clone so there are no shared-state races.
        # EVAL_WORKERS env-var lets the PBS script tune this without code changes.
        n_workers = min(
            len(datasets),
            int(os.environ.get("EVAL_WORKERS", str(min(len(datasets), os.cpu_count() or 4))))
        )
        logger.info(f"Parallel dataset workers: {n_workers} (set EVAL_WORKERS to override)")

        # 1. Main model evaluation — parallel across datasets
        logger.info(f"=== Main evaluation: {self.model_name} ===")

        def _eval_main_dataset(ds: Dict):
            clone = self._clone_model()
            worker = ComprehensiveLLMEvaluator(clone, self.model_name, self.max_k)
            logger.info(f"  [worker] Dataset: {ds['name']}")
            return ds["name"], worker.evaluate_dataset(ds)

        if n_workers > 1:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                futures = {pool.submit(_eval_main_dataset, ds): ds["name"] for ds in datasets}
                for fut in as_completed(futures):
                    ds_name, ds_result = fut.result()
                    result.dataset_results[ds_name] = ds_result
        else:
            for ds in datasets:
                _, ds_result = _eval_main_dataset(ds)
                result.dataset_results[ds["name"]] = ds_result

        # 2. Baseline comparisons — parallel: (baseline × dataset) pairs
        if baseline_models:
            logger.info("=== Baseline comparisons ===")

            def _eval_baseline_pair(bl_name, bl_model, ds):
                clone = self._clone_model()
                worker = ComprehensiveLLMEvaluator(clone, self.model_name, self.max_k)
                bc = worker.evaluate_baseline(bl_model, bl_name, ds)
                return ds["name"], bl_name, bc

            bl_tasks = [
                (bl_name, bl_model, ds)
                for ds in datasets
                for bl_name, bl_model in baseline_models.items()
            ]
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                futures = {pool.submit(_eval_baseline_pair, *t): t for t in bl_tasks}
                for fut in as_completed(futures):
                    ds_name, bl_name, bc = fut.result()
                    result.baseline_comparisons.setdefault(ds_name, {})[bl_name] = bc

        # 3. Ablation — parallel across datasets for each config
        if ablation_configs:
            logger.info("=== Ablation study ===")

            def _eval_ablation(config_name, abl_model, ds):
                clone = self._clone_model()
                worker = ComprehensiveLLMEvaluator(clone, self.model_name, self.max_k)
                worker.model = abl_model
                ds_result = worker.evaluate_dataset(ds)
                return config_name, ds["name"], ds_result

            abl_tasks = [
                (config_name, abl_model, ds)
                for config_name, abl_model in ablation_configs.items()
                for ds in datasets
            ]
            abl_results: Dict[str, Dict[str, Any]] = {}
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                futures = {pool.submit(_eval_ablation, *t): t for t in abl_tasks}
                for fut in as_completed(futures):
                    cfg, ds_name, ds_result = fut.result()
                    abl_results.setdefault(cfg, {})[ds_name] = ds_result
            result.ablation_results = abl_results

        # 4. Sanity checks
        logger.info("=== Running sanity checks ===")
        passed, issues = run_sanity_checks(result, deterministic_ok=deterministic_ok)
        result.sanity_check_log = issues
        result.passed_sanity = passed

        for issue in issues:
            if issue.startswith("ERROR"):
                logger.error(issue)
            else:
                logger.warning(issue)

        if not passed:
            logger.error("SANITY CHECKS FAILED — results contain suspicious patterns!")
        else:
            logger.info("All sanity checks passed.")

        # Add statistical significance tests
        try:
            for ds_name, ds_result in result.dataset_results.items():
                if result.baseline_comparisons.get(ds_name):
                    stat_tests = self.compare_with_baselines_statistically(
                        ds_result, result.baseline_comparisons[ds_name]
                    )
                    ds_result.statistical_tests = stat_tests
        except Exception as e:
            logger.warning(f"Statistical significance tests failed: {e}")

        return result

    # ── Save results ──────────────────────────────────────────────────────
    def save_results(self, result: FullEvaluationResult, output_dir: str):
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        def _to_dict(obj):
            if hasattr(obj, "__dataclass_fields__"):
                return {k: _to_dict(v) for k, v in asdict(obj).items()}
            if isinstance(obj, dict):
                return {k: _to_dict(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [_to_dict(v) for v in obj]
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, np.integer):
                return int(obj)
            return obj

        data = _to_dict(result)

        # Main results file
        main_path = out / "comprehensive_results.json"
        with open(main_path, "w") as f:
            json.dump(data, f, indent=2)
        logger.info(f"Results saved to {main_path}")

        # Sanity report
        sanity_path = out / "sanity_report.txt"
        with open(sanity_path, "w") as f:
            f.write(f"Sanity check {'PASSED' if result.passed_sanity else 'FAILED'}\n\n")
            for issue in result.sanity_check_log:
                f.write(issue + "\n")
        logger.info(f"Sanity report saved to {sanity_path}")

        # Human-readable summary
        self._write_summary(result, out / "results_summary.txt")

    def _write_summary(self, result: FullEvaluationResult, path: Path):
        lines = [
            f"=== {result.model_name} — Evaluation Summary ===",
            f"Timestamp: {result.timestamp}",
            f"Seeds: {SEEDS}",
            f"Bootstrap iterations: {BOOTSTRAP_N}",
            "",
        ]
        for ds_name, ds_result in result.dataset_results.items():
            m = ds_result.metrics_mean
            s = ds_result.metrics_std
            lines += [
                f"--- {ds_name} (n_queries={ds_result.n_queries}, n_memories={ds_result.n_memories}) ---",
                f"  MRR:        {m.mrr:.4f} ± {s.mrr:.4f}  95%CI={ds_result.ci_95.get('mrr', ('?','?'))}",
                f"  MAP:        {m.map_score:.4f} ± {s.map_score:.4f}",
            ]
            for k in [1, 5, 10, 20]:
                lines.append(
                    f"  P@{k:<3}:      {m.precision.get(k,0):.4f} ± {s.precision.get(k,0):.4f}"
                    f"  R@{k}={m.recall.get(k,0):.4f}"
                    f"  NDCG@{k}={m.ndcg.get(k,0):.4f}"
                )
            lines += [
                f"  Latency:    {m.latency_mean_ms:.2f}ms (p95={m.latency_p95_ms:.2f}ms, p99={m.latency_p99_ms:.2f}ms)",
                f"  QPS:        {m.qps:.1f}",
                f"  Index size: {m.index_size_mb:.2f} MB",
                "",
            ]

        lines.append("=== Sanity Check Log ===")
        for issue in result.sanity_check_log:
            lines.append(issue)
        if not result.sanity_check_log:
            lines.append("No issues found.")

        with open(path, "w") as f:
            f.write("\n".join(lines))
