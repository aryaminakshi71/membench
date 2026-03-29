"""
Comprehensive evaluation metrics for memory retrieval systems.
Shared across all projects.
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
import time


def _unique_preserve_order(items: List[str], limit: Optional[int] = None) -> List[str]:
    unique_items = []
    seen = set()
    for item in items:
        item_str = str(item)
        if item_str in seen:
            continue
        seen.add(item_str)
        unique_items.append(item_str)
        if limit is not None and len(unique_items) >= limit:
            break
    return unique_items


def precision_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    """Calculate Precision@k."""
    if k == 0:
        return 0.0
    retrieved_k = _unique_preserve_order(retrieved, limit=k)
    relevant_set = set(relevant)
    if len(retrieved_k) == 0:
        return 0.0
    return len([r for r in retrieved_k if r in relevant_set]) / len(retrieved_k)


def recall_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    """Calculate Recall@k."""
    if len(relevant) == 0:
        return 0.0
    retrieved_k = _unique_preserve_order(retrieved, limit=k)
    relevant_set = set(relevant)
    return len([r for r in retrieved_k if r in relevant_set]) / len(relevant)


def mean_reciprocal_rank(retrieved: List[str], relevant: List[str]) -> float:
    """Calculate Mean Reciprocal Rank (MRR)."""
    if len(relevant) == 0:
        return 0.0
    relevant_set = set(relevant)
    for rank, item in enumerate(_unique_preserve_order(retrieved), start=1):
        if item in relevant_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: List[str], relevant: List[str], k: int, 
               relevance_scores: Optional[Dict[str, float]] = None) -> float:
    """Calculate Normalized Discounted Cumulative Gain@k."""
    if k == 0 or len(relevant) == 0:
        return 0.0
    retrieved_k = _unique_preserve_order(retrieved, limit=k)
    
    # Default relevance scores: 1 for relevant, 0 for non-relevant
    if relevance_scores is None:
        relevant_set = set(relevant)
        relevance_scores = {item: 1.0 if item in relevant_set else 0.0 
                          for item in retrieved_k}
    
    # Calculate DCG
    dcg = 0.0
    for i, item in enumerate(retrieved_k, start=1):
        rel = relevance_scores.get(item, 0.0)
        dcg += rel / np.log2(i + 1)
    
    # Calculate IDCG (ideal DCG)
    ideal_relevance = sorted([relevance_scores.get(r, 1.0) for r in relevant], 
                           reverse=True)[:k]
    idcg = sum(rel / np.log2(i + 2) for i, rel in enumerate(ideal_relevance))
    
    if idcg == 0:
        return 0.0
    return dcg / idcg


def mean_average_precision(retrieved: List[str], relevant: List[str]) -> float:
    """Calculate Mean Average Precision (MAP)."""
    if len(relevant) == 0:
        return 0.0
    relevant_set = set(relevant)
    retrieved_unique = _unique_preserve_order(retrieved)
    
    precision_scores = []
    num_relevant_found = 0
    
    for i, item in enumerate(retrieved_unique, start=1):
        if item in relevant_set:
            num_relevant_found += 1
            precision_scores.append(num_relevant_found / i)
    
    if len(precision_scores) == 0:
        return 0.0
    return np.mean(precision_scores)


def evaluate_retrieval_metrics(
    all_retrieved: List[List[str]],
    all_relevant: List[List[str]],
    k_values: List[int] = [1, 5, 10, 20, 50]
) -> Dict[str, float]:
    """
    Evaluate retrieval metrics across multiple queries.
    
    Args:
        all_retrieved: List of retrieved memory IDs for each query
        all_relevant: List of relevant memory IDs for each query
        k_values: List of k values to evaluate
        
    Returns:
        Dictionary of metric scores
    """
    results = {}
    
    # Precision@k
    for k in k_values:
        precisions = [precision_at_k(ret, rel, k) 
                     for ret, rel in zip(all_retrieved, all_relevant)]
        results[f"precision@{k}"] = float(np.clip(np.mean(precisions), 0.0, 1.0))
        results[f"precision@{k}_std"] = float(max(np.std(precisions), 0.0))
    
    # Recall@k
    for k in k_values:
        recalls = [recall_at_k(ret, rel, k) 
                  for ret, rel in zip(all_retrieved, all_relevant)]
        results[f"recall@{k}"] = float(np.clip(np.mean(recalls), 0.0, 1.0))
        results[f"recall@{k}_std"] = float(max(np.std(recalls), 0.0))
    
    # MRR
    mrrs = [mean_reciprocal_rank(ret, rel) 
           for ret, rel in zip(all_retrieved, all_relevant)]
    results["mrr"] = float(np.clip(np.mean(mrrs), 0.0, 1.0))
    results["mrr_std"] = float(max(np.std(mrrs), 0.0))
    
    # NDCG@k
    for k in k_values:
        ndcgs = [ndcg_at_k(ret, rel, k) 
                for ret, rel in zip(all_retrieved, all_relevant)]
        results[f"ndcg@{k}"] = float(np.clip(np.mean(ndcgs), 0.0, 1.0))
        results[f"ndcg@{k}_std"] = float(max(np.std(ndcgs), 0.0))
    
    # MAP
    maps = [mean_average_precision(ret, rel) 
           for ret, rel in zip(all_retrieved, all_relevant)]
    results["map"] = float(np.clip(np.mean(maps), 0.0, 1.0))
    results["map_std"] = float(max(np.std(maps), 0.0))
    
    return results


def evaluate_latency(retrieval_times: List[float]) -> Dict[str, float]:
    """Evaluate latency metrics."""
    return {
        "mean_latency_ms": np.mean(retrieval_times) * 1000,
        "median_latency_ms": np.median(retrieval_times) * 1000,
        "p95_latency_ms": np.percentile(retrieval_times, 95) * 1000,
        "p99_latency_ms": np.percentile(retrieval_times, 99) * 1000,
        "std_latency_ms": np.std(retrieval_times) * 1000,
        "queries_per_second": 1.0 / np.mean(retrieval_times) if np.mean(retrieval_times) > 0 else 0.0
    }


def statistical_significance_test(
    scores_a: List[float],
    scores_b: List[float],
    test_type: str = "t-test"
) -> Dict[str, float]:
    """
    Perform statistical significance testing.
    
    Args:
        scores_a: Scores from method A
        scores_b: Scores from method B
        test_type: Type of test ('t-test' or 'wilcoxon')
        
    Returns:
        Dictionary with test results
    """
    from scipy import stats
    
    if test_type == "t-test":
        t_stat, p_value = stats.ttest_rel(scores_a, scores_b)
        return {
            "test_type": "paired_t_test",
            "t_statistic": float(t_stat),
            "p_value": float(p_value),
            "significant": p_value < 0.05,
            "mean_diff": float(np.mean(scores_a) - np.mean(scores_b))
        }
    elif test_type == "wilcoxon":
        stat, p_value = stats.wilcoxon(scores_a, scores_b)
        return {
            "test_type": "wilcoxon_signed_rank",
            "statistic": float(stat),
            "p_value": float(p_value),
            "significant": p_value < 0.05,
            "median_diff": float(np.median(scores_a) - np.median(scores_b))
        }
    else:
        raise ValueError(f"Unknown test type: {test_type}")
