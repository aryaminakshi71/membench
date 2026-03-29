"""
Cross-validation framework for memory retrieval experiments.
Supports k-fold, stratified, and time-series cross-validation.
"""

import numpy as np
from typing import List, Dict, Tuple, Optional, Callable, Any
from sklearn.model_selection import KFold, StratifiedKFold, TimeSeriesSplit
from collections import defaultdict
import json
from pathlib import Path


def k_fold_cross_validation(
    queries: List[str],
    ground_truth: List[List[str]],
    model_factory: Callable,
    k: int = 5,
    random_state: int = 42,
    shuffle: bool = True
) -> Dict[str, Any]:
    """
    Perform k-fold cross-validation.
    
    Args:
        queries: List of query strings
        ground_truth: List of relevant memory IDs for each query
        model_factory: Function that creates a new model instance
        k: Number of folds
        random_state: Random seed for reproducibility
        shuffle: Whether to shuffle data before splitting
        
    Returns:
        Dictionary with cross-validation results
    """
    kf = KFold(n_splits=k, shuffle=shuffle, random_state=random_state)
    
    fold_results = []
    all_metrics = defaultdict(list)
    
    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(queries)):
        print(f"Fold {fold_idx + 1}/{k}")
        
        # Split data
        train_queries = [queries[i] for i in train_idx]
        train_ground_truth = [ground_truth[i] for i in train_idx]
        test_queries = [queries[i] for i in test_idx]
        test_ground_truth = [ground_truth[i] for i in test_idx]
        
        # Create fresh model for this fold
        model = model_factory()
        
        # Train model (if applicable)
        if hasattr(model, 'train'):
            model.train(train_queries, train_ground_truth)
        
        # Evaluate on test set
        fold_metrics = evaluate_fold(model, test_queries, test_ground_truth)
        fold_metrics['fold'] = fold_idx + 1
        fold_results.append(fold_metrics)
        
        # Aggregate metrics
        for metric, value in fold_metrics.items():
            if isinstance(value, (int, float)) and metric != 'fold':
                all_metrics[metric].append(value)
    
    # Calculate statistics across folds
    cv_statistics = {}
    for metric, values in all_metrics.items():
        cv_statistics[f"{metric}_mean"] = np.mean(values)
        cv_statistics[f"{metric}_std"] = np.std(values)
        cv_statistics[f"{metric}_min"] = np.min(values)
        cv_statistics[f"{metric}_max"] = np.max(values)
        # 95% confidence interval
        cv_statistics[f"{metric}_ci_lower"] = np.percentile(values, 2.5)
        cv_statistics[f"{metric}_ci_upper"] = np.percentile(values, 97.5)
    
    return {
        "k_folds": k,
        "fold_results": fold_results,
        "cv_statistics": cv_statistics,
        "summary": {
            "mean_metrics": {k.replace("_mean", ""): v 
                           for k, v in cv_statistics.items() if k.endswith("_mean")},
            "std_metrics": {k.replace("_std", ""): v 
                          for k, v in cv_statistics.items() if k.endswith("_std")},
            "ci_95": {k.replace("_ci_lower", ""): 
                     (cv_statistics[k.replace("_ci_lower", "_ci_lower")],
                      cv_statistics[k.replace("_ci_lower", "_ci_upper")])
                     for k in cv_statistics.keys() if k.endswith("_ci_lower")}
        }
    }


def stratified_k_fold_cross_validation(
    queries: List[str],
    ground_truth: List[List[str]],
    query_labels: List[str],  # Labels for stratification (e.g., dataset source)
    model_factory: Callable,
    k: int = 5,
    random_state: int = 42
) -> Dict[str, Any]:
    """
    Perform stratified k-fold cross-validation.
    Ensures each fold has similar distribution of query labels.
    
    Args:
        queries: List of query strings
        ground_truth: List of relevant memory IDs for each query
        query_labels: Labels for stratification
        model_factory: Function that creates a new model instance
        k: Number of folds
        random_state: Random seed
        
    Returns:
        Dictionary with cross-validation results
    """
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=random_state)
    
    fold_results = []
    all_metrics = defaultdict(list)
    
    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(queries, query_labels)):
        print(f"Stratified Fold {fold_idx + 1}/{k}")
        
        # Split data
        train_queries = [queries[i] for i in train_idx]
        train_ground_truth = [ground_truth[i] for i in train_idx]
        test_queries = [queries[i] for i in test_idx]
        test_ground_truth = [ground_truth[i] for i in test_idx]
        
        # Create fresh model
        model = model_factory()
        
        # Train model
        if hasattr(model, 'train'):
            model.train(train_queries, train_ground_truth)
        
        # Evaluate
        fold_metrics = evaluate_fold(model, test_queries, test_ground_truth)
        fold_metrics['fold'] = fold_idx + 1
        fold_results.append(fold_metrics)
        
        # Aggregate
        for metric, value in fold_metrics.items():
            if isinstance(value, (int, float)) and metric != 'fold':
                all_metrics[metric].append(value)
    
    # Calculate statistics
    cv_statistics = {}
    for metric, values in all_metrics.items():
        cv_statistics[f"{metric}_mean"] = np.mean(values)
        cv_statistics[f"{metric}_std"] = np.std(values)
        cv_statistics[f"{metric}_ci_lower"] = np.percentile(values, 2.5)
        cv_statistics[f"{metric}_ci_upper"] = np.percentile(values, 97.5)
    
    return {
        "k_folds": k,
        "stratified": True,
        "fold_results": fold_results,
        "cv_statistics": cv_statistics
    }


def time_series_cross_validation(
    queries: List[str],
    ground_truth: List[List[str]],
    timestamps: List[float],  # Timestamps for temporal ordering
    model_factory: Callable,
    n_splits: int = 5
) -> Dict[str, Any]:
    """
    Perform time-series cross-validation.
    For temporal/continual learning projects.
    
    Args:
        queries: List of query strings
        ground_truth: List of relevant memory IDs
        timestamps: Timestamps for temporal ordering
        model_factory: Function that creates a new model instance
        n_splits: Number of splits
        
    Returns:
        Dictionary with cross-validation results
    """
    # Sort by timestamp
    sorted_indices = np.argsort(timestamps)
    sorted_queries = [queries[i] for i in sorted_indices]
    sorted_ground_truth = [ground_truth[i] for i in sorted_indices]
    
    tscv = TimeSeriesSplit(n_splits=n_splits)
    
    fold_results = []
    all_metrics = defaultdict(list)
    
    for fold_idx, (train_idx, test_idx) in enumerate(tscv.split(sorted_queries)):
        print(f"Time-Series Fold {fold_idx + 1}/{n_splits}")
        
        # Split data
        train_queries = [sorted_queries[i] for i in train_idx]
        train_ground_truth = [sorted_ground_truth[i] for i in train_idx]
        test_queries = [sorted_queries[i] for i in test_idx]
        test_ground_truth = [sorted_ground_truth[i] for i in test_idx]
        
        # Create fresh model
        model = model_factory()
        
        # Train model (continual learning)
        if hasattr(model, 'train'):
            model.train(train_queries, train_ground_truth)
        
        # Evaluate
        fold_metrics = evaluate_fold(model, test_queries, test_ground_truth)
        fold_metrics['fold'] = fold_idx + 1
        fold_results.append(fold_metrics)
        
        # Aggregate
        for metric, value in fold_metrics.items():
            if isinstance(value, (int, float)) and metric != 'fold':
                all_metrics[metric].append(value)
    
    # Calculate statistics
    cv_statistics = {}
    for metric, values in all_metrics.items():
        cv_statistics[f"{metric}_mean"] = np.mean(values)
        cv_statistics[f"{metric}_std"] = np.std(values)
        cv_statistics[f"{metric}_ci_lower"] = np.percentile(values, 2.5)
        cv_statistics[f"{metric}_ci_upper"] = np.percentile(values, 97.5)
    
    return {
        "n_splits": n_splits,
        "time_series": True,
        "fold_results": fold_results,
        "cv_statistics": cv_statistics
    }


def bootstrap_confidence_intervals(
    queries: List[str],
    ground_truth: List[List[str]],
    model_factory: Callable,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95
) -> Dict[str, Any]:
    """
    Calculate bootstrap confidence intervals.
    
    Args:
        queries: List of query strings
        ground_truth: List of relevant memory IDs
        model_factory: Function that creates a new model instance
        n_bootstrap: Number of bootstrap samples
        confidence_level: Confidence level (default 0.95)
        
    Returns:
        Dictionary with bootstrap results and confidence intervals
    """
    n_queries = len(queries)
    bootstrap_metrics = defaultdict(list)
    
    print(f"Running {n_bootstrap} bootstrap samples...")
    for i in range(n_bootstrap):
        if (i + 1) % 100 == 0:
            print(f"  Bootstrap sample {i + 1}/{n_bootstrap}")
        
        # Sample with replacement
        indices = np.random.choice(n_queries, size=n_queries, replace=True)
        sampled_queries = [queries[j] for j in indices]
        sampled_ground_truth = [ground_truth[j] for j in indices]
        
        # Create model and evaluate
        model = model_factory()
        if hasattr(model, 'train'):
            model.train(sampled_queries, sampled_ground_truth)
        
        metrics = evaluate_fold(model, sampled_queries, sampled_ground_truth)
        
        # Store metrics
        for metric, value in metrics.items():
            if isinstance(value, (int, float)):
                bootstrap_metrics[metric].append(value)
    
    # Calculate confidence intervals
    alpha = 1 - confidence_level
    lower_percentile = (alpha / 2) * 100
    upper_percentile = (1 - alpha / 2) * 100
    
    ci_results = {}
    for metric, values in bootstrap_metrics.items():
        ci_results[metric] = {
            "mean": np.mean(values),
            "std": np.std(values),
            "median": np.median(values),
            "ci_lower": np.percentile(values, lower_percentile),
            "ci_upper": np.percentile(values, upper_percentile),
            "confidence_level": confidence_level
        }
    
    return {
        "n_bootstrap": n_bootstrap,
        "confidence_level": confidence_level,
        "bootstrap_results": ci_results
    }


def evaluate_fold(
    model: Any,
    test_queries: List[str],
    test_ground_truth: List[List[str]],
    k: int = 10
) -> Dict[str, float]:
    """
    Evaluate model on a fold.
    
    Args:
        model: Model instance with retrieve() method
        test_queries: Test queries
        test_ground_truth: Ground truth for test queries
        k: Number of results to retrieve
        
    Returns:
        Dictionary of metrics
    """
    try:
        from .evaluation_metrics import (
            precision_at_k, recall_at_k, mean_reciprocal_rank,
            ndcg_at_k, mean_average_precision
        )
    except ImportError:
        from evaluation_metrics import (
            precision_at_k, recall_at_k, mean_reciprocal_rank,
            ndcg_at_k, mean_average_precision
        )
    
    all_retrieved = []
    for query in test_queries:
        retrieved = model.retrieve(query, k=k)
        all_retrieved.append([r[0] if isinstance(r, tuple) else r for r in retrieved])
    
    # Calculate metrics
    precisions_10 = [precision_at_k(ret, rel, 10) 
                    for ret, rel in zip(all_retrieved, test_ground_truth)]
    recalls_10 = [recall_at_k(ret, rel, 10) 
                 for ret, rel in zip(all_retrieved, test_ground_truth)]
    mrrs = [mean_reciprocal_rank(ret, rel) 
           for ret, rel in zip(all_retrieved, test_ground_truth)]
    ndcgs_10 = [ndcg_at_k(ret, rel, 10) 
               for ret, rel in zip(all_retrieved, test_ground_truth)]
    maps = [mean_average_precision(ret, rel) 
           for ret, rel in zip(all_retrieved, test_ground_truth)]
    
    return {
        "precision@10": np.mean(precisions_10),
        "recall@10": np.mean(recalls_10),
        "mrr": np.mean(mrrs),
        "ndcg@10": np.mean(ndcgs_10),
        "map": np.mean(maps)
    }


def format_cv_report(cv_results: Dict[str, Any]) -> str:
    """Format cross-validation results as a readable report."""
    report = []
    report.append("=" * 80)
    report.append("CROSS-VALIDATION RESULTS")
    report.append("=" * 80)
    
    if "k_folds" in cv_results:
        report.append(f"K-Fold CV (k={cv_results['k_folds']})")
    elif "n_splits" in cv_results:
        report.append(f"Time-Series CV (n_splits={cv_results['n_splits']})")
    elif "n_bootstrap" in cv_results:
        report.append(f"Bootstrap (n={cv_results['n_bootstrap']})")
    
    report.append("")
    report.append("Summary Statistics:")
    report.append("-" * 80)
    
    if "cv_statistics" in cv_results:
        stats = cv_results["cv_statistics"]
        for metric in ["precision@10", "recall@10", "mrr", "ndcg@10", "map"]:
            if f"{metric}_mean" in stats:
                mean = stats[f"{metric}_mean"]
                std = stats[f"{metric}_std"]
                ci_lower = stats.get(f"{metric}_ci_lower", mean - 1.96 * std)
                ci_upper = stats.get(f"{metric}_ci_upper", mean + 1.96 * std)
                report.append(f"{metric:20s}: {mean:.4f} ± {std:.4f} "
                             f"[95% CI: {ci_lower:.4f}, {ci_upper:.4f}]")
    
    elif "bootstrap_results" in cv_results:
        bootstrap = cv_results["bootstrap_results"]
        for metric, values in bootstrap.items():
            report.append(f"{metric:20s}: {values['mean']:.4f} ± {values['std']:.4f} "
                         f"[95% CI: {values['ci_lower']:.4f}, {values['ci_upper']:.4f}]")
    
    report.append("=" * 80)
    return "\n".join(report)
