"""
Evaluation script for memory retrieval.
Computes retrieval accuracy, calibration, and efficiency metrics.
"""

import numpy as np
import time
from typing import List, Dict, Tuple, Union
from pathlib import Path
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from models.memory_model import HierarchicalUncertaintyMemoryModel
from utils.config_loader import load_config
from utils.logger import setup_logger


def evaluate_retrieval_accuracy(
    model: HierarchicalUncertaintyMemoryModel,
    queries: List[str],
    ground_truth: List[List[str]],
    k: int = 10
) -> Dict[str, float]:
    """
    Evaluate retrieval accuracy.
    
    Args:
        model: Memory model
        queries: List of query texts
        ground_truth: List of lists of relevant memory IDs
        k: Number of results to retrieve
        
    Returns:
        Dictionary of metrics (recall@k, precision@k, mrr, etc.)
    """
    logger = setup_logger("evaluate_retrieval")
    
    recalls = []
    precisions = []
    mrr_scores = []
    
    for query, gt_ids in zip(queries, ground_truth):
        # Retrieve
        results = model.retrieve(query, k=k)
        retrieved_ids = [r[0] for r in results]
        
        # Compute metrics
        # Recall@k
        relevant_retrieved = len(set(retrieved_ids) & set(gt_ids))
        recall = relevant_retrieved / len(gt_ids) if len(gt_ids) > 0 else 0.0
        recalls.append(recall)
        
        # Precision@k
        precision = relevant_retrieved / len(retrieved_ids) if len(retrieved_ids) > 0 else 0.0
        precisions.append(precision)
        
        # MRR (Mean Reciprocal Rank)
        mrr = 0.0
        for rank, mem_id in enumerate(retrieved_ids, 1):
            if mem_id in gt_ids:
                mrr = 1.0 / rank
                break
        mrr_scores.append(mrr)
    
    metrics = {
        "recall@k": np.mean(recalls),
        "precision@k": np.mean(precisions),
        "mrr": np.mean(mrr_scores),
        "recall_std": np.std(recalls),
        "precision_std": np.std(precisions),
        "mrr_std": np.std(mrr_scores)
    }
    
    logger.info(f"Retrieval Accuracy - Recall@{k}: {metrics['recall@k']:.4f}, "
                f"Precision@{k}: {metrics['precision@k']:.4f}, MRR: {metrics['mrr']:.4f}")
    
    return metrics


def evaluate_calibration(
    model: HierarchicalUncertaintyMemoryModel,
    queries: List[str],
    ground_truth: List[List[str]],
    k: int = 10
) -> Dict[str, float]:
    """
    Evaluate uncertainty calibration.
    
    Args:
        model: Memory model
        queries: List of query texts
        ground_truth: List of lists of relevant memory IDs
        k: Number of results to retrieve
        
    Returns:
        Dictionary of calibration metrics
    """
    logger = setup_logger("evaluate_calibration")
    
    uncertainties_correct = []
    uncertainties_incorrect = []
    
    for query, gt_ids in zip(queries, ground_truth):
        results = model.retrieve(query, k=k)
        
        for mem_id, similarity, uncertainty in results:
            is_correct = mem_id in gt_ids
            if is_correct:
                uncertainties_correct.append(uncertainty)
            else:
                uncertainties_incorrect.append(uncertainty)
    
    if len(uncertainties_correct) == 0 or len(uncertainties_incorrect) == 0:
        logger.warning("Insufficient data for calibration evaluation")
        return {
            "mean_uncertainty_correct": 0.0,
            "mean_uncertainty_incorrect": 0.0,
            "calibration_gap": 0.0
        }
    
    metrics = {
        "mean_uncertainty_correct": np.mean(uncertainties_correct),
        "mean_uncertainty_incorrect": np.mean(uncertainties_incorrect),
        "calibration_gap": np.mean(uncertainties_incorrect) - np.mean(uncertainties_correct),
        "std_uncertainty_correct": np.std(uncertainties_correct),
        "std_uncertainty_incorrect": np.std(uncertainties_incorrect)
    }
    
    logger.info(f"Calibration - Correct uncertainty: {metrics['mean_uncertainty_correct']:.4f}, "
                f"Incorrect uncertainty: {metrics['mean_uncertainty_incorrect']:.4f}, "
                f"Gap: {metrics['calibration_gap']:.4f}")
    
    return metrics


def evaluate_efficiency(
    model: HierarchicalUncertaintyMemoryModel,
    queries: List[str],
    k: int = 10
) -> Dict[str, float]:
    """
    Evaluate retrieval efficiency (time complexity).
    
    Args:
        model: Memory model
        queries: List of query texts
        k: Number of results to retrieve
        
    Returns:
        Dictionary of efficiency metrics
    """
    logger = setup_logger("evaluate_efficiency")
    
    retrieval_times = []
    
    for query in queries:
        start_time = time.time()
        _ = model.retrieve(query, k=k)
        elapsed = time.time() - start_time
        retrieval_times.append(elapsed)
    
    metrics = {
        "mean_retrieval_time": np.mean(retrieval_times),
        "std_retrieval_time": np.std(retrieval_times),
        "median_retrieval_time": np.median(retrieval_times),
        "p95_retrieval_time": np.percentile(retrieval_times, 95),
        "queries_per_second": 1.0 / np.mean(retrieval_times) if np.mean(retrieval_times) > 0 else 0.0
    }
    
    logger.info(f"Efficiency - Mean time: {metrics['mean_retrieval_time']*1000:.2f}ms, "
                f"QPS: {metrics['queries_per_second']:.2f}")
    
    return metrics


def evaluate_all(
    model: HierarchicalUncertaintyMemoryModel,
    queries: List[str],
    ground_truth: List[List[str]],
    k: int = 10
) -> Dict[str, Dict[str, float]]:
    """
    Run all evaluations.
    
    Args:
        model: Memory model
        queries: List of query texts
        ground_truth: List of lists of relevant memory IDs
        k: Number of results to retrieve
        
    Returns:
        Dictionary of all metrics
    """
    logger = setup_logger("evaluate_all")
    logger.info("Starting comprehensive evaluation...")
    
    results = {}
    
    # Retrieval accuracy
    logger.info("Evaluating retrieval accuracy...")
    results["accuracy"] = evaluate_retrieval_accuracy(model, queries, ground_truth, k)
    
    # Calibration
    logger.info("Evaluating uncertainty calibration...")
    results["calibration"] = evaluate_calibration(model, queries, ground_truth, k)
    
    # Efficiency
    logger.info("Evaluating efficiency...")
    results["efficiency"] = evaluate_efficiency(model, queries, k)
    
    logger.info("Evaluation completed!")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate memory retrieval")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--queries", type=str, required=True, help="Path to queries file")
    parser.add_argument("--ground_truth", type=str, required=True, help="Path to ground truth file")
    parser.add_argument("--k", type=int, default=10, help="Number of results to retrieve")
    parser.add_argument("--output", type=str, help="Output path for results")
    
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Load queries and ground truth
    # (Implementation depends on file format)
    # queries = load_queries(args.queries)
    # ground_truth = load_ground_truth(args.ground_truth)
    
    # Initialize model
    # model = HierarchicalUncertaintyMemoryModel(config=config)
    # model.build_index()
    
    # Evaluate
    # results = evaluate_all(model, queries, ground_truth, args.k)
    
    print("Evaluation script ready. Implement data loading based on your file format.")
