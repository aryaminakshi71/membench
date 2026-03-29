"""
Dataset-aware evaluation framework.
Supports evaluation on individual datasets, combined datasets, and cross-dataset analysis.
"""

import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from collections import defaultdict
import json
from pathlib import Path
import time

try:
    from .evaluation_metrics import evaluate_retrieval_metrics, evaluate_latency
except ImportError:
    from evaluation_metrics import evaluate_retrieval_metrics, evaluate_latency


class DatasetAwareEvaluator:
    """Evaluator that tracks results per dataset."""
    
    def __init__(self):
        self.results = {}
        self.dataset_mappings = {}  # memory_id -> dataset_name
    
    def register_memories(self, memory_ids: List[str], dataset_names: List[str]):
        """Register which dataset each memory belongs to."""
        self.dataset_mappings = dict(zip(memory_ids, dataset_names))
    
    def evaluate_per_dataset(
        self,
        all_retrieved: List[List[str]],
        all_relevant: List[List[str]],
        query_datasets: Optional[List[str]] = None
    ) -> Dict[str, Dict[str, float]]:
        """
        Evaluate metrics separately for each dataset.
        
        Args:
            all_retrieved: List of retrieved memory IDs for each query
            all_relevant: List of relevant memory IDs for each query
            query_datasets: Optional list indicating which dataset each query belongs to
        
        Returns:
            Dictionary mapping dataset name to metrics
        """
        if not self.dataset_mappings:
            raise ValueError("Must register memories first using register_memories()")
        
        # Group results by dataset
        dataset_results = defaultdict(lambda: {"retrieved": [], "relevant": []})
        
        for query_idx, (retrieved, relevant) in enumerate(zip(all_retrieved, all_relevant)):
            # Determine query dataset
            if query_datasets:
                query_dataset = query_datasets[query_idx]
            else:
                # Infer from retrieved memories
                if retrieved:
                    query_dataset = self.dataset_mappings.get(retrieved[0], "unknown")
                else:
                    query_dataset = "unknown"
            
            # Filter retrieved and relevant to this dataset
            dataset_retrieved = [
                mem_id for mem_id in retrieved 
                if self.dataset_mappings.get(mem_id) == query_dataset
            ]
            dataset_relevant = [
                mem_id for mem_id in relevant 
                if self.dataset_mappings.get(mem_id) == query_dataset
            ]
            
            dataset_results[query_dataset]["retrieved"].append(dataset_retrieved)
            dataset_results[query_dataset]["relevant"].append(dataset_relevant)
        
        # Evaluate each dataset
        per_dataset_metrics = {}
        for dataset_name, data in dataset_results.items():
            if data["retrieved"] and data["relevant"]:
                metrics = evaluate_retrieval_metrics(
                    data["retrieved"],
                    data["relevant"]
                )
                per_dataset_metrics[dataset_name] = metrics
        
        return per_dataset_metrics
    
    def evaluate_cross_dataset(
        self,
        all_retrieved: List[List[str]],
        all_relevant: List[List[str]],
        query_datasets: List[str]
    ) -> Dict[str, Dict[str, float]]:
        """
        Evaluate cross-dataset retrieval performance.
        Measures how well queries from one dataset retrieve memories from other datasets.
        
        Args:
            all_retrieved: List of retrieved memory IDs for each query
            all_relevant: List of relevant memory IDs for each query
            query_datasets: List indicating which dataset each query belongs to
        
        Returns:
            Dictionary mapping (query_dataset, retrieved_dataset) to metrics
        """
        if not self.dataset_mappings:
            raise ValueError("Must register memories first using register_memories()")
        
        cross_dataset_results = defaultdict(lambda: {"retrieved": [], "relevant": []})
        
        for query_idx, (retrieved, relevant) in enumerate(zip(all_retrieved, all_relevant)):
            query_dataset = query_datasets[query_idx]
            
            # Group retrieved by dataset
            retrieved_by_dataset = defaultdict(list)
            for mem_id in retrieved:
                mem_dataset = self.dataset_mappings.get(mem_id, "unknown")
                retrieved_by_dataset[mem_dataset].append(mem_id)
            
            # Group relevant by dataset
            relevant_by_dataset = defaultdict(list)
            for mem_id in relevant:
                mem_dataset = self.dataset_mappings.get(mem_id, "unknown")
                relevant_by_dataset[mem_dataset].append(mem_id)
            
            # Evaluate each cross-dataset combination
            for mem_dataset in set(list(retrieved_by_dataset.keys()) + list(relevant_by_dataset.keys())):
                key = f"{query_dataset}_to_{mem_dataset}"
                cross_dataset_results[key]["retrieved"].append(retrieved_by_dataset[mem_dataset])
                cross_dataset_results[key]["relevant"].append(relevant_by_dataset[mem_dataset])
        
        # Evaluate each cross-dataset combination
        cross_dataset_metrics = {}
        for key, data in cross_dataset_results.items():
            if data["retrieved"] and data["relevant"]:
                metrics = evaluate_retrieval_metrics(
                    data["retrieved"],
                    data["relevant"]
                )
                cross_dataset_metrics[key] = metrics
        
        return cross_dataset_metrics
    
    def evaluate_dataset_combination(
        self,
        dataset_configs: List[Dict[str, Any]],
        retrieval_func,
        queries: List[str],
        ground_truth: List[List[str]]
    ) -> Dict[str, Any]:
        """
        Evaluate performance with different dataset combinations.
        
        Args:
            dataset_configs: List of dataset configurations to test
                Example: [
                    {"datasets": ["ms_marco"], "name": "ms_marco_only"},
                    {"datasets": ["narrativeqa"], "name": "narrativeqa_only"},
                    {"datasets": ["ms_marco", "narrativeqa"], "name": "combined"}
                ]
            retrieval_func: Function that takes dataset config and returns model
            queries: Test queries
            ground_truth: Ground truth for queries
        
        Returns:
            Dictionary mapping config name to results
        """
        results = {}
        
        for config in dataset_configs:
            config_name = config["name"]
            datasets = config["datasets"]
            
            print(f"Evaluating configuration: {config_name} (datasets: {datasets})")
            
            # Build model with this dataset configuration
            model = retrieval_func(config)
            
            # Retrieve for all queries
            all_retrieved = []
            all_times = []
            for query in queries:
                start = time.time()
                retrieved = model.retrieve(query, k=10)
                elapsed = time.time() - start
                all_retrieved.append([r[0] if isinstance(r, tuple) else r for r in retrieved])
                all_times.append(elapsed)
            
            # Evaluate
            metrics = evaluate_retrieval_metrics(all_retrieved, ground_truth)
            latency = evaluate_latency(all_times)
            
            results[config_name] = {
                **metrics,
                **latency,
                "datasets": datasets,
                "num_memories": len(model.memories) if hasattr(model, 'memories') else 0
            }
        
        return results


def create_dataset_configurations(
    available_datasets: List[str]
) -> List[Dict[str, Any]]:
    """
    Create dataset configurations for evaluation.

    By default this returns a "max coverage" set (each dataset individually + one
    combined configuration with all datasets). The previous behavior (all subset
    combinations) can be enabled by setting `LLMRESEARCH_ALL_COMBOS=1`.
    
    Args:
        available_datasets: List of available dataset names
    
    Returns:
        List of dataset configurations
    """
    configs = []

    # Normalize + keep stable order while de-duping.
    seen = set()
    normalized = []
    for d in available_datasets:
        if not d:
            continue
        name = str(d)
        if name in seen:
            continue
        seen.add(name)
        normalized.append(name)
    
    # Individual datasets
    for dataset in normalized:
        configs.append({
            "name": f"{dataset}_only",
            "datasets": [dataset]
        })

    # One combined configuration using all datasets.
    if len(normalized) >= 2:
        configs.append({
            "name": "all_datasets",
            "datasets": list(normalized)
        })

    # Optional: full combinatorial sweep (can be expensive for 6+ datasets).
    import os
    if os.environ.get("LLMRESEARCH_ALL_COMBOS", "").strip().lower() in {"1", "true", "yes"}:
        import itertools
        for r in range(2, len(normalized) + 1):
            for combo in itertools.combinations(normalized, r):
                combo_name = "_and_".join(combo)
                if combo_name == "all_datasets":
                    continue
                configs.append({
                    "name": combo_name,
                    "datasets": list(combo)
                })
    
    return configs


def analyze_dataset_contribution(
    individual_results: Dict[str, Dict[str, float]],
    combined_results: Dict[str, Dict[str, float]]
) -> Dict[str, Any]:
    """
    Analyze how combining datasets affects performance.
    
    Args:
        individual_results: Results for individual datasets
        combined_results: Results for combined datasets
    
    Returns:
        Analysis of dataset contributions
    """
    analysis = {
        "individual_best": None,
        "combined_best": None,
        "improvement": {},
        "synergy": {}
    }
    
    def get_precision_10(result: Dict[str, Any]) -> float:
        if not isinstance(result, dict):
            return 0.0
        if "overall_metrics" in result and isinstance(result["overall_metrics"], dict):
            return float(result["overall_metrics"].get("precision@10", 0.0))
        return float(result.get("precision@10", 0.0))

    # Find best individual dataset
    if individual_results:
        best_individual = max(
            individual_results.items(),
            key=lambda x: get_precision_10(x[1])
        )
        analysis["individual_best"] = {
            "dataset": best_individual[0],
            "precision@10": get_precision_10(best_individual[1])
        }
    
    # Find best combined configuration
    if combined_results:
        best_combined = max(
            combined_results.items(),
            key=lambda x: get_precision_10(x[1])
        )
        analysis["combined_best"] = {
            "configuration": best_combined[0],
            "precision@10": get_precision_10(best_combined[1])
        }
        
        # Calculate improvement
        if analysis["individual_best"]:
            improvement = (
                get_precision_10(best_combined[1]) - 
                analysis["individual_best"]["precision@10"]
            )
            analysis["improvement"] = {
                "absolute": improvement,
                "relative": improvement / analysis["individual_best"]["precision@10"] if analysis["individual_best"]["precision@10"] > 0 else 0.0
            }
    
    return analysis
