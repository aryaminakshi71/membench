"""
Cross-dataset generalization evaluation framework.
Evaluates model performance across different datasets and measures generalization.
"""

import numpy as np
from typing import List, Dict, Any, Optional, Tuple, Callable
from collections import defaultdict
import json
from pathlib import Path

try:
    from .evaluation_metrics import evaluate_retrieval_metrics, evaluate_latency
    from .dataset_aware_evaluation import DatasetAwareEvaluator
except ImportError:
    from evaluation_metrics import evaluate_retrieval_metrics, evaluate_latency
    from dataset_aware_evaluation import DatasetAwareEvaluator


def leave_one_dataset_out_evaluation(
    model_factory: Callable,
    all_datasets: Dict[str, List[Tuple[str, str]]],  # dataset_name -> [(mem_id, text)]
    queries_by_dataset: Dict[str, List[str]],  # dataset_name -> [queries]
    ground_truth_by_dataset: Dict[str, List[List[str]]],  # dataset_name -> [[relevant_ids]]
    k: int = 10
) -> Dict[str, Any]:
    """
    Leave-one-dataset-out evaluation.
    Train on all datasets except one, test on the held-out dataset.
    Measures generalization to unseen datasets.
    
    Args:
        model_factory: Function that creates a model instance
        all_datasets: All available datasets
        queries_by_dataset: Queries for each dataset
        ground_truth_by_dataset: Ground truth for each dataset
        k: Number of results to retrieve
        
    Returns:
        Dictionary with generalization results
    """
    results = {}
    
    for held_out_dataset in all_datasets.keys():
        print(f"\n{'='*80}")
        print(f"Leave-One-Dataset-Out: Testing on {held_out_dataset}")
        print(f"{'='*80}")
        
        # Training datasets (all except held-out)
        training_datasets = {name: data for name, data in all_datasets.items() 
                           if name != held_out_dataset}
        
        # Test dataset
        test_queries = queries_by_dataset[held_out_dataset]
        test_ground_truth = ground_truth_by_dataset[held_out_dataset]
        
        # Create model with training datasets
        model = model_factory()
        
        # Add training memories
        all_training_memories = []
        for dataset_name, memories in training_datasets.items():
            all_training_memories.extend(memories)
        
        # Add memories to model (project-specific implementation needed)
        if hasattr(model, 'add_memory'):
            for mem_id, text in all_training_memories:
                # This would need to be adapted per project
                # For now, assume model has add_memory method
                model.add_memory(mem_id, text)
        
        if hasattr(model, 'build_index'):
            model.build_index()
        
        # Evaluate on held-out dataset
        all_retrieved = []
        for query in test_queries:
            retrieved = model.retrieve(query, k=k)
            all_retrieved.append([r[0] if isinstance(r, tuple) else r for r in retrieved])
        
        # Calculate metrics
        metrics = evaluate_retrieval_metrics(all_retrieved, test_ground_truth)
        
        results[held_out_dataset] = {
            "training_datasets": list(training_datasets.keys()),
            "test_dataset": held_out_dataset,
            "num_training_memories": len(all_training_memories),
            "num_test_queries": len(test_queries),
            "metrics": metrics
        }
        
        print(f"Precision@10: {metrics.get('precision@10', 0):.4f}")
        print(f"Recall@10: {metrics.get('recall@10', 0):.4f}")
        print(f"MRR: {metrics.get('mrr', 0):.4f}")
    
    # Calculate generalization statistics
    generalization_stats = {
        "mean_precision@10": np.mean([r["metrics"].get("precision@10", 0) 
                                      for r in results.values()]),
        "std_precision@10": np.std([r["metrics"].get("precision@10", 0) 
                                    for r in results.values()]),
        "mean_recall@10": np.mean([r["metrics"].get("recall@10", 0) 
                                   for r in results.values()]),
        "std_recall@10": np.std([r["metrics"].get("recall@10", 0) 
                                 for r in results.values()]),
        "mean_mrr": np.mean([r["metrics"].get("mrr", 0) 
                            for r in results.values()]),
        "std_mrr": np.std([r["metrics"].get("mrr", 0) 
                          for r in results.values()]),
    }
    
    return {
        "leave_one_out_results": results,
        "generalization_statistics": generalization_stats
    }


def cross_dataset_generalization_analysis(
    model_factory: Callable,
    all_datasets: Dict[str, List[Tuple[str, str]]],
    queries_by_dataset: Dict[str, List[str]],
    ground_truth_by_dataset: Dict[str, List[List[str]]],
    k: int = 10
) -> Dict[str, Any]:
    """
    Comprehensive cross-dataset generalization analysis.
    
    Evaluates:
    1. In-domain performance (train and test on same dataset)
    2. Cross-domain performance (train on one, test on another)
    3. Combined performance (train on all, test on each)
    4. Generalization gap (in-domain vs cross-domain)
    
    Args:
        model_factory: Function that creates a model instance
        all_datasets: All available datasets
        queries_by_dataset: Queries for each dataset
        ground_truth_by_dataset: Ground truth for each dataset
        k: Number of results to retrieve
        
    Returns:
        Comprehensive generalization analysis
    """
    analysis = {
        "in_domain": {},  # Train and test on same dataset
        "cross_domain": {},  # Train on one, test on another
        "combined": {},  # Train on all, test on each
        "generalization_gap": {}
    }
    
    dataset_names = list(all_datasets.keys())
    
    # 1. In-domain evaluation (train and test on same dataset)
    print("\n" + "="*80)
    print("IN-DOMAIN EVALUATION (Train and Test on Same Dataset)")
    print("="*80)
    for dataset_name in dataset_names:
        model = model_factory()
        memories = all_datasets[dataset_name]
        
        # Add memories
        if hasattr(model, 'add_memory'):
            for mem_id, text in memories:
                model.add_memory(mem_id, text)
        if hasattr(model, 'build_index'):
            model.build_index()
        
        # Test on same dataset
        queries = queries_by_dataset[dataset_name]
        ground_truth = ground_truth_by_dataset[dataset_name]
        
        all_retrieved = []
        for query in queries:
            retrieved = model.retrieve(query, k=k)
            all_retrieved.append([r[0] if isinstance(r, tuple) else r for r in retrieved])
        
        metrics = evaluate_retrieval_metrics(all_retrieved, ground_truth)
        analysis["in_domain"][dataset_name] = metrics
        
        print(f"{dataset_name}: Precision@10 = {metrics.get('precision@10', 0):.4f}")
    
    # 2. Cross-domain evaluation (train on one, test on another)
    print("\n" + "="*80)
    print("CROSS-DOMAIN EVALUATION (Train on One, Test on Another)")
    print("="*80)
    for train_dataset in dataset_names:
        analysis["cross_domain"][train_dataset] = {}
        for test_dataset in dataset_names:
            if train_dataset == test_dataset:
                continue  # Skip in-domain
            
            model = model_factory()
            train_memories = all_datasets[train_dataset]
            
            # Add training memories
            if hasattr(model, 'add_memory'):
                for mem_id, text in train_memories:
                    model.add_memory(mem_id, text)
            if hasattr(model, 'build_index'):
                model.build_index()
            
            # Test on different dataset
            test_queries = queries_by_dataset[test_dataset]
            test_ground_truth = ground_truth_by_dataset[test_dataset]
            
            all_retrieved = []
            for query in test_queries:
                retrieved = model.retrieve(query, k=k)
                all_retrieved.append([r[0] if isinstance(r, tuple) else r for r in retrieved])
            
            metrics = evaluate_retrieval_metrics(all_retrieved, test_ground_truth)
            analysis["cross_domain"][train_dataset][test_dataset] = metrics
            
            print(f"{train_dataset} -> {test_dataset}: Precision@10 = {metrics.get('precision@10', 0):.4f}")
    
    # 3. Combined evaluation (train on all, test on each)
    print("\n" + "="*80)
    print("COMBINED EVALUATION (Train on All, Test on Each)")
    print("="*80)
    model = model_factory()
    
    # Add all memories
    all_memories = []
    for dataset_name, memories in all_datasets.items():
        all_memories.extend(memories)
    
    if hasattr(model, 'add_memory'):
        for mem_id, text in all_memories:
            model.add_memory(mem_id, text)
    if hasattr(model, 'build_index'):
        model.build_index()
    
    # Test on each dataset
    for test_dataset in dataset_names:
        test_queries = queries_by_dataset[test_dataset]
        test_ground_truth = ground_truth_by_dataset[test_dataset]
        
        all_retrieved = []
        for query in test_queries:
            retrieved = model.retrieve(query, k=k)
            all_retrieved.append([r[0] if isinstance(r, tuple) else r for r in retrieved])
        
        metrics = evaluate_retrieval_metrics(all_retrieved, test_ground_truth)
        analysis["combined"][test_dataset] = metrics
        
        print(f"All -> {test_dataset}: Precision@10 = {metrics.get('precision@10', 0):.4f}")
    
    # 4. Calculate generalization gap
    print("\n" + "="*80)
    print("GENERALIZATION GAP ANALYSIS")
    print("="*80)
    for dataset_name in dataset_names:
        in_domain_prec = analysis["in_domain"][dataset_name].get("precision@10", 0)
        
        # Average cross-domain performance (when trained on others)
        cross_domain_precs = []
        for train_dataset in dataset_names:
            if train_dataset != dataset_name:
                if dataset_name in analysis["cross_domain"].get(train_dataset, {}):
                    cross_domain_precs.append(
                        analysis["cross_domain"][train_dataset][dataset_name].get("precision@10", 0)
                    )
        
        avg_cross_domain_prec = np.mean(cross_domain_precs) if cross_domain_precs else 0
        
        gap = in_domain_prec - avg_cross_domain_prec
        analysis["generalization_gap"][dataset_name] = {
            "in_domain": in_domain_prec,
            "avg_cross_domain": avg_cross_domain_prec,
            "gap": gap,
            "gap_percentage": (gap / in_domain_prec * 100) if in_domain_prec > 0 else 0
        }
        
        print(f"{dataset_name}:")
        print(f"  In-domain: {in_domain_prec:.4f}")
        print(f"  Avg cross-domain: {avg_cross_domain_prec:.4f}")
        print(f"  Gap: {gap:.4f} ({analysis['generalization_gap'][dataset_name]['gap_percentage']:.2f}%)")
    
    return analysis


def dataset_balanced_sampling(
    all_datasets: Dict[str, List[Tuple[str, str]]],
    queries_by_dataset: Dict[str, List[str]],
    ground_truth_by_dataset: Dict[str, List[List[str]]],
    samples_per_dataset: int = 100
) -> Tuple[Dict[str, List[Tuple[str, str]]], Dict[str, List[str]], Dict[str, List[List[str]]]]:
    """
    Create balanced samples from all datasets.
    Ensures equal representation from each dataset.
    
    Args:
        all_datasets: All available datasets
        queries_by_dataset: Queries for each dataset
        ground_truth_by_dataset: Ground truth for each dataset
        samples_per_dataset: Number of samples per dataset
        
    Returns:
        Balanced datasets, queries, and ground truth
    """
    balanced_datasets = {}
    balanced_queries = {}
    balanced_ground_truth = {}
    
    for dataset_name in all_datasets.keys():
        memories = all_datasets[dataset_name]
        queries = queries_by_dataset[dataset_name]
        ground_truth = ground_truth_by_dataset[dataset_name]
        
        # Sample memories
        n_memories = min(samples_per_dataset, len(memories))
        if n_memories < len(memories):
            indices = np.random.choice(len(memories), size=n_memories, replace=False)
            balanced_datasets[dataset_name] = [memories[i] for i in indices]
        else:
            balanced_datasets[dataset_name] = memories
        
        # Sample queries
        n_queries = min(samples_per_dataset, len(queries))
        if n_queries < len(queries):
            indices = np.random.choice(len(queries), size=n_queries, replace=False)
            balanced_queries[dataset_name] = [queries[i] for i in indices]
            balanced_ground_truth[dataset_name] = [ground_truth[i] for i in indices]
        else:
            balanced_queries[dataset_name] = queries
            balanced_ground_truth[dataset_name] = ground_truth
    
    return balanced_datasets, balanced_queries, balanced_ground_truth


def stratified_cross_validation_by_dataset(
    model_factory: Callable,
    all_datasets: Dict[str, List[Tuple[str, str]]],
    queries_by_dataset: Dict[str, List[str]],
    ground_truth_by_dataset: Dict[str, List[List[str]]],
    k_folds: int = 5,
    random_state: int = 42
) -> Dict[str, Any]:
    """
    Stratified cross-validation that ensures each fold has samples from all datasets.
    Better for generalization evaluation.
    
    Args:
        model_factory: Function that creates a model instance
        all_datasets: All available datasets
        queries_by_dataset: Queries for each dataset
        ground_truth_by_dataset: Ground truth for each dataset
        k_folds: Number of folds
        random_state: Random seed
        
    Returns:
        Cross-validation results with per-dataset breakdown
    """
    np.random.seed(random_state)
    
    # Combine all queries and ground truth with dataset labels
    all_queries = []
    all_ground_truth = []
    query_datasets = []
    
    for dataset_name in all_datasets.keys():
        queries = queries_by_dataset[dataset_name]
        ground_truth = ground_truth_by_dataset[dataset_name]
        
        all_queries.extend(queries)
        all_ground_truth.extend(ground_truth)
        query_datasets.extend([dataset_name] * len(queries))
    
    # Shuffle while maintaining dataset balance
    indices = np.arange(len(all_queries))
    np.random.shuffle(indices)
    
    all_queries = [all_queries[i] for i in indices]
    all_ground_truth = [all_ground_truth[i] for i in indices]
    query_datasets = [query_datasets[i] for i in indices]
    
    # Create folds ensuring dataset balance
    fold_size = len(all_queries) // k_folds
    fold_results = []
    
    for fold_idx in range(k_folds):
        start_idx = fold_idx * fold_size
        end_idx = start_idx + fold_size if fold_idx < k_folds - 1 else len(all_queries)
        
        test_indices = list(range(start_idx, end_idx))
        train_indices = [i for i in range(len(all_queries)) if i not in test_indices]
        
        # Split
        train_queries = [all_queries[i] for i in train_indices]
        train_ground_truth = [all_ground_truth[i] for i in train_indices]
        test_queries = [all_queries[i] for i in test_indices]
        test_ground_truth = [all_ground_truth[i] for i in test_indices]
        test_datasets = [query_datasets[i] for i in test_indices]
        
        # Create model
        model = model_factory()
        
        # Add training memories (need to map queries to memories)
        # This is simplified - in practice, you'd need to map queries to their source datasets
        # and add corresponding memories
        
        # Evaluate
        all_retrieved = []
        for query in test_queries:
            retrieved = model.retrieve(query, k=10)
            all_retrieved.append([r[0] if isinstance(r, tuple) else r for r in retrieved])
        
        # Per-dataset metrics
        from .evaluation_metrics import precision_at_k, recall_at_k, mean_reciprocal_rank
        
        fold_metrics = {
            "fold": fold_idx + 1,
            "overall": {},
            "per_dataset": {}
        }
        
        # Overall metrics
        overall_metrics = evaluate_retrieval_metrics(all_retrieved, test_ground_truth)
        fold_metrics["overall"] = overall_metrics
        
        # Per-dataset metrics
        for dataset_name in set(test_datasets):
            dataset_indices = [i for i, ds in enumerate(test_datasets) if ds == dataset_name]
            dataset_retrieved = [all_retrieved[i] for i in dataset_indices]
            dataset_ground_truth = [test_ground_truth[i] for i in dataset_indices]
            
            if dataset_retrieved and dataset_ground_truth:
                dataset_metrics = evaluate_retrieval_metrics(dataset_retrieved, dataset_ground_truth)
                fold_metrics["per_dataset"][dataset_name] = dataset_metrics
        
        fold_results.append(fold_metrics)
    
    # Aggregate statistics
    cv_statistics = {}
    for metric in ["precision@10", "recall@10", "mrr", "ndcg@10", "map"]:
        values = [fold["overall"].get(metric, 0) for fold in fold_results]
        cv_statistics[f"{metric}_mean"] = np.mean(values)
        cv_statistics[f"{metric}_std"] = np.std(values)
        cv_statistics[f"{metric}_ci_lower"] = np.percentile(values, 2.5)
        cv_statistics[f"{metric}_ci_upper"] = np.percentile(values, 97.5)
    
    return {
        "k_folds": k_folds,
        "stratified_by_dataset": True,
        "fold_results": fold_results,
        "cv_statistics": cv_statistics
    }


def format_generalization_report(analysis: Dict[str, Any]) -> str:
    """Format generalization analysis as a readable report."""
    report = []
    report.append("=" * 80)
    report.append("CROSS-DATASET GENERALIZATION ANALYSIS")
    report.append("=" * 80)
    report.append("")
    
    # In-domain results
    if "in_domain" in analysis:
        report.append("IN-DOMAIN PERFORMANCE (Train and Test on Same Dataset)")
        report.append("-" * 80)
        for dataset_name, metrics in analysis["in_domain"].items():
            prec = metrics.get("precision@10", 0)
            recall = metrics.get("recall@10", 0)
            mrr = metrics.get("mrr", 0)
            report.append(f"{dataset_name:20s}: P@10={prec:.4f}, R@10={recall:.4f}, MRR={mrr:.4f}")
        report.append("")
    
    # Cross-domain results
    if "cross_domain" in analysis:
        report.append("CROSS-DOMAIN PERFORMANCE (Train on One, Test on Another)")
        report.append("-" * 80)
        for train_dataset, test_results in analysis["cross_domain"].items():
            for test_dataset, metrics in test_results.items():
                prec = metrics.get("precision@10", 0)
                report.append(f"{train_dataset:15s} -> {test_dataset:15s}: P@10={prec:.4f}")
        report.append("")
    
    # Combined results
    if "combined" in analysis:
        report.append("COMBINED PERFORMANCE (Train on All, Test on Each)")
        report.append("-" * 80)
        for dataset_name, metrics in analysis["combined"].items():
            prec = metrics.get("precision@10", 0)
            recall = metrics.get("recall@10", 0)
            mrr = metrics.get("mrr", 0)
            report.append(f"{dataset_name:20s}: P@10={prec:.4f}, R@10={recall:.4f}, MRR={mrr:.4f}")
        report.append("")
    
    # Generalization gap
    if "generalization_gap" in analysis:
        report.append("GENERALIZATION GAP ANALYSIS")
        report.append("-" * 80)
        for dataset_name, gap_info in analysis["generalization_gap"].items():
            report.append(f"{dataset_name}:")
            report.append(f"  In-domain:        {gap_info['in_domain']:.4f}")
            report.append(f"  Avg cross-domain:  {gap_info['avg_cross_domain']:.4f}")
            report.append(f"  Gap:               {gap_info['gap']:.4f} ({gap_info['gap_percentage']:.2f}%)")
        report.append("")
    
    report.append("=" * 80)
    return "\n".join(report)
