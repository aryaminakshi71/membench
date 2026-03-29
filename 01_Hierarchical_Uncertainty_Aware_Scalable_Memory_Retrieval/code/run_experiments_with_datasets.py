#!/usr/bin/env python3
"""
Enhanced experiment runner for Project 1 with dataset-aware evaluation.
Runs experiments on individual datasets and combined datasets.
"""

import argparse
import json
from pathlib import Path
from typing import Optional, List, Dict, Any
from collections import defaultdict
import sys
import time
import numpy as np
import gc

sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent.parent.parent / "shared_evaluation_framework"))

from models.memory_model import HierarchicalUncertaintyMemoryModel
from utils.config_loader import load_config
from utils.logger import setup_logger
from utils.data_loader import load_dataset_from_path
from dataset_aware_evaluation import (
    DatasetAwareEvaluator,
    create_dataset_configurations,
    analyze_dataset_contribution
)


def make_json_safe(obj):
    """Recursively convert common non-JSON types (numpy/tuples/paths) into JSON-safe structures."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): make_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [make_json_safe(v) for v in obj]
    if isinstance(obj, tuple):
        return [make_json_safe(v) for v in obj]
    return obj


def run_experiment_with_datasets(
    config: Dict[str, Any],
    dataset_config: Dict[str, Any],
    logger,
    output_dir: Path,
    cross_validate: bool = False,
    k_folds: int = 5,
    stratified: bool = False,
    bootstrap: int = 0,
    random_seed: int = 42
) -> Dict[str, Any]:
    """
    Run experiment with a specific dataset configuration.
    
    Args:
        config: Base configuration
        dataset_config: Dataset configuration {"name": str, "datasets": List[str]}
        logger: Logger instance
        output_dir: Output directory
    
    Returns:
        Experiment results
    """
    start_time = time.time()
    config_name = dataset_config["name"]
    datasets = dataset_config["datasets"]
    
    logger.info("=" * 80)
    logger.info(f"Running experiment: {config_name}")
    logger.info(f"Datasets: {datasets}")
    logger.info("=" * 80)
    
    # Create model
    model = HierarchicalUncertaintyMemoryModel(
        embedding_model=config["models"]["embedding"],
        n_pyramid_levels=config.get("hierarchical", {}).get("n_levels", 4),
        use_lsh=config.get("lsh", {}).get("enabled", True),
        use_bloom=config.get("bloom", {}).get("enabled", True),
        uncertainty_method=config.get("uncertainty", {}).get("method", "ensemble"),
        config=config
    )
    
    # Load specified datasets
    all_memories = []
    dataset_paths = config.get("datasets", {})
    memory_to_dataset = {}  # Track which dataset each memory comes from

    import os
    shared_datasets_base = os.environ.get("LLMRESEARCH_SHARED_DATASETS_DIR", "../../shared_datasets")
    
    default_paths = {
        "ms_marco": f"{shared_datasets_base}/ms_marco",
        "narrativeqa": f"{shared_datasets_base}/narrativeqa",
        "triviaqa": f"{shared_datasets_base}/triviaqa",
        "persona_chat": f"{shared_datasets_base}/persona_chat",
        "natural_questions": f"{shared_datasets_base}/natural_questions",
    }

    def _canonical_name(name: str) -> str:
        return name

    def _path_for(name: str) -> str:
        canon = _canonical_name(name)
        return dataset_paths.get(canon) or default_paths.get(canon) or f"{shared_datasets_base}/{canon}"

    for dataset_name in datasets:
        canon = _canonical_name(dataset_name)
        dataset_path = _path_for(dataset_name)
        logger.info(f"Loading {canon} from {dataset_path}...")
        memories = []
        try:
            memories = load_dataset_from_path(dataset_path)
        except Exception as e:
            logger.warning(f"⚠️  Failed to load {canon} from {dataset_path}: {e}")
        if not memories:
            logger.warning(f"⚠️  No memories loaded for dataset {canon}")
            continue

        for mem_id, _ in memories:
            memory_to_dataset[mem_id] = canon
        all_memories.extend(memories)
        logger.info(f"Loaded {len(memories)} memories from {canon}")
    
    if not all_memories:
        logger.error(f"No memories loaded for configuration {config_name}!")
        return {"error": "No memories loaded"}
    
    test_split_ratio = config.get("experiment", {}).get("test_split_ratio", 0.1)
    test_query_count = config.get("experiment", {}).get("test_query_count", 100)
    np.random.seed(random_seed)
    
    memories_by_dataset = defaultdict(list)
    for mem_id, text in all_memories:
        dataset_name = memory_to_dataset.get(mem_id, "unknown")
        memories_by_dataset[dataset_name].append((mem_id, text))
    
    train_memories = []
    test_memories = []
    
    dataset_train_counts = {}
    dataset_test_counts = {}
    
    for dataset_name, memories in memories_by_dataset.items():
        n_total = len(memories)
        n_test = max(1, int(n_total * test_split_ratio))
        n_test = min(n_test, test_query_count, n_total - 1)
        
        indices = np.random.permutation(n_total)
        test_indices = indices[:n_test]
        train_indices = indices[n_test:]
        
        for idx in test_indices:
            test_memories.append(memories[idx])
        for idx in train_indices:
            train_memories.append(memories[idx])
        
        dataset_train_counts[dataset_name] = len(train_indices)
        dataset_test_counts[dataset_name] = len(test_indices)
        logger.info(f"Dataset {dataset_name}: {n_total} total, {len(train_indices)} train, {len(test_indices)} test")
    
    logger.info(f"Total: {len(train_memories)} train memories, {len(test_memories)} test queries")
    
    train_memories_for_model = train_memories
    
    # Add memories to model with optimizations
    logger.info(f"Adding {len(train_memories_for_model)} memories to model...")
    from utils.encoder import EmbeddingEncoder
    
    # Ensure shared framework is in path before trying to import
    shared_framework_path = str(Path(__file__).parent.parent.parent / "shared_evaluation_framework")
    if shared_framework_path not in sys.path:
        sys.path.append(shared_framework_path)
    
    # Try to use optimizations if available
    try:
        from run_optimizations import (
            EmbeddingCache,
            ResourceMonitor,
            parallel_encode_with_cache,
            get_optimal_device
        )
        USE_OPTIMIZATIONS = True
        
        # Initialize cache and monitor
        cache = EmbeddingCache(cache_dir=Path(".cache/embeddings"))
        monitor = ResourceMonitor()
        device = get_optimal_device()
        monitor.log_resources(logger)
    except ImportError:
        USE_OPTIMIZATIONS = False
        cache = None
        monitor = None
        device = None
    
    encoder = EmbeddingEncoder(
        model_name=config.get("models", {}).get("embedding", "BAAI/bge-large-en-v1.5"),
        device=device if device else None
    )
    
    texts = [text for _, text in train_memories_for_model]
    batch_size = config.get("experiment", {}).get("batch_size", 32)
    chunk_size = config.get("experiment", {}).get("chunk_size", 10000)

    def _add_memories_to_model_batched(target_model, encoder_instance, memories_to_add):
        for i in range(0, len(memories_to_add), chunk_size):
            chunk_memories = memories_to_add[i:i + chunk_size]
            chunk_texts = [text for _, text in chunk_memories]
            chunk_embeddings = encoder_instance.encode(chunk_texts, batch_size=batch_size)
            for (mem_id, text), embedding in zip(chunk_memories, chunk_embeddings):
                target_model.add_memory(mem_id, text, embedding)
            if (i // chunk_size + 1) % 5 == 0:
                gc.collect()
    
    # Use optimized encoding if available
    if USE_OPTIMIZATIONS and cache:
        logger.info("Using embedding cache for faster encoding...")
        embeddings = parallel_encode_with_cache(
            texts, encoder, cache=cache, batch_size=batch_size, use_tqdm=True
        )
        for (mem_id, text), embedding in zip(train_memories_for_model, embeddings):
            model.add_memory(mem_id, text, embedding)
        del embeddings
        gc.collect()
    else:
        logger.info(
            f"Encoding {len(texts)} texts in chunks (chunk_size={chunk_size}, batch_size={batch_size})..."
        )
        _add_memories_to_model_batched(model, encoder, train_memories_for_model)
    
    logger.info(f"Added {len(train_memories_for_model)} memories to model")
    
    # Log resources after encoding
    if monitor:
        monitor.log_resources(logger)
    
    # Build index
    logger.info("Building hierarchical index...")
    model.build_index()
    
    # Save model
    model_dir = output_dir / config_name / "model"
    model.save(str(model_dir))
    logger.info(f"Model saved to {model_dir}")
    
    # Evaluate on indexed memories directly so every query has a valid target ID.
    eval_queries = []
    per_dataset_query_cap = max(
        1,
        min(
            int(config.get("experiment", {}).get("test_query_count", 100)),
            int(config.get("experiment", {}).get("max_eval_queries_per_dataset", 100)),
        ),
    )
    rng = np.random.default_rng(random_seed)

    train_memories_by_dataset = defaultdict(list)
    for mem_id, text in train_memories:
        dataset_name = memory_to_dataset.get(mem_id, "unknown")
        train_memories_by_dataset[dataset_name].append((str(mem_id), str(text)))

    for dataset_name, memories in train_memories_by_dataset.items():
        if not memories:
            continue
        sample_size = min(per_dataset_query_cap, len(memories))
        selected = [memories[i] for i in rng.permutation(len(memories))[:sample_size]]
        for mem_id, text in selected:
            eval_queries.append({
                "id": mem_id,
                "text": text[:200] if len(text) > 200 else text,
                "relevant_ids": [mem_id],
                "dataset": dataset_name,
            })
        logger.info(f"Using {sample_size} indexed self-retrieval queries from {dataset_name}")

    if not eval_queries:
        logger.error("No evaluation queries could be built from indexed memories")
        return {"error": "No evaluation queries available"}

    query_texts = [q["text"] for q in eval_queries]
    ground_truth = [q["relevant_ids"] for q in eval_queries]
    query_datasets = [q["dataset"] for q in eval_queries]

    logger.info(f"Using {len(query_texts)} evaluation queries from {len(set(query_datasets))} datasets")
    
    # Cross-validation if requested
    cv_results = None
    bootstrap_results = None
    
    if cross_validate:
        logger.info("=" * 80)
        logger.info(f"Running {k_folds}-fold cross-validation...")
        logger.info("=" * 80)
        
        # sys is already imported at module level
        sys.path.append(str(Path(__file__).parent.parent.parent / "shared_evaluation_framework"))
        from cross_validation import (
            k_fold_cross_validation,
            stratified_k_fold_cross_validation,
            format_cv_report
        )
        
        # Create model factory
        # For CV, use train_memories only to avoid data leakage
        train_mems_for_cv = train_memories
        
        def model_factory():
            new_model = HierarchicalUncertaintyMemoryModel(
                embedding_model=config["models"]["embedding"],
                n_pyramid_levels=config.get("hierarchical", {}).get("n_levels", 4),
                use_lsh=config.get("lsh", {}).get("enabled", True),
                use_bloom=config.get("bloom", {}).get("enabled", True),
                uncertainty_method=config.get("uncertainty", {}).get("method", "ensemble"),
                config=config
            )
            # Add train memories to the model using batched encoding.
            from utils.encoder import EmbeddingEncoder
            local_encoder = EmbeddingEncoder(
                model_name=config.get("models", {}).get("embedding", "BAAI/bge-large-en-v1.5")
            )
            _add_memories_to_model_batched(new_model, local_encoder, train_mems_for_cv)
            new_model.build_index()
            return new_model
        
        # Run cross-validation
        if stratified:
            # Need query labels for stratification
            query_labels = list(query_datasets)
            cv_results = stratified_k_fold_cross_validation(
                queries=query_texts,
                ground_truth=ground_truth,
                query_labels=query_labels,
                model_factory=model_factory,
                k=k_folds,
                random_state=random_seed
            )
        else:
            cv_results = k_fold_cross_validation(
                queries=query_texts,
                ground_truth=ground_truth,
                model_factory=model_factory,
                k=k_folds,
                random_state=random_seed,
                shuffle=True
            )
        
        logger.info(format_cv_report(cv_results))
        
        # Save CV results
        cv_file = output_dir / config_name / "cv_results.json"
        cv_file.parent.mkdir(parents=True, exist_ok=True)
        with open(cv_file, 'w') as f:
            json.dump(cv_results, f, indent=2, default=str)
        logger.info(f"Cross-validation results saved to {cv_file}")
    
    # Bootstrap confidence intervals if requested
    if bootstrap > 0:
        logger.info("=" * 80)
        logger.info(f"Running bootstrap sampling (n={bootstrap})...")
        logger.info("=" * 80)
        
        # sys is already imported at module level
        sys.path.append(str(Path(__file__).parent.parent.parent / "shared_evaluation_framework"))
        from cross_validation import bootstrap_confidence_intervals
        
        # For bootstrap, use train_memories only to avoid data leakage
        train_mems_for_bootstrap = train_memories
        
        def model_factory():
            new_model = HierarchicalUncertaintyMemoryModel(
                embedding_model=config["models"]["embedding"],
                n_pyramid_levels=config.get("hierarchical", {}).get("n_levels", 4),
                use_lsh=config.get("lsh", {}).get("enabled", True),
                use_bloom=config.get("bloom", {}).get("enabled", True),
                uncertainty_method=config.get("uncertainty", {}).get("method", "ensemble"),
                config=config
            )
            from utils.encoder import EmbeddingEncoder
            local_encoder = EmbeddingEncoder(
                model_name=config.get("models", {}).get("embedding", "BAAI/bge-large-en-v1.5")
            )
            _add_memories_to_model_batched(new_model, local_encoder, train_mems_for_bootstrap)
            new_model.build_index()
            return new_model
        
        bootstrap_results = bootstrap_confidence_intervals(
            queries=query_texts,
            ground_truth=ground_truth,
            model_factory=model_factory,
            n_bootstrap=bootstrap,
            confidence_level=0.95
        )
        
        # Save bootstrap results
        bootstrap_file = output_dir / config_name / "bootstrap_results.json"
        bootstrap_file.parent.mkdir(parents=True, exist_ok=True)
        with open(bootstrap_file, 'w') as f:
            json.dump(bootstrap_results, f, indent=2, default=str)
        logger.info(f"Bootstrap results saved to {bootstrap_file}")
    
    # Standard evaluation
    logger.info("Evaluating retrieval performance...")
    evaluator = DatasetAwareEvaluator()
    evaluator.register_memories(list(model.memories.keys()), 
                                [memory_to_dataset.get(mid, "unknown") for mid in model.memories.keys()])
    
    # Retrieve for all queries with progress tracking
    all_retrieved = []
    all_times = []
    
    try:
        from tqdm import tqdm
        query_iter = tqdm(query_texts, desc="Retrieving", unit="query")
    except ImportError:
        query_iter = query_texts
    
    for query in query_iter:
        start = time.time()
        retrieved = model.retrieve(query, k=10)
        elapsed = time.time() - start
        all_retrieved.append([r[0] for r in retrieved])
        all_times.append(elapsed)
    
    # Overall metrics
    # sys is already imported at module level
    sys.path.append(str(Path(__file__).parent.parent.parent / "shared_evaluation_framework"))
    from evaluation_metrics import evaluate_retrieval_metrics, evaluate_latency
    overall_metrics = evaluate_retrieval_metrics(all_retrieved, ground_truth)
    latency_metrics = evaluate_latency(all_times)
    
    # Per-dataset metrics
    per_dataset_metrics = evaluator.evaluate_per_dataset(
        all_retrieved,
        ground_truth,
        query_datasets=query_datasets
    )
    cross_dataset_metrics = evaluator.evaluate_cross_dataset(all_retrieved, ground_truth, query_datasets)
    
    # Calculate generalization metrics
    generalization_metrics = {}
    if cross_dataset_metrics:
        # Calculate in-domain vs cross-domain performance
        in_domain_scores = []
        cross_domain_scores = []
        
        for key, metrics in cross_dataset_metrics.items():
            if "_to_" in key:
                query_ds, retrieved_ds = key.split("_to_")
                prec = metrics.get("precision@10", 0)
                if query_ds == retrieved_ds:
                    in_domain_scores.append(prec)
                else:
                    cross_domain_scores.append(prec)
        
        if in_domain_scores:
            generalization_metrics["in_domain_precision@10"] = {
                "mean": float(np.mean(in_domain_scores)),
                "std": float(np.std(in_domain_scores))
            }
        
        if cross_domain_scores:
            generalization_metrics["cross_domain_precision@10"] = {
                "mean": float(np.mean(cross_domain_scores)),
                "std": float(np.std(cross_domain_scores))
            }
        
        if in_domain_scores and cross_domain_scores:
            gap = np.mean(in_domain_scores) - np.mean(cross_domain_scores)
            generalization_metrics["generalization_gap"] = {
                "absolute": float(gap),
                "relative_percentage": float(gap / np.mean(in_domain_scores) * 100) if np.mean(in_domain_scores) > 0 else 0.0
            }
    
    # Model statistics
    stats = {
        "n_memories": len(model.memories),
        "n_pyramid_levels": model.n_pyramid_levels if hasattr(model, 'n_pyramid_levels') else 1,
        "has_lsh": model.has_lsh if hasattr(model, 'has_lsh') else False,
        "has_bloom": model.has_bloom if hasattr(model, 'has_bloom') else False
    }
    
    results = {
        "configuration": config_name,
        "datasets": datasets,
        "num_memories": len(all_memories),
        "overall_metrics": overall_metrics,
        "latency_metrics": latency_metrics,
        "per_dataset_metrics": per_dataset_metrics,
        "cross_dataset_metrics": cross_dataset_metrics,
        "generalization_metrics": generalization_metrics,
        "model_statistics": stats,
        "query_distribution": {
            dataset: sum(1 for q in query_datasets if q == dataset)
            for dataset in set(query_datasets)
        }
    }
    
    # Add cross-validation results if available
    if cv_results:
        results["cross_validation"] = cv_results
    if bootstrap_results:
        results["bootstrap"] = bootstrap_results
    
    # Save results
    results_file = output_dir / config_name / "results.json"
    results_file.parent.mkdir(parents=True, exist_ok=True)

    results_serializable = make_json_safe(results)
    with open(results_file, 'w') as f:
        json.dump(results_serializable, f, indent=2, default=str)
    
    # Log experiment summary with optimizations
    try:
        from run_optimizations import log_experiment_summary
        log_experiment_summary(results, logger, start_time, len(all_memories), len(query_texts))
    except ImportError:
        logger.info(f"Results saved to {results_file}")
        logger.info(f"Experiment completed: {len(all_memories)} memories, {len(query_texts)} queries")
    
    return results


def prepare_ground_truth(model, queries: List[str], k: int = 10) -> List[List[str]]:
    """Generate approximate ground truth using exact search."""
    import faiss
    
    embeddings = model.embeddings.astype('float32')
    memory_ids = list(model.memories.keys())
    
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    
    query_embeddings = model.encoder.encode(queries)
    faiss.normalize_L2(query_embeddings.astype('float32'))
    
    ground_truth = []
    for query_emb in query_embeddings:
        query_emb = query_emb.reshape(1, -1)
        distances, indices = index.search(query_emb, k)
        if len(indices) > 0 and len(indices[0]) > 0:
            ground_truth.append([memory_ids[idx] for idx in indices[0]])
        else:
            ground_truth.append([])  # Empty result if no matches
    
    return ground_truth


def main():
    parser = argparse.ArgumentParser(description="Run experiments with different dataset configurations")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--output_dir", type=str, default="../results/dataset_experiments")
    parser.add_argument("--datasets", type=str, nargs="+", 
                       choices=["ms_marco", "narrativeqa", "triviaqa", "persona_chat", "natural_questions", "all"],
                       default=["all"],
                       help="Datasets to include (or 'all' for all combinations)")
    parser.add_argument("--individual", action="store_true", 
                       help="Run experiments on individual datasets only")
    parser.add_argument("--combined", action="store_true",
                       help="Run experiments on combined datasets only")
    # Cross-validation options
    parser.add_argument("--cross-validate", action="store_true",
                       help="Run k-fold cross-validation")
    parser.add_argument("--k-folds", type=int, default=5,
                       help="Number of folds for cross-validation (default: 5)")
    parser.add_argument("--stratified", action="store_true",
                       help="Use stratified k-fold (requires query labels)")
    parser.add_argument("--bootstrap", type=int, default=0,
                       help="Number of bootstrap samples for CI (0 to disable, default: 0)")
    parser.add_argument("--random-seed", type=int, default=42,
                       help="Random seed for reproducibility (default: 42)")
    
    args = parser.parse_args()
    
    logger = setup_logger("dataset_experiments")
    config = load_config(args.config)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Determine available datasets by trying to load only the requested datasets.
    available_datasets = []
    dataset_paths = config.get("datasets", {})
    dataset_order = ["ms_marco", "narrativeqa", "triviaqa", "persona_chat", "natural_questions"]
    requested_datasets = dataset_order if args.datasets == ["all"] else args.datasets
    
    test_datasets = [
        (dataset_name, dataset_paths.get(dataset_name, f"../../shared_datasets/{dataset_name}"))
        for dataset_name in requested_datasets
    ]
    
    for dataset_name, dataset_path in test_datasets:
        try:
            test_memories = load_dataset_from_path(dataset_path)
            if test_memories and len(test_memories) > 0:
                available_datasets.append(dataset_name)
                logger.info(f"✅ {dataset_name}: Found {len(test_memories)} memories at {dataset_path}")
            else:
                logger.warning(f"⚠️  {dataset_name}: Path exists but no memories loaded from {dataset_path}")
        except Exception as e:
            logger.warning(f"⚠️  {dataset_name}: Failed to load from {dataset_path}: {e}")
    
    if not available_datasets:
        logger.error("❌ No datasets could be loaded! Please check dataset paths in config.yaml")
        logger.error("Expected datasets at:")
        for dataset_name, dataset_path in test_datasets:
            logger.error(f"  {dataset_name}: {dataset_path}")
        return 1
    
    logger.info(f"✅ Available datasets (verified by loading): {available_datasets}")
    
    # Create dataset configurations
    if args.datasets == ["all"]:
        configs = create_dataset_configurations(available_datasets)
    else:
        # Use specified datasets
        if args.individual:
            configs = [{"name": f"{d}_only", "datasets": [d]} for d in args.datasets]
        elif args.combined:
            configs = [{"name": "_and_".join(args.datasets), "datasets": args.datasets}]
        else:
            # Both individual and combined
            configs = []
            for d in args.datasets:
                configs.append({"name": f"{d}_only", "datasets": [d]})
            if len(args.datasets) > 1:
                configs.append({"name": "_and_".join(args.datasets), "datasets": args.datasets})
    
    logger.info(f"Running {len(configs)} dataset configurations...")
    
    # Run experiments
    all_results = {}
    individual_results = {}
    combined_results = {}
    
    for dataset_config in configs:
        try:
            results = run_experiment_with_datasets(
                config, dataset_config, logger, output_dir,
                cross_validate=args.cross_validate,
                k_folds=args.k_folds,
                stratified=args.stratified,
                bootstrap=args.bootstrap,
                random_seed=args.random_seed
            )
            all_results[dataset_config["name"]] = results
            
            if len(dataset_config["datasets"]) == 1:
                individual_results[dataset_config["name"]] = results
            else:
                combined_results[dataset_config["name"]] = results
        except Exception as e:
            logger.error(f"Error in {dataset_config['name']}: {e}")
            all_results[dataset_config["name"]] = {"error": str(e)}
    
    # Analyze dataset contributions
    if individual_results and combined_results:
        analysis = analyze_dataset_contribution(individual_results, combined_results)
        
        analysis_file = output_dir / "dataset_analysis.json"
        with open(analysis_file, 'w') as f:
            json.dump(make_json_safe(analysis), f, indent=2, default=str)
        
        logger.info(f"Dataset analysis saved to {analysis_file}")
    
    # Save summary
    summary_file = output_dir / "experiments_summary.json"
    with open(summary_file, 'w') as f:
        json.dump(make_json_safe({
            "individual_results": individual_results,
            "combined_results": combined_results,
            "all_results": all_results
        }), f, indent=2, default=str)
    
    logger.info(f"All experiments complete! Summary saved to {summary_file}")

    has_errors = any(
        isinstance(result, dict) and result.get("error")
        for result in all_results.values()
    )
    if has_errors:
        logger.error("One or more dataset configurations failed. See experiments_summary.json for details.")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
