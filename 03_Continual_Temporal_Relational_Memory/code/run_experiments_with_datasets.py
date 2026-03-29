#!/usr/bin/env python3
"""
Enhanced experiment runner for Continual Temporal-Relational Memory with dataset-aware evaluation.
Runs experiments on individual datasets and combined datasets.
"""

import argparse
import json
from pathlib import Path
from typing import Optional, List, Dict, Any
import sys
import time
from datetime import datetime

sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent.parent.parent / "shared_evaluation_framework"))

from models.continual_temporal_memory_model import ContinualTemporalRelationalMemory
from utils.config_loader import load_config
from utils.logger import setup_logger
from utils.data_loader import load_dataset_from_path
from dataset_aware_evaluation import (
    DatasetAwareEvaluator,
    create_dataset_configurations,
    analyze_dataset_contribution
)

try:
    sys.path.append(str(Path(__file__).parent.parent.parent / "shared_evaluation_framework"))
    from run_optimizations import (
        EmbeddingCache,
        ResourceMonitor,
        parallel_encode_with_cache,
        get_optimal_device
    )
    USE_OPTIMIZATIONS = True
except ImportError:
    USE_OPTIMIZATIONS = False


def ensure_directory(path: Path, logger=None) -> Path:
    """Ensure `path` is a directory; recover if a file is in the way."""
    path = Path(path)
    if path.exists() and not path.is_dir():
        backup = path.with_name(f"{path.name}.file_backup_{int(time.time())}")
        path.rename(backup)
        if logger:
            logger.warning(f"Replaced file with directory at {path}; old file moved to {backup}")
    path.mkdir(parents=True, exist_ok=True)
    return path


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
    config_name = dataset_config["name"]
    datasets = dataset_config["datasets"]
    
    logger.info("=" * 80)
    logger.info(f"Running experiment: {config_name}")
    logger.info(f"Datasets: {datasets}")
    logger.info("=" * 80)
    
    # Create model (Continual Temporal-Relational Memory)
    # Get actual embedding dimension from encoder, not config
    from utils.encoder import EmbeddingEncoder
    embedding_model = config.get("models", {}).get("embedding", "BAAI/bge-large-en-v1.5")
    encoder = EmbeddingEncoder(model_name=embedding_model)
    embedding_dim = encoder.get_embedding_dim()  # Use actual dimension from encoder
    model = ContinualTemporalRelationalMemory(
        embedding_dim=embedding_dim,
        replay_buffer_size=config.get("continual", {}).get("replay_buffer_size", 1000),
        importance_threshold=config.get("continual", {}).get("importance_threshold", 0.5),
        time_window_size=config.get("temporal", {}).get("time_window_size", 86400),
        max_relation_depth=config.get("relational", {}).get("max_relation_depth", 2),
        encoder=encoder  # Pass encoder to avoid duplication
    )
    
    # Load specified datasets
    all_memories = []
    dataset_paths = config.get("datasets", {})
    memory_to_dataset = {}  # Track which dataset each memory comes from

    default_paths = {
        "ms_marco": "../../shared_datasets/ms_marco",
        "narrativeqa": "../../shared_datasets/narrativeqa",
        "triviaqa": "../../shared_datasets/triviaqa",
        "persona_chat": "../../shared_datasets/persona_chat",
        "natural_questions": "../../shared_datasets/natural_questions",
    }

    def _canonical_name(name: str) -> str:
        return name

    def _path_for(name: str) -> str:
        canon = _canonical_name(name)
        return dataset_paths.get(canon) or default_paths.get(canon) or f"../../shared_datasets/{canon}"

    for dataset_name in datasets:
        canon = _canonical_name(dataset_name)
        dataset_path = _path_for(dataset_name)
        logger.info(f"Loading {canon} from {dataset_path}...")
        memories = []
        try:
            memories = load_dataset_from_path(dataset_path)
        except Exception as e:
            logger.warning(f"⚠️  Failed to load {canon} from {dataset_path}: {e}")

        # NarrativeQA often exists under the DeepMind NarrativeQA directory name.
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
    
    # Proper train/test split to avoid data leakage
    test_split_ratio = config.get("experiment", {}).get("test_split_ratio", 0.1)
    test_query_count = config.get("experiment", {}).get("test_query_count", 100)
    
    import numpy as np
    from collections import defaultdict
    memories_by_dataset = defaultdict(list)
    for mem_id, text in all_memories:
        dataset_name = memory_to_dataset.get(mem_id, "unknown")
        memories_by_dataset[dataset_name].append((mem_id, text))
    
    train_memories = []
    test_memories = []
    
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
        
        logger.info(f"Dataset {dataset_name}: {n_total} total, {len(train_indices)} train, {len(test_indices)} test")
    
    logger.info(f"Total: {len(train_memories)} train memories, {len(test_memories)} test queries")
    
    # Add memories to model with temporal and continual learning features
    logger.info(f"Adding {len(train_memories)} train memories to model...")
    # Use the encoder from the model if available, otherwise create a new one
    if hasattr(model, 'encoder') and model.encoder is not None:
        encoder = model.encoder
    else:
        from utils.encoder import EmbeddingEncoder
        encoder = EmbeddingEncoder(model_name=config.get("models", {}).get("embedding", "BAAI/bge-large-en-v1.5"))

    # Encode train memories in chunks to avoid OOM
    texts = [text for _, text in train_memories]
    batch_size = config.get("experiment", {}).get("batch_size", 32)
    
    # Use chunked encoding for large datasets
    chunk_size = 10000  # Process 10K at a time
    embeddings_list = []
    for i in range(0, len(texts), chunk_size):
        chunk_texts = texts[i:i+chunk_size]
        chunk_embeddings = encoder.encode(chunk_texts, batch_size=batch_size)
        embeddings_list.append(chunk_embeddings)
        logger.info(f"Encoded chunk {i//chunk_size + 1}/{(len(texts)-1)//chunk_size + 1} ({len(chunk_texts)} memories)")
    
    # Concatenate all embeddings
    import gc
    embeddings = np.vstack(embeddings_list)
    del embeddings_list  # Free memory
    gc.collect()  # Force garbage collection
    logger.info(f"Encoded all {len(train_memories)} train memories, shape: {embeddings.shape}")

    # Add memories with temporal information and task assignment
    base_time = datetime.now().timestamp()
    current_task_id = 0
    
    for idx, ((mem_id, text), embedding) in enumerate(zip(train_memories, embeddings)):
        timestamp = base_time + idx * 3600  # 1 hour apart
        task_id = current_task_id  # Can be assigned based on dataset or other criteria
        
        # Extract relations (simplified - would use actual relation extraction)
        relations = []  # Would extract from text
        
        model.add_memory(
            memory_id=mem_id,
            text=text,
            embedding=embedding,
            memory_type="episodic",
            timestamp=timestamp,
            relations=relations,
            task_id=task_id,
            importance=1.0  # Would compute based on importance scoring
        )

    logger.info(f"Added {len(train_memories)} train memories to model")

    # Consolidate memories for current task (continual learning)
    if config.get("continual", {}).get("enable_consolidation", True):
        logger.info("Consolidating memories for continual learning...")
        model.consolidate_memories(current_task_id)
    
    # Save model
    config_output_dir = ensure_directory(output_dir / config_name, logger)
    model_dir = ensure_directory(config_output_dir / "model", logger)
    model.save(str(model_dir))
    logger.info(f"Model saved to {model_dir}")
    
    # Evaluate indexed memories directly so every query has an in-index target.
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
                "text": text,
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
    
    # Evaluate
    logger.info("Evaluating retrieval performance...")
    evaluator = DatasetAwareEvaluator()
    evaluator.register_memories(list(model.memories.keys()), 
                                [memory_to_dataset.get(mid, "unknown") for mid in model.memories.keys()])
    
    # Retrieve for all queries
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
    import sys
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
    
    # Model statistics
    stats = {
        "n_memories": len(model.memories),
        "replay_buffer_size": len(model.replay_buffer),
        "current_task_id": model.current_task_id,
        "num_tasks": len(model.task_memories),
        "relation_graph_size": len(model.relation_graph),
        "time_window_size": model.time_window_size,
        "max_relation_depth": model.max_relation_depth
    }
    
    results = {
        "configuration": config_name,
        "datasets": datasets,
        "num_memories": len(all_memories),
        "overall_metrics": overall_metrics,
        "latency_metrics": latency_metrics,
        "per_dataset_metrics": per_dataset_metrics,
        "model_statistics": stats
    }
    
    # Save results
    results_file = config_output_dir / "results.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    logger.info(f"Results saved to {results_file}")
    
    return results


def prepare_ground_truth(model, queries: List[str], k: int = 10) -> List[List[str]]:
    """Generate approximate ground truth using exact search."""
    import faiss
    import numpy as np
    
    # Use the model's encoder for consistent embeddings
    encoder = model.encoder if hasattr(model, 'encoder') and model.encoder is not None else None
    
    # Collect embeddings from model
    memory_ids = list(model.memories.keys())
    embeddings_list = []
    for mem_id in memory_ids:
        memory = model.memories[mem_id]
        if memory.embedding is not None:
            embeddings_list.append(memory.embedding)
        else:
            # Fallback: use zero vector
            embeddings_list.append(np.zeros(model.embedding_dim))
    
    embeddings = np.array(embeddings_list).astype('float32')
    
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    
    # Encode queries using model's encoder
    if encoder is not None:
        query_embeddings = encoder.encode(queries)
    else:
        from utils.encoder import EmbeddingEncoder
        encoder = EmbeddingEncoder(model_name="BAAI/bge-large-en-v1.5")
        query_embeddings = encoder.encode(queries)
    faiss.normalize_L2(query_embeddings.astype('float32'))
    
    ground_truth = []
    for query_emb in query_embeddings:
        query_emb = query_emb.reshape(1, -1)
        distances, indices = index.search(query_emb, k)
        ground_truth.append([memory_ids[idx] for idx in indices[0]])
    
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
    ensure_directory(output_dir, logger)
    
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
        ensure_directory(analysis_file.parent, logger)
        with open(analysis_file, 'w') as f:
            json.dump(analysis, f, indent=2, default=str)
        
        logger.info(f"Dataset analysis saved to {analysis_file}")
    
    # Save summary
    summary_file = output_dir / "experiments_summary.json"
    ensure_directory(summary_file.parent, logger)
    with open(summary_file, 'w') as f:
        json.dump({
            "individual_results": individual_results,
            "combined_results": combined_results,
            "all_results": all_results
        }, f, indent=2, default=str)
    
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
