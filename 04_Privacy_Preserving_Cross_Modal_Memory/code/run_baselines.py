#!/usr/bin/env python3
"""
Baseline comparison script.
Compares against standard vector search methods and existing systems.
"""

import numpy as np
import time
from pathlib import Path
import sys
import json

sys.path.append(str(Path(__file__).parent))

from models.memory_model import HierarchicalUncertaintyMemoryModel
from utils.config_loader import load_config
from utils.logger import setup_logger
from evaluation.evaluate_retrieval import evaluate_retrieval_accuracy, evaluate_efficiency


def baseline_faiss_flat(embeddings, query, k=10):
    """FAISS flat index baseline."""
    import faiss
    
    embeddings = embeddings.astype('float32')
    faiss.normalize_L2(embeddings)
    
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    
    query = query.astype('float32').reshape(1, -1)
    faiss.normalize_L2(query)
    
    start = time.time()
    distances, indices = index.search(query, k)
    elapsed = time.time() - start
    
    return indices[0], distances[0], elapsed


def baseline_faiss_ivf(embeddings, query, k=10):
    """FAISS IVF index baseline."""
    import faiss
    
    embeddings = embeddings.astype('float32')
    faiss.normalize_L2(embeddings)
    
    nlist = min(100, len(embeddings) // 10)
    quantizer = faiss.IndexFlatIP(embeddings.shape[1])
    index = faiss.IndexIVFFlat(quantizer, embeddings.shape[1], nlist)
    index.train(embeddings)
    index.add(embeddings)
    
    query = query.astype('float32').reshape(1, -1)
    faiss.normalize_L2(query)
    
    start = time.time()
    distances, indices = index.search(query, k)
    elapsed = time.time() - start
    
    return indices[0], distances[0], elapsed


def baseline_faiss_hnsw(embeddings, query, k=10):
    """FAISS HNSW index baseline."""
    import faiss
    
    embeddings = embeddings.astype('float32')
    faiss.normalize_L2(embeddings)
    
    index = faiss.IndexHNSWFlat(embeddings.shape[1], 32)
    index.add(embeddings)
    
    query = query.astype('float32').reshape(1, -1)
    faiss.normalize_L2(query)
    
    start = time.time()
    distances, indices = index.search(query, k)
    elapsed = time.time() - start
    
    return indices[0], distances[0], elapsed


def compare_baselines(
    model: HierarchicalUncertaintyMemoryModel,
    queries: list,
    ground_truth: list,
    k: int = 10
) -> dict:
    """
    Compare our model against baselines.
    
    Args:
        model: Our memory model
        queries: List of query texts
        ground_truth: List of lists of relevant memory IDs
        k: Number of results
        
    Returns:
        Dictionary of comparison results
    """
    logger = setup_logger("baselines")
    logger.info("Running baseline comparisons...")
    
    results = {}
    
    # Get embeddings
    embeddings = model.embeddings
    memory_ids = list(model.memories.keys())
    
    # Encode queries
    query_embeddings = model.encoder.encode(queries)
    
    # Our model
    logger.info("Evaluating our model...")
    our_times = []
    our_results = []
    
    for query, query_emb in zip(queries, query_embeddings):
        start = time.time()
        retrieved = model.retrieve(query, k=k)
        elapsed = time.time() - start
        our_times.append(elapsed)
        our_results.append([r[0] for r in retrieved])
    
    results["our_model"] = {
        "mean_time": np.mean(our_times),
        "std_time": np.std(our_times),
        "queries_per_second": 1.0 / np.mean(our_times) if np.mean(our_times) > 0 else 0.0
    }
    
    # FAISS Flat
    logger.info("Evaluating FAISS Flat...")
    faiss_flat_times = []
    for query_emb in query_embeddings:
        _, _, elapsed = baseline_faiss_flat(embeddings, query_emb, k)
        faiss_flat_times.append(elapsed)
    
    results["faiss_flat"] = {
        "mean_time": np.mean(faiss_flat_times),
        "std_time": np.std(faiss_flat_times),
        "queries_per_second": 1.0 / np.mean(faiss_flat_times) if np.mean(faiss_flat_times) > 0 else 0.0
    }
    
    # FAISS IVF
    logger.info("Evaluating FAISS IVF...")
    faiss_ivf_times = []
    for query_emb in query_embeddings:
        _, _, elapsed = baseline_faiss_ivf(embeddings, query_emb, k)
        faiss_ivf_times.append(elapsed)
    
    results["faiss_ivf"] = {
        "mean_time": np.mean(faiss_ivf_times),
        "std_time": np.std(faiss_ivf_times),
        "queries_per_second": 1.0 / np.mean(faiss_ivf_times) if np.mean(faiss_ivf_times) > 0 else 0.0
    }
    
    # FAISS HNSW
    logger.info("Evaluating FAISS HNSW...")
    faiss_hnsw_times = []
    for query_emb in query_embeddings:
        _, _, elapsed = baseline_faiss_hnsw(embeddings, query_emb, k)
        faiss_hnsw_times.append(elapsed)
    
    results["faiss_hnsw"] = {
        "mean_time": np.mean(faiss_hnsw_times),
        "std_time": np.std(faiss_hnsw_times),
        "queries_per_second": 1.0 / np.mean(faiss_hnsw_times) if np.mean(faiss_hnsw_times) > 0 else 0.0
    }
    
    # Print comparison
    logger.info("\n" + "=" * 70)
    logger.info("Baseline Comparison Results")
    logger.info("=" * 70)
    for method, metrics in results.items():
        logger.info(f"{method}:")
        logger.info(f"  Mean time: {metrics['mean_time']*1000:.2f}ms")
        logger.info(f"  Queries/sec: {metrics['queries_per_second']:.2f}")
    logger.info("=" * 70)
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run baseline comparisons")
    parser.add_argument("--config", type=str, default="code/config.yaml")
    parser.add_argument("--output", type=str, default="results/baselines.json")
    
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Initialize model and load data
    # (This would be implemented based on your data loading)
    # model = HierarchicalUncertaintyMemoryModel(config=config)
    # queries = [...]
    # ground_truth = [...]
    
    # results = compare_baselines(model, queries, ground_truth)
    
    # Save results
    # output_path = Path(args.output)
    # output_path.parent.mkdir(parents=True, exist_ok=True)
    # with open(output_path, 'w') as f:
    #     json.dump(results, f, indent=2)
    
    print("Baseline comparison script ready. Implement data loading based on your needs.")
