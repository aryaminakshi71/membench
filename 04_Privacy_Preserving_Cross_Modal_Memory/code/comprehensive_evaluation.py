#!/usr/bin/env python3
"""
Comprehensive evaluation script for Project 1.
Includes baselines, metrics, ablation studies, and scale analysis.
"""

import argparse
import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional
import sys
import time

# Add paths
sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent.parent.parent / "shared_evaluation_framework"))

from models.privacy_cross_modal_memory_model import PrivacyPreservingCrossModalMemory
from utils.config_loader import load_config
from utils.logger import setup_logger
from utils.encoder import EmbeddingEncoder

# Import shared evaluation framework
from evaluation_metrics import (
    evaluate_retrieval_metrics,
    evaluate_latency,
    statistical_significance_test
)
from baseline_comparisons import compare_baselines
from ablation_studies import AblationStudy
from scale_analysis import ScaleAnalysis


def prepare_ground_truth_from_msmarco(
    queries: List[str],
    model: PrivacyPreservingCrossModalMemory,
    encoder: Optional[EmbeddingEncoder] = None,
    top_k: int = 10
) -> List[List[str]]:
    """
    Generate ground truth by using FAISS exact search.
    This is a proxy for ground truth when we don't have labeled data.
    """
    import faiss
    
    embeddings = model.embeddings.astype('float32')
    memory_ids = list(model.memories.keys())
    
    # Normalize embeddings
    faiss.normalize_L2(embeddings)
    
    # Build exact index
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    
    # Encode queries
    if encoder is None:
        encoder = EmbeddingEncoder()
    query_embeddings = encoder.encode(queries)
    faiss.normalize_L2(query_embeddings.astype('float32'))
    
    ground_truth = []
    for query_emb in query_embeddings:
        query_emb = query_emb.reshape(1, -1)
        distances, indices = index.search(query_emb, top_k)
        if len(indices) > 0 and len(indices[0]) > 0:
            ground_truth.append([memory_ids[idx] for idx in indices[0]])
        else:
            ground_truth.append([])  # Empty result if no matches
    
    return ground_truth


def run_baseline_comparison(
    model: PrivacyPreservingCrossModalMemory,
    queries: List[str],
    ground_truth: List[List[str]],
    encoder: Optional[EmbeddingEncoder] = None,
    k: int = 10,
    output_dir: Path = None
) -> Dict[str, Any]:
    """Run comprehensive baseline comparison."""
    logger = setup_logger("baseline_comparison")
    logger.info("Starting baseline comparison...")
    
    if encoder is None:
        encoder = EmbeddingEncoder()

    # Encode queries
    query_embeddings = encoder.encode(queries)
    embeddings = model.embeddings
    memory_ids = list(model.memories.keys())
    
    # Define our model's retrieval function
    def our_model_retrieve(query_emb, k):
        start = time.time()
        results = model.retrieve(np.asarray(query_emb, dtype="float32"), k=k)
        ids = [r[0] for r in results]
        scores = [r[1] for r in results]
        elapsed = time.time() - start
        return ids, scores, elapsed
    
    # Use shared framework
    try:
        results = compare_baselines(
            our_model_retrieve,
            embeddings,
            memory_ids,
            query_embeddings,
            ground_truth,
            k
        )
    except Exception as e:
        logger.error(f"Baseline comparison failed: {e}")
        # Fallback to simpler comparison
        results = run_simple_baseline_comparison(model, queries, ground_truth, encoder, k)
    
    # Save results
    if output_dir:
        output_file = output_dir / "baseline_comparison.json"
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        logger.info(f"Saved baseline comparison to {output_file}")
    
    return results


def run_simple_baseline_comparison(
    model: PrivacyPreservingCrossModalMemory,
    queries: List[str],
    ground_truth: List[List[str]],
    encoder: Optional[EmbeddingEncoder] = None,
    k: int = 10
) -> Dict[str, Any]:
    """Simplified baseline comparison if full framework fails."""
    import faiss
    
    results = {}
    embeddings = model.embeddings.astype('float32')
    memory_ids = list(model.memories.keys())
    faiss.normalize_L2(embeddings)
    
    if encoder is None:
        encoder = EmbeddingEncoder()

    # Our model
    our_retrieved = []
    our_times = []
    for query in queries:
        query_emb = encoder.encode([query])[0]
        start = time.time()
        retrieved = model.retrieve(query_emb, k=k)
        elapsed = time.time() - start
        our_retrieved.append([r[0] for r in retrieved])
        our_times.append(elapsed)
    
    our_metrics = evaluate_retrieval_metrics(our_retrieved, ground_truth)
    our_latency = evaluate_latency(our_times)
    results["our_model"] = {**our_metrics, **our_latency}
    
    # FAISS Flat
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    
    query_embeddings = encoder.encode(queries)
    faiss.normalize_L2(query_embeddings.astype('float32'))
    
    faiss_retrieved = []
    faiss_times = []
    for query_emb in query_embeddings:
        query_emb = query_emb.reshape(1, -1)
        start = time.time()
        distances, indices = index.search(query_emb, k)
        elapsed = time.time() - start
        if len(indices) > 0 and len(indices[0]) > 0:
            faiss_retrieved.append([memory_ids[idx] for idx in indices[0]])
        else:
            faiss_retrieved.append([])  # Empty result if no matches
        faiss_times.append(elapsed)
    
    faiss_metrics = evaluate_retrieval_metrics(faiss_retrieved, ground_truth)
    faiss_latency = evaluate_latency(faiss_times)
    results["faiss_flat"] = {**faiss_metrics, **faiss_latency}
    
    return results


def run_ablation_study(
    base_config: Dict[str, Any],
    model_builder_func,
    queries: List[str],
    ground_truth: List[List[str]],
    output_dir: Path = None
) -> Dict[str, Any]:
    """Run ablation study on key components."""
    logger = setup_logger("ablation_study")
    logger.info("Starting ablation study...")
    
    ablation = AblationStudy(base_config)
    
    # Define components to ablate
    components = {
        "use_lsh": [True, False],
        "use_bloom": [True, False],
        "n_pyramid_levels": [1, 2, 4],
        "uncertainty_method": ["ensemble", "distance", "none"]
    }
    
    def experiment_func(config):
        # Build model with config
        model = model_builder_func(config)
        model.build_index()
        
        # Evaluate
        retrieved = []
        for query in queries:
            results = model.retrieve(query, k=10)
            retrieved.append([r[0] for r in results])
        
        metrics = evaluate_retrieval_metrics(retrieved, ground_truth)
        return metrics
    
    results = ablation.run_ablation(experiment_func, components, "component_ablation")
    
    # Analyze results
    analysis = ablation.analyze_results("component_ablation")
    
    # Save
    if output_dir:
        ablation.save_results(output_dir / "ablation_results.json")
        with open(output_dir / "ablation_analysis.json", 'w') as f:
            json.dump(analysis, f, indent=2, default=str)
    
    return {**results, "analysis": analysis}


def run_scale_analysis(
    model_builder_func,
    queries: List[str],
    scales: List[int] = [1000, 10000, 50000, 100000],
    output_dir: Path = None
) -> Dict[str, Any]:
    """Run scale analysis at different corpus sizes."""
    logger = setup_logger("scale_analysis")
    logger.info("Starting scale analysis...")
    
    scale_analysis = ScaleAnalysis()
    
    def scale_generator(scale):
        # Generate subset of data for given scale
        # This would need to be implemented based on your data structure
        return {"scale": scale}
    
    def experiment_func(scale_data, scale):
        # Build model at this scale
        config = {"max_memories": scale}
        model = model_builder_func(config)
        model.build_index()
        
        # Measure retrieval time
        times = []
        for query in queries[:10]:  # Use subset of queries
            start = time.time()
            _ = model.retrieve(query, k=10)
            times.append(time.time() - start)
        
        return {
            "mean_retrieval_time": np.mean(times),
            "index_size": len(model.memories),
            "index_build_time": 0  # Would need to track this
        }
    
    results = scale_analysis.run_scale_experiment(
        experiment_func,
        scales,
        scale_generator,
        "scale_analysis"
    )
    
    # Analyze scaling
    analysis = scale_analysis.analyze_scaling("scale_analysis")
    
    # Save
    if output_dir:
        scale_analysis.save_results(output_dir / "scale_analysis.json")
        with open(output_dir / "scale_analysis_summary.json", 'w') as f:
            json.dump(analysis, f, indent=2, default=str)
    
    return {**results, "analysis": analysis}


def main():
    parser = argparse.ArgumentParser(description="Comprehensive evaluation for Project 4")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--model_path", type=str, help="Path to saved model")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--queries", type=str, nargs="+",
                       default=["What is machine learning?", "Tell me about AI"],
                       help="Test queries")
    parser.add_argument("--output_dir", type=str, default="../results/evaluation")
    parser.add_argument("--run_baselines", action="store_true", help="Run baseline comparison")
    parser.add_argument("--run_ablation", action="store_true", help="Run ablation study")
    parser.add_argument("--run_scale", action="store_true", help="Run scale analysis")
    parser.add_argument("--all", action="store_true", help="Run all evaluations")

    args = parser.parse_args()

    # Set random seed for reproducibility
    from utils.seeds import set_seed
    set_seed(args.seed)

    logger = setup_logger("comprehensive_evaluation")
    logger.info(f"Using random seed: {args.seed}")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load config
    config = load_config(args.config)

    # Initialize encoder and model
    from utils.encoder import EmbeddingEncoder
    from models.privacy_cross_modal_memory_model import PrivacyPreservingCrossModalMemory

    encoder = EmbeddingEncoder(model_name=config.get("models", {}).get("embedding", "BAAI/bge-large-en-v1.5"))
    text_dim = config.get("models", {}).get("text_dim", 768)
    image_dim = config.get("models", {}).get("image_dim", 512)
    fused_dim = config.get("models", {}).get("fused_dim", 768)
    epsilon = float(config.get("privacy", {}).get("epsilon", 1.0))
    delta = float(config.get("privacy", {}).get("delta", 1e-5))
    model = PrivacyPreservingCrossModalMemory(
        text_dim=text_dim,
        image_dim=image_dim,
        fused_dim=fused_dim,
        epsilon=epsilon,
        delta=delta,
        fusion_method=config.get("cross_modal", {}).get("fusion_method", "attention")
    )

    # Generate synthetic memories for evaluation
    logger.info("Generating synthetic memories for evaluation...")
    synthetic_queries = [
        "What is machine learning?",
        "Tell me about artificial intelligence",
        "How does memory retrieval work?",
        "What are neural networks?",
        "Explain deep learning concepts",
        "What is natural language processing?",
        "How do transformers work?",
        "Explain attention mechanisms",
        "What are language models?",
        "How does BERT work?"
    ]
    for i, query in enumerate(synthetic_queries):
        emb = encoder.encode([query])[0]
        model.add_memory(memory_id=f"synthetic_{i}", text=query, text_embedding=emb)
    logger.info(f"Added {len(synthetic_queries)} memories to model")

    # Prepare ground truth
    logger.info("Preparing ground truth...")
    query_embeddings = encoder.encode(args.queries)

    # Get all memory embeddings
    if hasattr(model, 'memories') and model.memories:
        memory_ids = list(model.memories.keys())
        memory_texts = []
        for mid in memory_ids:
            mem = model.memories[mid]
            if hasattr(mem, 'text'):
                memory_texts.append(mem.text)
            elif isinstance(mem, dict) and 'text' in mem:
                memory_texts.append(mem['text'])
            else:
                memory_texts.append(str(mem))

        memory_embeddings = encoder.encode(memory_texts)

        # Generate ground truth
        ground_truth = []
        import numpy as np
        for query_emb in query_embeddings:
            similarities = np.dot(memory_embeddings, query_emb) / (np.linalg.norm(memory_embeddings, axis=1) * np.linalg.norm(query_emb) + 1e-10)
            top_k_indices = np.argsort(similarities)[-10:][::-1]
            ground_truth.append([memory_ids[idx] for idx in top_k_indices])
    else:
        logger.warning("Model has no memories. Using empty ground truth.")
        ground_truth = [[] for _ in args.queries]
    
    results = {}
    
    # Run baseline comparison
    if args.run_baselines or args.all:
        logger.info("=" * 80)
        logger.info("RUNNING BASELINE COMPARISON")
        logger.info("=" * 80)
        baseline_results = run_baseline_comparison(
            model, args.queries, ground_truth, encoder=encoder, output_dir=output_dir
        )
        results["baselines"] = baseline_results
    
    # Run ablation study
    if args.run_ablation or args.all:
        logger.info("=" * 80)
        logger.info("RUNNING ABLATION STUDY")
        logger.info("=" * 80)
        def model_builder(cfg):
            privacy_model = PrivacyPreservingCrossModalMemory(
                text_dim=text_dim,
                image_dim=image_dim,
                fused_dim=fused_dim,
                epsilon=float(cfg.get("privacy", {}).get("epsilon", epsilon)),
                delta=float(cfg.get("privacy", {}).get("delta", delta)),
                fusion_method=cfg.get("cross_modal", {}).get("fusion_method", "attention"),
            )

            class PrivacyModelAdapter:
                def __init__(self, inner_model, text_encoder):
                    self.inner_model = inner_model
                    self.encoder = text_encoder
                    self.memories = inner_model.memories

                def build_index(self):
                    return None

                def retrieve(self, query, k=10):
                    if isinstance(query, str):
                        query_embedding = self.encoder.encode([query])[0]
                    else:
                        query_embedding = np.asarray(query, dtype="float32")
                    return self.inner_model.retrieve(query_embedding, k=k)

            return PrivacyModelAdapter(privacy_model, encoder)
        
        ablation_results = run_ablation_study(
            config, model_builder, args.queries, ground_truth, output_dir=output_dir
        )
        results["ablation"] = ablation_results
    
    # Run scale analysis
    if args.run_scale or args.all:
        logger.info("=" * 80)
        logger.info("RUNNING SCALE ANALYSIS")
        logger.info("=" * 80)
        def model_builder(cfg):
            privacy_model = PrivacyPreservingCrossModalMemory(
                text_dim=text_dim,
                image_dim=image_dim,
                fused_dim=fused_dim,
                epsilon=float(cfg.get("privacy", {}).get("epsilon", epsilon)),
                delta=float(cfg.get("privacy", {}).get("delta", delta)),
                fusion_method=cfg.get("cross_modal", {}).get("fusion_method", "attention"),
            )

            class PrivacyModelAdapter:
                def __init__(self, inner_model, text_encoder):
                    self.inner_model = inner_model
                    self.encoder = text_encoder
                    self.memories = inner_model.memories

                def build_index(self):
                    return None

                def retrieve(self, query, k=10):
                    if isinstance(query, str):
                        query_embedding = self.encoder.encode([query])[0]
                    else:
                        query_embedding = np.asarray(query, dtype="float32")
                    return self.inner_model.retrieve(query_embedding, k=k)

            return PrivacyModelAdapter(privacy_model, encoder)
        
        scale_results = run_scale_analysis(
            model_builder, args.queries, output_dir=output_dir
        )
        results["scale_analysis"] = scale_results
    
    # Save summary
    summary_file = output_dir / "evaluation_summary.json"
    with open(summary_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    logger.info(f"Evaluation complete! Results saved to {output_dir}")
    logger.info(f"Summary saved to {summary_file}")


if __name__ == "__main__":
    main()
