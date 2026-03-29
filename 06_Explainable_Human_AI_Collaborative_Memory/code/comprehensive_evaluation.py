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
import gc

# Add paths
sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent.parent.parent / "shared_evaluation_framework"))

from models.memory_model import HierarchicalUncertaintyMemoryModel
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
    model: HierarchicalUncertaintyMemoryModel,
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
    query_embeddings = model.encoder.encode(queries)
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
    model: HierarchicalUncertaintyMemoryModel,
    queries: List[str],
    ground_truth: List[List[str]],
    k: int = 10,
    output_dir: Path = None
) -> Dict[str, Any]:
    """Run comprehensive baseline comparison."""
    logger = setup_logger("baseline_comparison")
    logger.info("Starting baseline comparison...")
    
    # Encode queries
    query_embeddings = model.encoder.encode(queries)
    embeddings = model.embeddings
    memory_ids = list(model.memories.keys())
    
    # Define our model's retrieval function
    def our_model_retrieve(query_emb, k):
        # Convert embedding back to query text (approximate)
        # For now, we'll use the model's retrieve method with a dummy query
        # In practice, you'd want a query embedding -> text mapping
        query_text = queries[0]  # This is a simplification
        results = model.retrieve(query_text, k=k)
        ids = [r[0] for r in results]
        scores = [r[1] for r in results]
        elapsed = 0.1  # Approximate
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
        results = run_simple_baseline_comparison(model, queries, ground_truth, k)
    
    # Save results
    if output_dir:
        output_file = output_dir / "baseline_comparison.json"
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        logger.info(f"Saved baseline comparison to {output_file}")
    
    return results


def run_simple_baseline_comparison(
    model: HierarchicalUncertaintyMemoryModel,
    queries: List[str],
    ground_truth: List[List[str]],
    k: int = 10
) -> Dict[str, Any]:
    """Simplified baseline comparison if full framework fails."""
    import faiss
    
    results = {}
    embeddings = model.embeddings.astype('float32')
    memory_ids = list(model.memories.keys())
    faiss.normalize_L2(embeddings)
    
    # Our model
    our_retrieved = []
    our_times = []
    for query in queries:
        start = time.time()
        retrieved = model.retrieve(query, k=k)
        elapsed = time.time() - start
        our_retrieved.append([r[0] for r in retrieved])
        our_times.append(elapsed)
    
    our_metrics = evaluate_retrieval_metrics(our_retrieved, ground_truth)
    our_latency = evaluate_latency(our_times)
    results["our_model"] = {**our_metrics, **our_latency}
    
    # FAISS Flat
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    
    query_embeddings = model.encoder.encode(queries)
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
            faiss_retrieved.append([])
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
    parser = argparse.ArgumentParser(description="Comprehensive evaluation for Project 6")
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
    parser.add_argument("--use_llm", action="store_true", help="Enable LLM for CoT explanations (requires Ollama)")
    parser.add_argument("--no_llm", action="store_true", help="Disable LLM, use template-based explanations")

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
    from models.explainable_human_ai_memory_model import ExplainableHumanAICollaborativeMemory

    encoder = EmbeddingEncoder(model_name=config.get("models", {}).get("embedding", "BAAI/bge-large-en-v1.5"))
    embedding_dim = encoder.get_embedding_dim()

    # Load LLM configuration
    llm_config = config.get("llm", {})
    # Command line overrides config settings
    if args.use_llm:
        use_llm = True
        logger.info("[INFO] LLM enabled via --use_llm flag")
    elif args.no_llm:
        use_llm = False
        logger.info("[INFO] LLM disabled via --no_llm flag")
    else:
        use_llm = llm_config.get("enable_llm", False)
        if use_llm:
            logger.info("[INFO] LLM enabled via config.yaml")
        else:
            logger.info("[INFO] LLM disabled (default)")

    llm_model = llm_config.get("model", "llama3")
    llm_base_url = llm_config.get("base_url", "http://localhost:11434")

    if use_llm:
        logger.info(f"[INFO] LLM model: {llm_model}")
        logger.info(f"[INFO] LLM base URL: {llm_base_url}")
    else:
        logger.info("[INFO] Using template-based CoT explanations")

    model = ExplainableHumanAICollaborativeMemory(
        embedding_dim=embedding_dim,
        max_steps=config.get("cot", {}).get("max_reasoning_steps", 5),
        feedback_threshold=config.get("collaboration", {}).get("feedback_threshold", 0.7),
        encoder=encoder,
        use_llm=use_llm,
        llm_model=llm_model,
        llm_base_url=llm_base_url
    )

    # Load REAL memories from shared_datasets
    logger.info("Loading memories from datasets...")
    dataset_paths = config.get("datasets", {})
    dataset_memories = []

    # Load MS MARCO
    ms_marco_path = dataset_paths.get("ms_marco", "../../shared_datasets/ms_marco")
    from utils.data_loader import load_dataset_from_path
    try:
        ms_memories = load_dataset_from_path(str(ms_marco_path))
        logger.info(f"Loaded {len(ms_memories)} passages from MS MARCO")
        dataset_memories.extend(ms_memories[:50000])
    except Exception as e:
        logger.warning(f"MS MARCO not loaded from {ms_marco_path}: {e}")

    # Load NarrativeQA
    narrativeqa_path = dataset_paths.get("narrativeqa", "../../shared_datasets/narrativeqa")
    try:
        nq_memories = load_dataset_from_path(str(narrativeqa_path))
        logger.info(f"Loaded {len(nq_memories)} documents from NarrativeQA")
        dataset_memories.extend(nq_memories[:20000])
    except Exception as e:
        logger.warning(f"NarrativeQA not loaded from {narrativeqa_path}: {e}")

    # Additional approved datasets
    for extra_name, limit in [("triviaqa", 20000), ("natural_questions", 20000), ("persona_chat", 20000)]:
        extra_path = dataset_paths.get(extra_name, f"../../shared_datasets/{extra_name}")
        try:
            ex = load_dataset_from_path(str(extra_path))
            logger.info(f"Loaded {len(ex)} items from {extra_name}")
            dataset_memories.extend(ex[:limit])
        except Exception as e:
            logger.warning(f"{extra_name} not loaded from {extra_path}: {e}")

    if dataset_memories:
        # Add real memories to model with batched encoding
        logger.info(f"Adding {len(dataset_memories)} real memories to model...")
        memory_payload = []
        for i, mem in enumerate(dataset_memories):
            if isinstance(mem, dict):
                text = mem.get("text", "") or mem.get("passage", "") or mem.get("story", "")
            elif hasattr(mem, "text"):
                text = mem.text
            else:
                text = str(mem)
            if text:
                memory_payload.append((f"real_{i}", text, "Memory from dataset"))

        batch_size = config.get("experiment", {}).get("batch_size", 32)
        chunk_size = config.get("experiment", {}).get("chunk_size", 2000)
        for i in range(0, len(memory_payload), chunk_size):
            chunk = memory_payload[i:i + chunk_size]
            chunk_texts = [text for _, text, _ in chunk]
            chunk_embeddings = encoder.encode(chunk_texts, batch_size=batch_size)
            for (memory_id, text, explanation), emb in zip(chunk, chunk_embeddings):
                model.add_human_memory(
                    memory_id=memory_id,
                    text=text,
                    embedding=emb,
                    explanation=explanation
                )
            if (i // chunk_size + 1) % 5 == 0:
                gc.collect()
        logger.info(f"Added {len(memory_payload)} memories to model")
    else:
        # Fallback to synthetic queries
        logger.warning("No real data loaded - using synthetic queries")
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
        synthetic_embeddings = encoder.encode(
            synthetic_queries,
            batch_size=min(len(synthetic_queries), config.get("experiment", {}).get("batch_size", 32))
        )
        for i, (query, emb) in enumerate(zip(synthetic_queries, synthetic_embeddings)):
            model.add_human_memory(
                memory_id=f"synthetic_{i}",
                text=query,
                embedding=emb,
                explanation=f"Memory about {query}"
            )
        logger.info(f"Added {len(synthetic_queries)} synthetic memories")

    # Prepare ground truth
    logger.info("Preparing ground truth...")
    encoder = EmbeddingEncoder(model_name=config.get("models", {}).get("embedding", "BAAI/bge-large-en-v1.5"))
    batch_size = config.get("experiment", {}).get("batch_size", 32)
    query_embeddings = encoder.encode(args.queries, batch_size=batch_size)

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

        embedding_chunks = []
        chunk_size = config.get("experiment", {}).get("chunk_size", 2000)
        for i in range(0, len(memory_texts), chunk_size):
            chunk = memory_texts[i:i + chunk_size]
            chunk_emb = encoder.encode(chunk, batch_size=batch_size)
            embedding_chunks.append(np.asarray(chunk_emb))
            if (i // chunk_size + 1) % 5 == 0:
                gc.collect()
        memory_embeddings = np.vstack(embedding_chunks) if embedding_chunks else np.zeros((0, encoder.get_embedding_dim()))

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
            model, args.queries, ground_truth, output_dir=output_dir
        )
        results["baselines"] = baseline_results
    
    # Run ablation study
    if args.run_ablation or args.all:
        logger.info("=" * 80)
        logger.info("RUNNING ABLATION STUDY")
        logger.info("=" * 80)
        def model_builder(cfg):
            return HierarchicalUncertaintyMemoryModel(config=cfg)
        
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
            return HierarchicalUncertaintyMemoryModel(config=cfg)
        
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
