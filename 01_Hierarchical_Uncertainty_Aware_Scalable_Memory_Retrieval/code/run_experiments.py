#!/usr/bin/env python3
"""
Main experiment script for Hierarchical Uncertainty-Aware Scalable Memory Retrieval
"""

import argparse
import json
import numpy as np
from pathlib import Path
from typing import Optional
import sys

# Add code directory to path
sys.path.append(str(Path(__file__).parent))

from models.memory_model import HierarchicalUncertaintyMemoryModel
from utils.config_loader import load_config
from utils.data_loader import load_dataset_from_path, prepare_retrieval_dataset
from utils.logger import setup_logger
from evaluation.evaluate_retrieval import evaluate_all


def run_baseline_experiments(config: dict, logger):
    """Run baseline comparison experiments."""
    logger.info("Running baseline experiments...")
    # TODO: Implement baseline comparisons
    pass


def run_main_experiments(config: dict, logger, output_dir: Optional[Path] = None):
    """Run main experiments with resume capability."""
    if output_dir is None:
        output_dir = Path("results")
    else:
        output_dir = Path(output_dir)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = output_dir / "model"
    
    logger.info("Running main experiments...")
    logger.info(f"📂 Checking for saved model at: {model_dir}")
    logger.info(f"📂 Model config exists: {(model_dir / 'config.json').exists()}")
    logger.info(f"📂 Model memories exists: {(model_dir / 'memories.json').exists()}")
    
    # Check if model already exists (resume mode)
    config_file = model_dir / "config.json"
    memories_file = model_dir / "memories.json"
    embeddings_file = model_dir / "embeddings.npy"
    
    if config_file.exists():
        logger.info(f"📂 Found existing model at {model_dir}")
        logger.info(f"📂 Config exists: {config_file.exists()}")
        logger.info(f"📂 Memories file exists: {memories_file.exists()}")
        logger.info(f"📂 Embeddings file exists: {embeddings_file.exists()}")
        logger.info("🔄 Loading saved model (resume mode)...")
        try:
            model = HierarchicalUncertaintyMemoryModel.load(model_dir, config=config)
            logger.info(f"✅ Loaded model with {len(model.memories)} existing memories")
            if len(model.memories) == 0:
                logger.warning("⚠️  WARNING: Loaded model has 0 memories! This might indicate a load error.")
                logger.warning("⚠️  Will create new model instead.")
                raise ValueError("Loaded model has no memories")
            
            # Check if model only has sample data (too few memories for real experiment)
            # If it has < 100 memories, it's likely just sample data and we should reload
            min_memories_for_complete = config.get("experiment", {}).get("min_memories_for_complete", 100)
            if len(model.memories) < min_memories_for_complete:
                logger.warning(f"⚠️  Loaded model has only {len(model.memories)} memories (less than {min_memories_for_complete})")
                logger.warning("⚠️  This appears to be sample data only. Will reload datasets to complete experiment.")
                # Force reload by not skipping to testing
                skip_to_testing = False
            # Check if index is already built
            elif model.is_built:
                logger.info("✅ Index already built, skipping index building")
                # Model is fully loaded and ready - skip to testing
                skip_to_testing = True
            else:
                # Check if index files exist (might have been saved but not loaded)
                index_dir = model_dir / "hierarchical_index"
                if index_dir.exists():
                    level_files = list(index_dir.glob("level_*.index"))
                    if len(level_files) > 0:
                        logger.info(f"⚠️  Found {len(level_files)} saved index files, but index not loaded properly")
                        logger.info("⚠️  Will try to rebuild index (this may take a moment)...")
                    else:
                        logger.info("⚠️  Index not built yet, will build now...")
                else:
                    logger.info("⚠️  Index not built yet, will build now...")
                
                try:
                    model.build_index(
                        abstraction_method=config.get("hierarchical", {}).get("abstraction_method", "sampling"),
                        fit_uncertainty=True
                    )
                    # Save after building index
                    logger.info(f"💾 Saving model after index building...")
                    model.save(model_dir)
                    logger.info("✅ Model saved")
                    skip_to_testing = True
                except Exception as e:
                    import traceback
                    logger.error(f"❌ Failed to build index: {e}")
                    logger.error(traceback.format_exc())
                    logger.error("❌ Cannot continue without index. Please check the error above.")
                    raise
        except Exception as e:
            import traceback
            logger.warning(f"⚠️  Failed to load saved model: {e}")
            logger.warning(traceback.format_exc())
            logger.info("🆕 Creating new model...")
            model = HierarchicalUncertaintyMemoryModel(
                embedding_model=config["models"]["embedding"],
                n_pyramid_levels=config.get("hierarchical", {}).get("n_levels", 4),
                use_lsh=config.get("lsh", {}).get("enabled", True),
                use_bloom=config.get("bloom", {}).get("enabled", True),
                uncertainty_method=config.get("uncertainty", {}).get("method", "ensemble"),
                config=config
            )
            skip_to_testing = False
    else:
        logger.info(f"📂 No saved model found at {model_dir}")
        logger.info("🆕 Creating new model...")
        model = HierarchicalUncertaintyMemoryModel(
            embedding_model=config["models"]["embedding"],
            n_pyramid_levels=config.get("hierarchical", {}).get("n_levels", 4),
            use_lsh=config.get("lsh", {}).get("enabled", True),
            use_bloom=config.get("bloom", {}).get("enabled", True),
            uncertainty_method=config.get("uncertainty", {}).get("method", "ensemble"),
            config=config
        )
        skip_to_testing = False
    
    # Only load datasets if we need to add new memories
    if not skip_to_testing:
        # Load and prepare datasets
        logger.info("Loading and preparing datasets...")
        from load_and_prepare_data import prepare_all_datasets
        
        # Check for fast mode
        fast_mode = config.get("experiment", {}).get("fast_mode", False)
        max_per_dataset = config.get("experiment", {}).get("max_per_dataset", 10000)
        
        memories = prepare_all_datasets(config, fast_mode=fast_mode, max_per_dataset=max_per_dataset)
    else:
        # Model already loaded with memories - skip dataset loading
        memories = []
        logger.info("✅ Model already loaded with memories, skipping dataset loading")
    
    if not memories and not skip_to_testing:
        logger.error("=" * 80)
        logger.error("❌ ERROR: No datasets loaded!")
        logger.error("=" * 80)
        logger.error("The experiment requires real datasets to run.")
        logger.error("Please ensure datasets are downloaded before running experiments.")
        logger.error("")
        logger.error("To download datasets, run:")
        logger.error("  python ../dataset/download_datasets.py")
        logger.error("")
        logger.error("Or check that dataset paths in config.yaml are correct:")
        logger.error(f"  MS MARCO: {config.get('datasets', {}).get('ms_marco', 'NOT SET')}")
        logger.error(f"  NarrativeQA: {config.get('datasets', {}).get('narrativeqa', 'NOT SET')}")
        logger.error(f"  TriviaQA: {config.get('datasets', {}).get('triviaqa', 'NOT SET')}")
        logger.error(f"  Natural Questions: {config.get('datasets', {}).get('natural_questions', 'NOT SET')}")
        logger.error(f"  PersonaChat: {config.get('datasets', {}).get('persona_chat', 'NOT SET')}")
        logger.error("=" * 80)
        raise ValueError(
            "No datasets loaded. This experiment requires real datasets. "
            "Please download datasets using: python ../dataset/download_datasets.py"
        )
    
    # Only process memories if we're not skipping to testing
    if not skip_to_testing:
        # Filter out memories that are already in the model
        # Use text-based matching since IDs might differ between runs
        existing_memory_texts = {mem.text for mem in model.memories.values()}
        existing_memory_ids = set(model.memories.keys())
        
        # First try ID-based matching
        new_memories_by_id = [(mem_id, text) for mem_id, text in memories if mem_id not in existing_memory_ids]
        
        # Then also filter by text (in case IDs changed but text is same)
        new_memories = [(mem_id, text) for mem_id, text in new_memories_by_id if text not in existing_memory_texts]
        
        logger.info(f"📊 Model has {len(existing_memory_ids)} existing memories")
        logger.info(f"📊 Dataset has {len(memories)} total memories")
        logger.info(f"📊 After ID filtering: {len(new_memories_by_id)} new memories")
        logger.info(f"📊 After text filtering: {len(new_memories)} new memories to add")
        
        if len(new_memories) < len(memories):
            skipped = len(memories) - len(new_memories)
            logger.info(f"✅ Skipping {skipped} memories that are already in model")
        
        # Add only new memories in batches
        if new_memories:
            logger.info(f"Adding {len(new_memories)} new memories to model...")
            batch_size = config.get("experiment", {}).get("batch_size", 32)
            
            for i in range(0, len(new_memories), batch_size):
                batch = new_memories[i:i+batch_size]
                model.add_memories_batch(batch, compute_uncertainty=True)
                if (i // batch_size + 1) % 10 == 0:
                    logger.info(f"  Added {min(i+batch_size, len(new_memories))}/{len(new_memories)} new memories...")
            
            logger.info(f"✅ Added all {len(new_memories)} new memories")
            
            # Save model after adding memories (in case index building fails)
            logger.info(f"💾 Saving model after memory addition...")
            model.save(model_dir)
            logger.info("✅ Model saved")
        else:
            logger.info(f"✅ All {len(memories)} memories already in model, skipping addition")
        
        # Build index if not already built, or if we just added new memories
        # (need to rebuild to include new memories in index)
        should_build_index = False
        if not model.is_built:
            logger.info("Building hierarchical index...")
            should_build_index = True
        elif new_memories and len(new_memories) > 0:
            logger.info(f"Rebuilding hierarchical index to include {len(new_memories)} new memories...")
            model.is_built = False  # Force rebuild
            should_build_index = True
        else:
            logger.info("✅ Index already built with all memories, skipping rebuild")
        
        if should_build_index:
            try:
                model.build_index(
                    abstraction_method=config.get("hierarchical", {}).get("abstraction_method", "sampling"),
                    fit_uncertainty=True
                )
                # Save after successful index building
                logger.info(f"💾 Saving model after index building...")
                model.save(model_dir)
                logger.info("✅ Model saved")
            except Exception as e:
                logger.error(f"❌ Error building index: {e}")
                # Still save the model (memories are added, just index failed)
                logger.info(f"💾 Saving model (without index)...")
                model.save(model_dir)
                logger.info("✅ Model saved (index building will be retried on next run)")
                raise
    else:
        logger.info("✅ Index already built, skipping")
    
    # Print statistics
    stats = model.get_statistics()
    logger.info(f"\nModel statistics:")
    for key, value in stats.items():
        logger.info(f"  {key}: {value}")
    
    # Example retrieval tests
    logger.info("\n" + "=" * 80)
    logger.info("TESTING RETRIEVAL")
    logger.info("=" * 80)
    
    test_queries = [
        "What is machine learning?",
        "Tell me about artificial intelligence",
        "How does memory retrieval work?",
    ]
    
    retrieval_results = []
    for query in test_queries:
        logger.info(f"\nQuery: {query}")
        try:
            results = model.retrieve(query, k=5)
        except Exception as e:
            logger.error(f"❌ Retrieval failed for query '{query}': {e}")
            import traceback
            logger.error(traceback.format_exc())
            results = []
        
        if results is None:
            logger.warning(f"⚠️  No results returned for query '{query}'")
            results = []
        
        logger.info(f"Found {len(results)} results")
        logger.info("Top results:")
        
        query_results = {
            "query": query,
            "results": []
        }
        
        for i, (mem_id, similarity, uncertainty) in enumerate(results, 1):
            memory = model.get_memory(mem_id)
            logger.info(f"  {i}. {mem_id}: similarity={similarity:.4f}, uncertainty={uncertainty:.4f}")
            logger.info(f"     Text: {memory.text[:150]}...")
            
            query_results["results"].append({
                "rank": i,
                "memory_id": mem_id,
                "similarity": float(similarity),
                "uncertainty": float(uncertainty),
                "text_preview": memory.text[:200]
            })
        
        retrieval_results.append(query_results)
    
    # Save model at the end
    logger.info(f"\n💾 Saving model to {model_dir}...")
    model.save(model_dir)
    logger.info("✅ Model saved successfully")
    
    # Save statistics and results
    stats = model.get_statistics()
    
    # Convert numpy arrays to lists for JSON serialization
    def convert_numpy(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, dict):
            return {k: convert_numpy(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy(item) for item in obj]
        return obj
    
    stats_serializable = convert_numpy(stats)
    retrieval_results_serializable = convert_numpy(retrieval_results)
    
    with open(output_dir / "statistics.json", "w") as f:
        json.dump(stats_serializable, f, indent=2, default=str)
    
    with open(output_dir / "retrieval_results.json", "w") as f:
        json.dump(retrieval_results_serializable, f, indent=2, default=str)
    
    logger.info(f"✅ Results saved to {output_dir}")
    
    return model, retrieval_results


def run_ablation_experiments(config: dict, logger):
    """Run ablation studies."""
    logger.info("Running ablation experiments...")
    # TODO: Implement ablation studies
    pass


def main():
    parser = argparse.ArgumentParser(description='Run experiments')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to config file')
    parser.add_argument('--mode', type=str, choices=['baseline', 'main', 'ablation'],
                       default='main', help='Experiment mode')
    parser.add_argument('--output', type=str, default='results',
                       help='Output directory for results')
    args = parser.parse_args()
    
    # Setup logger
    logger = setup_logger("experiments", log_file=f"{args.output}/experiments.log")
    
    # Load configuration
    config = load_config(args.config)
    
    logger.info(f"Running {args.mode} experiments...")
    logger.info(f"Configuration loaded from {args.config}")
    
    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Run experiments based on mode
    if args.mode == 'baseline':
        run_baseline_experiments(config, logger)
    elif args.mode == 'main':
        model, retrieval_results = run_main_experiments(config, logger, output_dir)
        
        # Save everything
        logger.info("\n" + "=" * 80)
        logger.info("SAVING RESULTS")
        logger.info("=" * 80)
        
        # Save model
        model_save_dir = output_dir / "model"
        logger.info(f"Saving model to {model_save_dir}...")
        model.save(model_save_dir)
        logger.info("✅ Model saved")
        
        # Save statistics
        stats = model.get_statistics()
        
        # Convert numpy arrays to lists for JSON serialization
        def convert_numpy(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, dict):
                return {k: convert_numpy(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy(item) for item in obj]
            return obj
        
        stats_serializable = convert_numpy(stats)
        stats_file = output_dir / "statistics.json"
        with open(stats_file, "w") as f:
            json.dump(stats_serializable, f, indent=2, default=str)
        logger.info(f"✅ Statistics saved to {stats_file}")
        
        # Save retrieval results
        results_file = output_dir / "retrieval_results.json"
        with open(results_file, "w") as f:
            json.dump(retrieval_results, f, indent=2)
        logger.info(f"✅ Retrieval results saved to {results_file}")
        
        # Save experiment metadata
        metadata = {
            "experiment_mode": args.mode,
            "config_file": args.config,
            "timestamp": str(Path(__file__).stat().st_mtime),
            "model_config": {
                "embedding_model": config["models"]["embedding"],
                "n_pyramid_levels": config.get("hierarchical", {}).get("n_levels", 4),
                "uncertainty_method": config.get("uncertainty", {}).get("method", "ensemble"),
                "use_lsh": config.get("lsh", {}).get("enabled", True),
                "use_bloom": config.get("bloom", {}).get("enabled", True),
            },
            "statistics": stats,
            "n_test_queries": len(retrieval_results)
        }
        metadata_file = output_dir / "experiment_metadata.json"
        with open(metadata_file, "w") as f:
            json.dump(metadata, f, indent=2)
        logger.info(f"✅ Experiment metadata saved to {metadata_file}")
        
        logger.info("\n" + "=" * 80)
        logger.info("ALL RESULTS SAVED")
        logger.info("=" * 80)
        logger.info(f"Model: {model_save_dir}")
        logger.info(f"Statistics: {stats_file}")
        logger.info(f"Retrieval Results: {results_file}")
        logger.info(f"Metadata: {metadata_file}")
        logger.info(f"Logs: {output_dir}/experiments.log")
        
    elif args.mode == 'ablation':
        run_ablation_experiments(config, logger)
    
    logger.info("\n✅ Experiments completed!")


if __name__ == '__main__':
    main()
