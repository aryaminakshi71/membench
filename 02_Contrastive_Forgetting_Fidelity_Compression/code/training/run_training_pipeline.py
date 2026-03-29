"""
Complete Training Pipeline
Runs all 4 steps of the training process:
1. Data Preparation
2. Contrastive Learning
3. Evaluation
4. Iterative Refinement
"""

import argparse
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))

from training.data_preparation import ImportanceDataPreparator, simulate_access_patterns
from training.train_importance_model import main as train_main
from training.evaluate_model import main as eval_main
from training.iterative_refinement import main as refine_main
from utils.logger import setup_logger
from utils.config_loader import load_config
from utils.encoder import EmbeddingEncoder
from utils.data_loader import prepare_memories
from models.forgetting_model import ContrastiveForgettingModel
import gc
import json
import numpy as np


def step1_data_preparation(config, output_dir):
    """Step 1: Prepare training data."""
    print("\n" + "="*60)
    print("STEP 1: DATA PREPARATION")
    print("="*60)
    
    logger = setup_logger("pipeline", log_file=str(output_dir / "pipeline.log"))
    logger.info("Step 1: Preparing training data...")
    
    # Load memories
    import os as _os
    from pathlib import Path as _Path
    dataset_paths = config.get("datasets", {})
    if not dataset_paths:
        _shared = _os.environ.get("LLMRESEARCH_SHARED_DATASETS_DIR", "")
        _ds = _os.environ.get("DATASET", "")
        if _shared and _ds:
            # Resolve known cluster path aliases
            _DS_ALIAS = {"personachat": "persona_chat", "persona-chat": "persona_chat",
                          "msmarco": "ms_marco", "all_idb": "ALL_IDB Dataset",
                          "blood_cell_all": "Blood cell Cancer [ALL]", "aml": "aml_data",
                          "multi_cancer": "Multi Cancer"}
            _resolved = _DS_ALIAS.get(_ds, _ds)
            _ds_dir = _Path(_shared) / (_resolved if (_Path(_shared) / _resolved).exists() else _ds)
            dataset_paths = {_ds: str(_ds_dir)}
        elif _shared:
            _defaults = ["ms_marco", "narrativeqa", "natural_questions", "triviaqa", "persona_chat"]
            dataset_paths = {ds: str(_Path(_shared) / ds) for ds in _defaults if (_Path(_shared) / ds).exists()}
    all_memories = []

    for dataset_name, dataset_path in dataset_paths.items():
        logger.info(f"Loading {dataset_name} from {dataset_path}...")
        memories = prepare_memories(dataset_path)
        all_memories.extend(memories)
        logger.info(f"Loaded {len(memories)} memories from {dataset_name}")

    if not all_memories:
        logger.warning("No memories loaded — cannot prepare training data. Check LLMRESEARCH_SHARED_DATASETS_DIR.")
        return None

    # Encode memories
    logger.info(f"Encoding {len(all_memories)} memories...")
    embedding_model = config.get("models", {}).get("embedding", "BAAI/bge-large-en-v1.5")
    encoder = EmbeddingEncoder(model_name=embedding_model)
    texts = [text for _, text in all_memories]
    embeddings = encoder.encode(texts, batch_size=config.get("experiment", {}).get("batch_size", 32))
    
    # Create memory mapping
    memory_to_index = {mem_id: idx for idx, (mem_id, _) in enumerate(all_memories)}
    memories_dict = {mem_id: {"text": text} for mem_id, text in all_memories}
    
    # Simulate access patterns (in real scenario, use actual access logs)
    logger.info("Simulating access patterns...")
    access_counts, last_accessed = simulate_access_patterns(memories_dict)
    
    # Prepare training data
    preparator = ImportanceDataPreparator()
    training_samples, stats = preparator.prepare_training_data(
        memories_dict,
        embeddings,
        memory_to_index,
        access_counts,
        last_accessed
    )
    
    # Save training data
    training_data_path = output_dir / "training_data.json"
    preparator.save_training_data(training_samples, training_data_path, stats)
    
    logger.info(f"✅ Step 1 complete: {len(training_samples)} training samples prepared")
    return training_data_path


def step2_training(config, training_data_path, output_dir):
    """Step 2: Train the model."""
    print("\n" + "="*60)
    print("STEP 2: CONTRASTIVE LEARNING")
    print("="*60)
    
    import sys
    import os
    from pathlib import Path
    
    # Convert to absolute path before changing directory
    training_data_path = Path(training_data_path).resolve()
    output_dir = Path(output_dir).resolve()
    
    # Ensure output directory exists
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Set up arguments for training script
    sys.argv = [
        "train_importance_model.py",
        "--config", "config.yaml",
        "--training-data", str(training_data_path),
        "--output", str(output_dir / "trained_model"),
        "--epochs", str(config.get("experiment", {}).get("num_epochs", 10)),
        "--batch-size", str(config.get("experiment", {}).get("batch_size", 32)),
        "--learning-rate", str(config.get("experiment", {}).get("learning_rate", 1e-4)),
        "--use-contrastive"
    ]
    
    # Change to code directory
    original_dir = os.getcwd()
    os.chdir(Path(__file__).parent)
    
    try:
        from training.train_importance_model import main
        main()
    finally:
        os.chdir(original_dir)
    
    print("✅ Step 2 complete: Model trained")
    return output_dir / "trained_model"


def step3_evaluation(config, model_path, training_data_path, output_dir):
    """Step 3: Evaluate the model."""
    print("\n" + "="*60)
    print("STEP 3: EVALUATION")
    print("="*60)
    
    import sys
    import os
    
    # Set up arguments for evaluation script
    sys.argv = [
        "evaluate_model.py",
        "--config", "config.yaml",
        "--model", str(model_path),
        "--test-data", str(training_data_path),
        "--output", str(output_dir / "evaluation.json")
    ]
    
    # Change to code directory
    original_dir = os.getcwd()
    os.chdir(Path(__file__).parent)
    
    try:
        from training.evaluate_model import main
        main()
    finally:
        os.chdir(original_dir)
    
    print("✅ Step 3 complete: Model evaluated")
    return output_dir / "evaluation.json"


def step4_refinement(config, model_path, output_dir, optimize=False):
    """Step 4: Iterative refinement."""
    print("\n" + "="*60)
    print("STEP 4: ITERATIVE REFINEMENT")
    print("="*60)
    
    import sys
    import os
    
    # Set up arguments for refinement script
    sys.argv = [
        "iterative_refinement.py",
        "--config", "config.yaml",
        "--model", str(model_path),
        "--output", str(output_dir / "selective_compression.json")
    ]
    
    if optimize:
        sys.argv.append("--optimize")
    
    # Change to code directory
    original_dir = os.getcwd()
    os.chdir(Path(__file__).parent)
    
    try:
        from training.iterative_refinement import main
        main()
    finally:
        os.chdir(original_dir)
    
    print("✅ Step 4 complete: Selective compression applied")
    return output_dir / "selective_compression.json"


def main():
    parser = argparse.ArgumentParser(description="Run complete training pipeline")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--output", type=str, default="results/training_pipeline")
    parser.add_argument("--skip-step", type=int, nargs="+", default=[],
                       help="Skip specific steps (1-4)")
    parser.add_argument("--optimize", action="store_true",
                       help="Optimize compression ratios in step 4")
    parser.add_argument("--output_dir", type=str, default="")

    args = parser.parse_args()
    
    # Setup
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    done_dir = output_dir / ".steps"
    done_dir.mkdir(parents=True, exist_ok=True)

    config = load_config(args.config)
    logger = setup_logger("pipeline", log_file=str(output_dir / "pipeline.log"))

    logger.info("Starting complete training pipeline...")
    logger.info(f"Output directory: {output_dir}")

    results = {}

    # Step 1: Data Preparation
    _step_1_done = done_dir / "step_1.done"
    if 1 not in args.skip_step and not _step_1_done.exists():
        training_data_path = step1_data_preparation(config, output_dir)
        if training_data_path is None:
            logger.error("Step 1 failed: no training data prepared. "
                         "Check LLMRESEARCH_SHARED_DATASETS_DIR and dataset paths.")
            raise RuntimeError("Training pipeline aborted: training_data_path is None after step 1.")
        results["step1"] = {"training_data": str(training_data_path)}
        _step_1_done.touch()
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
    elif _step_1_done.exists():
        logger.info("Step 1 already completed — skipping (delete %s to re-run)", _step_1_done)
        training_data_path = output_dir / "training_data.json"
    else:
        logger.info("Skipping Step 1: Data Preparation")
        training_data_path = output_dir / "training_data.json"

    # Step 2: Training
    _step_2_done = done_dir / "step_2.done"
    if 2 not in args.skip_step and not _step_2_done.exists():
        model_path = step2_training(config, training_data_path, output_dir)
        results["step2"] = {"model_path": str(model_path)}
        _step_2_done.touch()
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
    elif _step_2_done.exists():
        logger.info("Step 2 already completed — skipping (delete %s to re-run)", _step_2_done)
        model_path = output_dir / "trained_model"
    else:
        logger.info("Skipping Step 2: Training")
        model_path = output_dir / "trained_model"

    # Step 3: Evaluation
    _step_3_done = done_dir / "step_3.done"
    if 3 not in args.skip_step and not _step_3_done.exists():
        eval_path = step3_evaluation(config, model_path, training_data_path, output_dir)
        results["step3"] = {"evaluation": str(eval_path)}
        _step_3_done.touch()
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
    elif _step_3_done.exists():
        logger.info("Step 3 already completed — skipping (delete %s to re-run)", _step_3_done)
    else:
        logger.info("Skipping Step 3: Evaluation")

    # Step 4: Refinement
    _step_4_done = done_dir / "step_4.done"
    if 4 not in args.skip_step and not _step_4_done.exists():
        refine_path = step4_refinement(config, model_path, output_dir, args.optimize)
        results["step4"] = {"refinement": str(refine_path)}
        _step_4_done.touch()
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
    elif _step_4_done.exists():
        logger.info("Step 4 already completed — skipping (delete %s to re-run)", _step_4_done)
    else:
        logger.info("Skipping Step 4: Refinement")
    
    # Save pipeline results
    results_path = output_dir / "pipeline_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    
    logger.info("\n" + "="*60)
    logger.info("✅ TRAINING PIPELINE COMPLETE")
    logger.info("="*60)
    logger.info(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
