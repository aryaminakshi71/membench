"""
Complete Training Pipeline
Runs all steps of the training process
"""

import argparse
from pathlib import Path
import sys
import gc
import subprocess

sys.path.append(str(Path(__file__).parent.parent))

from utils.config_loader import load_config
from utils.logger import setup_logger


def run_step(script_name: str, args: list):
    """Run a training step."""
    script_path = Path(__file__).parent / script_name
    cmd = ["python", str(script_path)] + args
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Error running {script_name}: {result.stderr}")
        return False
    return True


def main():
    """Main pipeline runner."""
    parser = argparse.ArgumentParser(description="Run complete training pipeline")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--output", type=str, default="results/training_pipeline")
    parser.add_argument("--skip-step", type=int, nargs="+", default=[])
    parser.add_argument("--output_dir", type=str, default="")

    args = parser.parse_args()
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    done_dir = output_dir / ".steps"
    done_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger("pipeline", log_file=str(output_dir / "pipeline.log"))
    config = load_config(args.config)
    
    logger.info("Starting complete training pipeline...")
    
    # Step 1: Data Preparation
    _step_1_done = done_dir / "step_1.done"
    if 1 not in args.skip_step and not _step_1_done.exists():
        logger.info("Step 1: Data Preparation...")
        if run_step("data_preparation.py", [
            "--config", args.config,
            "--output", str(output_dir / "training_data.json")
        ]):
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

    # Step 2: Training
    _step_2_done = done_dir / "step_2.done"
    if 2 not in args.skip_step and not _step_2_done.exists():
        logger.info("Step 2: Training...")
        if run_step("train_model.py", [
            "--config", args.config,
            "--training-data", str(output_dir / "training_data.json"),
            "--output", str(output_dir / "trained_model.pt"),
            "--epochs", str(config.get("experiment", {}).get("num_epochs", 10))
        ]):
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

    # Step 3: Evaluation
    _step_3_done = done_dir / "step_3.done"
    if 3 not in args.skip_step and not _step_3_done.exists():
        logger.info("Step 3: Evaluation...")
        if run_step("evaluate_model.py", [
            "--config", args.config,
            "--model", str(output_dir / "trained_model.pt"),
            "--test-data", str(output_dir / "training_data.json"),
            "--output", str(output_dir / "evaluation.json")
        ]):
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

    # Step 4: Refinement
    _step_4_done = done_dir / "step_4.done"
    if 4 not in args.skip_step and not _step_4_done.exists():
        logger.info("Step 4: Refinement...")
        if run_step("iterative_refinement.py", [
            "--config", args.config,
            "--model", str(output_dir / "trained_model.pt"),
            "--output", str(output_dir / "refinement_results.json")
        ]):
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
    
    logger.info("✅ Training pipeline complete!")


if __name__ == "__main__":
    main()
