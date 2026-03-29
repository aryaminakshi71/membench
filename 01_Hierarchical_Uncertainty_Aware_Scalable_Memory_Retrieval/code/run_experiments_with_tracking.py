#!/usr/bin/env python3
"""
Run experiments with experiment tracking and management.
"""

import argparse
import json
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent))

from typing import Optional
from models.memory_model import HierarchicalUncertaintyMemoryModel
from utils.config_loader import load_config
from utils.logger import setup_logger
from analysis.experiment_manager import ExperimentManager
from load_and_prepare_data import prepare_all_datasets


def run_experiment_with_tracking(config_path: str, experiment_name: Optional[str] = None):
    """Run experiment with full tracking and saving."""
    from run_experiments import run_main_experiments
    
    # Load config
    config = load_config(config_path)
    
    # Create experiment
    manager = ExperimentManager()
    exp_id = manager.create_experiment(config, experiment_name)
    exp_dir = manager.get_experiment_path(exp_id)
    
    # Update status
    manager.update_experiment_status(exp_id, "running")
    
    # Setup logger
    logger = setup_logger("experiments", log_file=str(exp_dir / "experiments.log"))
    
    logger.info(f"Starting experiment: {exp_id}")
    logger.info(f"Results directory: {exp_dir}")
    
    try:
        # Run experiment (modified to save to experiment directory)
        model, retrieval_results = run_main_experiments(config, logger, output_dir=exp_dir)
        
        # Update status
        manager.update_experiment_status(exp_id, "completed", 
                                        n_memories=len(model.memories),
                                        n_queries=len(retrieval_results))
        
        logger.info(f"✅ Experiment {exp_id} completed successfully!")
        return exp_id
        
    except Exception as e:
        manager.update_experiment_status(exp_id, "failed", error=str(e))
        logger.error(f"❌ Experiment {exp_id} failed: {e}")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Run experiments with tracking')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to config file')
    parser.add_argument('--name', type=str, default=None,
                       help='Experiment name')
    parser.add_argument('--list', action='store_true',
                       help='List all experiments')
    
    args = parser.parse_args()
    
    if args.list:
        manager = ExperimentManager()
        experiments = manager.list_experiments()
        print("\n" + "=" * 80)
        print("EXPERIMENTS REGISTRY")
        print("=" * 80)
        for exp in experiments:
            print(f"\nID: {exp['experiment_id']}")
            print(f"Name: {exp['name']}")
            print(f"Status: {exp['status']}")
            print(f"Timestamp: {exp['timestamp']}")
            print(f"Results: {exp['results_dir']}")
    else:
        exp_id = run_experiment_with_tracking(args.config, args.name)
        print(f"\n✅ Experiment completed: {exp_id}")
        print(f"   Results saved to: results/{exp_id}/")
