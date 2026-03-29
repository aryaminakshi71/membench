#!/usr/bin/env python3
"""
Run multiple experiments with different configurations automatically.
"""

import argparse
import yaml
from pathlib import Path
import sys
import shutil
import time
import copy

sys.path.append(str(Path(__file__).parent))

from utils.config_loader import load_config


def create_config_variants(base_config_path: str, output_dir: str = "configs"):
    """Create multiple config variants for different experiments."""
    base_config = load_config(base_config_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    configs = []
    
    def _prepare(cfg):
        cfg.setdefault("models", {})
        cfg.setdefault("uncertainty", {})
        cfg.setdefault("hierarchical", {})
        cfg.setdefault("lsh", {})
        cfg.setdefault("bloom", {})
        return cfg

    # 1. Baseline (minimal features)
    baseline = _prepare(copy.deepcopy(base_config))
    baseline["uncertainty"]["method"] = "distance"  # Simplest
    baseline["hierarchical"]["n_levels"] = 1  # Flat index
    baseline["hierarchical"]["abstraction_method"] = "sampling"  # Safer than clustering
    baseline["lsh"]["enabled"] = False
    baseline["bloom"]["enabled"] = False
    baseline_path = output_dir / "baseline.yaml"
    with open(baseline_path, "w") as f:
        yaml.dump(baseline, f, default_flow_style=False)
    configs.append(("baseline", str(baseline_path)))
    
    # 2. With uncertainty (ensemble)
    with_uncertainty = _prepare(copy.deepcopy(base_config))
    with_uncertainty["uncertainty"]["method"] = "ensemble"
    with_uncertainty["hierarchical"]["n_levels"] = 1
    with_uncertainty["hierarchical"]["abstraction_method"] = "sampling"
    with_uncertainty["lsh"]["enabled"] = False
    with_uncertainty["bloom"]["enabled"] = False
    uncertainty_path = output_dir / "with_uncertainty.yaml"
    with open(uncertainty_path, "w") as f:
        yaml.dump(with_uncertainty, f, default_flow_style=False)
    configs.append(("with_uncertainty", str(uncertainty_path)))
    
    # 3. With hierarchical
    with_hierarchical = _prepare(copy.deepcopy(base_config))
    with_hierarchical["uncertainty"]["method"] = "distance"
    with_hierarchical["hierarchical"]["n_levels"] = 4
    with_hierarchical["hierarchical"]["abstraction_method"] = "sampling"  # Safer
    with_hierarchical["lsh"]["enabled"] = False
    with_hierarchical["bloom"]["enabled"] = False
    hierarchical_path = output_dir / "with_hierarchical.yaml"
    with open(hierarchical_path, "w") as f:
        yaml.dump(with_hierarchical, f, default_flow_style=False)
    configs.append(("with_hierarchical", str(hierarchical_path)))
    
    # 4. With LSH
    with_lsh = _prepare(copy.deepcopy(base_config))
    with_lsh["uncertainty"]["method"] = "distance"
    with_lsh["hierarchical"]["n_levels"] = 4
    with_lsh["hierarchical"]["abstraction_method"] = "sampling"  # Safer
    with_lsh["lsh"]["enabled"] = True
    with_lsh["bloom"]["enabled"] = False
    lsh_path = output_dir / "with_lsh.yaml"
    with open(lsh_path, "w") as f:
        yaml.dump(with_lsh, f, default_flow_style=False)
    configs.append(("with_lsh", str(lsh_path)))
    
    # 5. Full model
    full_model = _prepare(copy.deepcopy(base_config))
    full_model["uncertainty"]["method"] = "ensemble"
    full_model["hierarchical"]["n_levels"] = 4
    full_model["hierarchical"]["abstraction_method"] = "sampling"  # Safer
    full_model["lsh"]["enabled"] = True
    full_model["bloom"]["enabled"] = True
    full_path = output_dir / "full_model.yaml"
    with open(full_path, "w") as f:
        yaml.dump(full_model, f, default_flow_style=False)
    configs.append(("full_model", str(full_path)))
    
    # 6. Different embedding models
    embedding_models = [
        ("BAAI/bge-small-en-v1.5", "small_embedding"),
        ("BAAI/bge-base-en-v1.5", "base_embedding"),
        ("BAAI/bge-large-en-v1.5", "large_embedding"),  # Default
    ]
    
    for model_name, model_id in embedding_models:
        if model_name == "BAAI/bge-large-en-v1.5":
            continue  # Already have this as default
        model_config = _prepare(copy.deepcopy(base_config))
        model_config["models"]["embedding"] = model_name
        model_path = output_dir / f"{model_id}.yaml"
        with open(model_path, "w") as f:
            yaml.dump(model_config, f, default_flow_style=False)
        configs.append((f"{model_id}_full", str(model_path)))
    
    # 7. Different uncertainty methods
    uncertainty_methods = [
        ("distance", "uncertainty_distance"),
        ("ensemble", "uncertainty_ensemble"),
        ("gmm", "uncertainty_gmm"),
    ]
    
    for method, method_id in uncertainty_methods:
        if method == "ensemble":
            continue  # Already have this
        method_config = _prepare(copy.deepcopy(base_config))
        method_config["uncertainty"]["method"] = method
        method_path = output_dir / f"{method_id}.yaml"
        with open(method_path, "w") as f:
            yaml.dump(method_config, f, default_flow_style=False)
        configs.append((f"{method_id}_full", str(method_path)))
    
    return configs


def check_experiment_exists(experiment_name: str, results_dir: str = "results") -> bool:
    """Check if experiment already exists."""
    from analysis.experiment_manager import ExperimentManager
    
    manager = ExperimentManager(results_dir)
    experiments = manager.list_experiments()
    
    for exp in experiments:
        if exp.get("name") == experiment_name and exp.get("status") == "completed":
            return True
    return False


def run_all_experiments(
    base_config_path: str,
    skip_existing: bool = True,
    resume: bool = True,
    configs_dir: str = "configs",
):
    """
    Run all experiment configurations with checkpoint/resume support.
    
    Args:
        base_config_path: Path to base config file
        skip_existing: Skip experiments that are already completed
        resume: Resume from checkpoint if interrupted
    """
    import json
    from pathlib import Path
    
    checkpoint_file = Path("results/experiment_checkpoint.json")
    
    # Load checkpoint if resuming
    completed_experiments = set()
    if resume and checkpoint_file.exists():
        try:
            with open(checkpoint_file, "r") as f:
                checkpoint = json.load(f)
                completed_experiments = set(checkpoint.get("completed", []))
                print(f"📋 Resuming: {len(completed_experiments)} experiments already completed")
        except (FileNotFoundError, json.JSONDecodeError):
            pass
    
    print("=" * 80)
    print("CREATING EXPERIMENT CONFIGURATIONS")
    print("=" * 80)
    
    configs = create_config_variants(base_config_path, output_dir=configs_dir)
    
    print(f"\n✅ Created {len(configs)} experiment configurations:")
    for name, path in configs:
        status = "✅ DONE" if name in completed_experiments else "⏳ PENDING"
        print(f"   - {name}: {path} [{status}]")
    
    # Filter out completed experiments if skipping
    if skip_existing:
        configs = [(name, path) for name, path in configs if name not in completed_experiments]
        print(f"\n⏭️  Skipping {len(completed_experiments)} already completed experiments")
        print(f"📊 Running {len(configs)} remaining experiments")
    
    if not configs:
        print("\n✅ All experiments already completed!")
        return []
    
    # Estimate time
    estimated_minutes = len(configs) * 60  # ~60 min per experiment
    estimated_hours = estimated_minutes / 60
    print(f"\n⏱️  Estimated time: {estimated_hours:.1f} hours ({estimated_minutes} minutes)")
    print(f"   (~{60} minutes per experiment)")
    
    print("\n" + "=" * 80)
    print("RUNNING ALL EXPERIMENTS")
    print("=" * 80)
    print("💡 Tip: You can stop with Ctrl+C and resume later!")
    print("=" * 80)
    
    results = []
    start_time = time.time()
    
    for i, (name, config_path) in enumerate(configs, 1):
        print(f"\n{'='*80}")
        print(f"Running: {name} ({i}/{len(configs)})")
        print(f"{'='*80}")
        
        try:
            from run_experiments_with_tracking import run_experiment_with_tracking
            exp_id = run_experiment_with_tracking(config_path, name)
            results.append((name, exp_id, "success"))
            completed_experiments.add(name)
            print(f"✅ {name} completed: {exp_id}")
            
            # Save checkpoint after each successful experiment
            checkpoint = {
                "completed": list(completed_experiments),
                "last_updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                "total": len(configs) + len(completed_experiments),
                "remaining": len(configs) - i
            }
            checkpoint_file.parent.mkdir(exist_ok=True)
            with open(checkpoint_file, "w") as f:
                json.dump(checkpoint, f, indent=2)
            
            # Estimate remaining time
            elapsed = time.time() - start_time
            avg_time_per_exp = elapsed / i
            remaining_exps = len(configs) - i
            remaining_time = avg_time_per_exp * remaining_exps
            remaining_hours = remaining_time / 3600
            print(f"⏱️  Estimated remaining time: {remaining_hours:.1f} hours")
            
        except KeyboardInterrupt:
            print(f"\n⚠️  Interrupted by user")
            print(f"💾 Checkpoint saved. Resume with: python run_multiple_experiments.py --config {base_config_path} --resume")
            raise
        except Exception as e:
            results.append((name, None, f"failed: {e}"))
            print(f"❌ {name} failed: {e}")
            print(f"⚠️  Continuing with next experiment...")
            # Don't add to completed, so it can be retried
    
    print("\n" + "=" * 80)
    print("EXPERIMENT SUMMARY")
    print("=" * 80)
    
    successful = [r for r in results if r[2] == "success"]
    failed = [r for r in results if r[2] != "success"]
    
    total_time = time.time() - start_time
    total_hours = total_time / 3600
    
    print(f"\n✅ Successful: {len(successful)}/{len(results)}")
    for name, exp_id, _ in successful:
        print(f"   - {name}: {exp_id}")
    
    if failed:
        print(f"\n❌ Failed: {len(failed)}/{len(results)}")
        for name, _, error in failed:
            print(f"   - {name}: {error}")
        print(f"\n💡 To retry failed experiments:")
        print(f"   python run_multiple_experiments.py --config {base_config_path} --retry-failed")
    
    print(f"\n⏱️  Total time: {total_hours:.1f} hours ({total_time/60:.1f} minutes)")
    print(f"📊 Average time per experiment: {total_time/len(configs)/60:.1f} minutes")
    
    print(f"\n📊 Generate figures with:")
    print(f"   cd analysis")
    print(f"   python generate_publication_figures.py --results ../results")
    
    # Clean up checkpoint if all done
    if not failed:
        if checkpoint_file.exists():
            checkpoint_file.unlink()
            print(f"\n✅ All experiments completed! Checkpoint removed.")
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Run multiple experiments with different configurations')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Base config file')
    parser.add_argument('--configs-dir', type=str, default='configs',
                       help='Directory to save generated configs')
    parser.add_argument('--skip-existing', action='store_true', default=True,
                       help='Skip experiments that already exist (default: True)')
    parser.add_argument('--no-skip-existing', dest='skip_existing', action='store_false',
                       help='Do not skip existing experiments')
    parser.add_argument('--resume', action='store_true', default=True,
                       help='Resume from checkpoint if interrupted (default: True)')
    parser.add_argument('--no-resume', dest='resume', action='store_false',
                       help='Do not resume from checkpoint')
    
    args = parser.parse_args()
    
    run_all_experiments(
        args.config,
        args.skip_existing,
        args.resume,
        configs_dir=args.configs_dir,
    )
