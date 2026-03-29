#!/usr/bin/env python3
"""
Run experiments with multiple embedding models for rigorous comparison.
This proves the method works across different embedding models.
"""

import sys
from pathlib import Path
import json
import subprocess

sys.path.append(str(Path(__file__).parent))

from utils.config_loader import load_config


def run_with_model(model_name: str, model_path: str, dim: int):
    """Run experiments with a specific embedding model."""
    print(f"\n{'='*80}")
    print(f"Running experiments with: {model_name}")
    print(f"Model: {model_path}")
    print(f"Dimension: {dim}")
    print(f"{'='*80}\n")
    
    # Update config with this model
    config = load_config("config.yaml")
    config["models"]["embedding"] = model_path
    
    # Save temporary config
    temp_config_path = Path("config_temp.yaml")
    
    # Simple YAML write
    import yaml
    with open(temp_config_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False)
    
    # Run the main experiment script
    cmd = [
        "python", "run_experiments_with_datasets.py",
        "--config", str(temp_config_path)
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        print(result.stdout)
        if result.returncode != 0:
            print(f"Error: {result.stderr}")
            return "failed"
        return "success"
    except subprocess.TimeoutExpired:
        print("Timeout!")
        return "timeout"
    except Exception as e:
        print(f"Error: {e}")
        return "error"
    finally:
        if temp_config_path.exists():
            temp_config_path.unlink()


def main():
    """Run experiments with all comparison models."""
    config = load_config("config.yaml")
    
    comparison_models = config.get("comparison_models", [])
    
    if not comparison_models:
        print("No comparison models defined in config.yaml")
        return
    
    print(f"Running experiments with {len(comparison_models)} models for rigorous comparison")
    print("="*80)
    
    results = {}
    for model_info in comparison_models:
        model_name = model_info["name"]
        model_path = model_info["model"]
        dim = model_info["dim"]
        
        status = run_with_model(model_name, model_path, dim)
        
        if status is None:
            results[model_name] = "skipped (transformers version)"
        else:
            results[model_name] = status
    
    # Summary
    print(f"\n{'='*80}")
    print("EXPERIMENT SUMMARY - MODEL COMPARISON")
    print(f"{'='*80}")
    for model_name, status in results.items():
        emoji = "✅" if status == "success" else "❌" if status == "failed" else "⏭️"
        print(f"  {emoji} {model_name}: {status}")
    
    success_count = sum(1 for s in results.values() if s == "success")
    print(f"\nTotal: {success_count}/{len(results)} models completed successfully")
    
    # Save results
    results_file = Path("../results/model_comparison_summary.json")
    results_file.parent.mkdir(parents=True, exist_ok=True)
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to: {results_file}")


if __name__ == "__main__":
    main()
