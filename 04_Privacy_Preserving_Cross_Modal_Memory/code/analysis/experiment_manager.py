"""
Experiment Manager: Organize and track experiments with different configurations.
"""

import json
import hashlib
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Any
import yaml


class ExperimentManager:
    """Manages experiments with different configurations."""
    
    def __init__(self, base_results_dir: str = "results"):
        self.base_results_dir = Path(base_results_dir)
        self.base_results_dir.mkdir(parents=True, exist_ok=True)
        self.experiments_file = self.base_results_dir / "experiments_registry.json"
        self._load_registry()
    
    def _load_registry(self):
        """Load experiments registry."""
        if self.experiments_file.exists():
            with open(self.experiments_file, "r") as f:
                self.registry = json.load(f)
        else:
            self.registry = {"experiments": []}
    
    def _save_registry(self):
        """Save experiments registry."""
        with open(self.experiments_file, "w") as f:
            json.dump(self.registry, f, indent=2)
    
    def _generate_experiment_id(self, config: Dict) -> str:
        """Generate unique experiment ID from configuration."""
        # Create hash from key config parameters
        config_str = json.dumps({
            "embedding_model": config.get("models", {}).get("embedding", ""),
            "n_levels": config.get("hierarchical", {}).get("n_levels", 4),
            "uncertainty_method": config.get("uncertainty", {}).get("method", "ensemble"),
            "use_lsh": config.get("lsh", {}).get("enabled", True),
            "use_bloom": config.get("bloom", {}).get("enabled", True),
            "datasets": sorted(config.get("datasets", {}).keys())
        }, sort_keys=True)
        
        hash_obj = hashlib.md5(config_str.encode())
        return hash_obj.hexdigest()[:8]
    
    def create_experiment(self, config: Dict, experiment_name: Optional[str] = None) -> str:
        """
        Create a new experiment entry.
        
        Args:
            config: Experiment configuration
            experiment_name: Optional name for the experiment
            
        Returns:
            Experiment ID
        """
        exp_id = self._generate_experiment_id(config)
        timestamp = datetime.now().isoformat()
        
        # Check if experiment already exists
        existing = [e for e in self.registry["experiments"] if e["experiment_id"] == exp_id]
        if existing:
            print(f"⚠️  Experiment {exp_id} already exists. Using existing entry.")
            return exp_id
        
        experiment = {
            "experiment_id": exp_id,
            "name": experiment_name or f"experiment_{exp_id}",
            "timestamp": timestamp,
            "config": config,
            "status": "created",
            "results_dir": str(self.base_results_dir / exp_id)
        }
        
        self.registry["experiments"].append(experiment)
        self._save_registry()
        
        # Create experiment directory
        exp_dir = self.base_results_dir / exp_id
        exp_dir.mkdir(exist_ok=True)
        
        # Save config
        with open(exp_dir / "config.yaml", "w") as f:
            yaml.dump(config, f, default_flow_style=False)
        
        print(f"✅ Created experiment: {experiment['name']} (ID: {exp_id})")
        return exp_id
    
    def update_experiment_status(self, experiment_id: str, status: str, **kwargs):
        """Update experiment status and metadata."""
        for exp in self.registry["experiments"]:
            if exp["experiment_id"] == experiment_id:
                exp["status"] = status
                exp.update(kwargs)
                exp["last_updated"] = datetime.now().isoformat()
                self._save_registry()
                return
        raise ValueError(f"Experiment {experiment_id} not found")
    
    def get_experiment(self, experiment_id: str) -> Dict:
        """Get experiment information."""
        for exp in self.registry["experiments"]:
            if exp["experiment_id"] == experiment_id:
                return exp
        raise ValueError(f"Experiment {experiment_id} not found")
    
    def list_experiments(self) -> List[Dict]:
        """List all experiments."""
        return self.registry["experiments"]
    
    def get_experiment_path(self, experiment_id: str) -> Path:
        """Get path to experiment results directory."""
        return self.base_results_dir / experiment_id


def create_experiment_from_config(config_path: str, experiment_name: Optional[str] = None) -> str:
    """
    Create experiment from config file.
    
    Args:
        config_path: Path to config YAML file
        experiment_name: Optional experiment name
        
    Returns:
        Experiment ID
    """
    from utils.config_loader import load_config
    
    config = load_config(config_path)
    manager = ExperimentManager()
    exp_id = manager.create_experiment(config, experiment_name)
    return exp_id
