"""
Ablation study framework for memory retrieval systems.
"""

from typing import Dict, List, Any, Callable
import json
from pathlib import Path


class AblationStudy:
    """Framework for conducting ablation studies."""
    
    def __init__(self, base_config: Dict[str, Any]):
        self.base_config = base_config
        self.results = {}
    
    def create_ablation_configs(self, components: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
        """
        Create configurations for ablation studies.
        
        Args:
            components: Dictionary mapping component names to lists of values to test
                       Example: {"use_lsh": [True, False], "n_pyramid_levels": [1, 2, 4]}
        
        Returns:
            List of configurations
        """
        import itertools
        
        # Generate all combinations
        keys = list(components.keys())
        values = list(components.values())
        combinations = list(itertools.product(*values))
        
        configs = []
        for combo in combinations:
            config = self.base_config.copy()
            for key, value in zip(keys, combo):
                # Deep copy nested dicts
                if isinstance(value, dict):
                    config[key] = value.copy()
                else:
                    config[key] = value
            configs.append(config)
        
        return configs
    
    def run_ablation(
        self,
        experiment_func: Callable,
        components: Dict[str, List[Any]],
        experiment_name: str = "ablation"
    ) -> Dict[str, Any]:
        """
        Run ablation study.
        
        Args:
            experiment_func: Function that takes config and returns results dict
            components: Components to ablate
            experiment_name: Name for the experiment
        
        Returns:
            Dictionary of results for each configuration
        """
        configs = self.create_ablation_configs(components)
        results = {}
        
        for i, config in enumerate(configs):
            config_name = f"{experiment_name}_{i}"
            print(f"Running ablation: {config_name}")
            print(f"Config: {config}")
            
            try:
                result = experiment_func(config)
                results[config_name] = {
                    "config": config,
                    "results": result
                }
            except Exception as e:
                print(f"Error in {config_name}: {e}")
                results[config_name] = {
                    "config": config,
                    "error": str(e)
                }
        
        self.results[experiment_name] = results
        return results
    
    def save_results(self, output_path: Path):
        """Save ablation results to JSON."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
    
    def analyze_results(self, experiment_name: str) -> Dict[str, Any]:
        """Analyze ablation results to find best configuration."""
        if experiment_name not in self.results:
            raise ValueError(f"Experiment {experiment_name} not found")
        
        results = self.results[experiment_name]
        analysis = {
            "best_config": None,
            "best_score": float('-inf'),
            "component_importance": {}
        }
        
        # Find best configuration
        for config_name, data in results.items():
            if "error" in data:
                continue
            # Assuming results have a main metric (e.g., "precision@10")
            score = data["results"].get("precision@10", 0.0)
            if score > analysis["best_score"]:
                analysis["best_score"] = score
                analysis["best_config"] = data["config"]
        
        return analysis
