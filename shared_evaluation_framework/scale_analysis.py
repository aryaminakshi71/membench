"""
Scale analysis framework for evaluating system performance at different scales.
"""

import numpy as np
from typing import Dict, List, Callable, Any
import json
from pathlib import Path
import time


class ScaleAnalysis:
    """Framework for analyzing system performance at different scales."""
    
    def __init__(self):
        self.results = {}
    
    def run_scale_experiment(
        self,
        experiment_func: Callable,
        scales: List[int],
        scale_generator: Callable[[int], Any],
        experiment_name: str = "scale_analysis"
    ) -> Dict[str, Any]:
        """
        Run experiments at different scales.
        
        Args:
            experiment_func: Function that takes (scale_data, scale_size) and returns results
            scales: List of scale sizes (e.g., [1000, 10000, 100000])
            scale_generator: Function that generates data for a given scale
            experiment_name: Name for the experiment
        
        Returns:
            Dictionary of results for each scale
        """
        results = {}
        
        for scale in scales:
            print(f"Running scale experiment: {scale} items")
            scale_data = scale_generator(scale)
            
            start_time = time.time()
            try:
                result = experiment_func(scale_data, scale)
                elapsed = time.time() - start_time
                
                results[scale] = {
                    "scale": scale,
                    "results": result,
                    "total_time": elapsed,
                    "time_per_item": elapsed / scale if scale > 0 else 0
                }
            except Exception as e:
                print(f"Error at scale {scale}: {e}")
                results[scale] = {
                    "scale": scale,
                    "error": str(e)
                }
        
        self.results[experiment_name] = results
        return results
    
    def analyze_scaling(self, experiment_name: str) -> Dict[str, Any]:
        """Analyze scaling behavior."""
        if experiment_name not in self.results:
            raise ValueError(f"Experiment {experiment_name} not found")
        
        results = self.results[experiment_name]
        analysis = {
            "scaling_factor": {},
            "time_complexity": "unknown",
            "space_complexity": "unknown"
        }
        
        scales = sorted([s for s in results.keys() if isinstance(s, int)])
        if len(scales) < 2:
            return analysis
        
        # Analyze time scaling
        times = [results[s].get("total_time", 0) for s in scales]
        if all(t > 0 for t in times):
            # Calculate scaling factors
            for i in range(1, len(scales)):
                scale_ratio = scales[i] / scales[i-1]
                time_ratio = times[i] / times[i-1]
                analysis["scaling_factor"][f"{scales[i-1]}_to_{scales[i]}"] = {
                    "scale_ratio": scale_ratio,
                    "time_ratio": time_ratio,
                    "efficiency": scale_ratio / time_ratio  # >1 means sub-linear
                }
            
            # Estimate complexity
            if time_ratio < scale_ratio * 0.1:
                analysis["time_complexity"] = "sub-linear (O(log n))"
            elif time_ratio < scale_ratio * 0.5:
                analysis["time_complexity"] = "sub-linear (O(sqrt(n)))"
            elif time_ratio < scale_ratio * 1.5:
                analysis["time_complexity"] = "linear (O(n))"
            else:
                analysis["time_complexity"] = "super-linear (O(n log n) or worse)"
        
        return analysis
    
    def save_results(self, output_path: Path):
        """Save scale analysis results."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
