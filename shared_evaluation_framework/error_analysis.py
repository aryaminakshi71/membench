"""
Error analysis framework for medical imaging.
Identifies failure cases, error patterns, and systematic biases.
"""

import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from collections import defaultdict
from pathlib import Path
import matplotlib.pyplot as plt


class FailureCaseIdentifier:
    """Identify and analyze failure cases."""
    
    def __init__(self):
        self.failure_cases = []
        self.error_patterns = defaultdict(list)
    
    def identify_failures(
        self,
        predictions: List[Any],
        ground_truth: List[Any],
        inputs: List[Any] = None,
        threshold: float = 0.5
    ) -> List[Dict[str, Any]]:
        """
        Identify failure cases based on prediction errors.
        
        Args:
            predictions: Model predictions
            ground_truth: Ground truth labels/masks
            inputs: Input data (for visualization)
            threshold: Error threshold for classification
        
        Returns:
            List of failure case dictionaries
        """
        failures = []
        
        for i, (pred, gt) in enumerate(zip(predictions, ground_truth)):
            # Calculate error
            if isinstance(pred, np.ndarray) and pred.ndim > 1:
                # Segmentation: use Dice or IoU
                from .medical_metrics import dice_score
                error = 1.0 - dice_score((pred > 0.5).astype(float), 
                                        (gt > 0.5).astype(float))
            else:
                # Classification: use accuracy
                error = 1.0 if pred != gt else 0.0
            
            if error > threshold:
                failure = {
                    "index": i,
                    "prediction": pred,
                    "ground_truth": gt,
                    "error": error,
                    "input": inputs[i] if inputs else None
                }
                failures.append(failure)
                self.failure_cases.append(failure)
        
        return failures
    
    def analyze_error_patterns(
        self,
        failures: List[Dict[str, Any]],
        metadata: List[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Analyze patterns in failure cases.
        
        Args:
            failures: List of failure cases
            metadata: Optional metadata for each case (dataset, class, etc.)
        
        Returns:
            Dictionary with error pattern analysis
        """
        patterns = {
            "total_failures": len(failures),
            "error_distribution": {},
            "class_distribution": defaultdict(int),
            "dataset_distribution": defaultdict(int),
            "common_errors": []
        }
        
        # Error distribution
        errors = [f["error"] for f in failures]
        if len(errors) > 0:
            patterns["error_distribution"] = {
                "mean": float(np.mean(errors)),
                "std": float(np.std(errors)),
                "min": float(np.min(errors)),
                "max": float(np.max(errors)),
                "median": float(np.median(errors))
            }
        else:
            patterns["error_distribution"] = {
                "mean": 0.0,
                "std": 0.0,
                "min": 0.0,
                "max": 0.0,
                "median": 0.0
            }
        
        # Class/dataset distribution
        if metadata:
            for failure, meta in zip(failures, metadata):
                if "class" in meta:
                    patterns["class_distribution"][meta["class"]] += 1
                if "dataset" in meta:
                    patterns["dataset_distribution"][meta["dataset"]] += 1
        
        # Common error types
        if failures:
            # Analyze prediction vs ground truth patterns
            pred_gt_pairs = [(f["prediction"], f["ground_truth"]) for f in failures]
            patterns["common_errors"] = self._identify_common_patterns(pred_gt_pairs)
        
        return patterns
    
    def _identify_common_patterns(self, pred_gt_pairs: List[Tuple]) -> List[Dict[str, Any]]:
        """Identify common error patterns."""
        patterns = []
        
        # Count common misclassifications
        misclass_counts = defaultdict(int)
        for pred, gt in pred_gt_pairs:
            if isinstance(pred, (int, np.integer)) and isinstance(gt, (int, np.integer)):
                if pred != gt:
                    misclass_counts[(int(gt), int(pred))] += 1
        
        # Sort by frequency
        sorted_misclasses = sorted(misclass_counts.items(), key=lambda x: x[1], reverse=True)
        
        for (true_class, pred_class), count in sorted_misclasses[:5]:  # Top 5
            patterns.append({
                "true_class": true_class,
                "predicted_class": pred_class,
                "frequency": count,
                "description": f"Class {true_class} misclassified as {pred_class}"
            })
        
        return patterns


class ErrorPatternAnalyzer:
    """Analyze systematic error patterns."""
    
    def analyze_systematic_biases(
        self,
        predictions: List[Any],
        ground_truth: List[Any],
        metadata: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Analyze systematic biases in predictions.
        
        Args:
            predictions: Model predictions
            ground_truth: Ground truth
            metadata: Metadata for each sample
        
        Returns:
            Dictionary with bias analysis
        """
        biases = {
            "class_biases": defaultdict(lambda: {"correct": 0, "total": 0}),
            "dataset_biases": defaultdict(lambda: {"correct": 0, "total": 0}),
            "size_biases": defaultdict(lambda: {"correct": 0, "total": 0})
        }
        
        for pred, gt, meta in zip(predictions, ground_truth, metadata):
            correct = (pred == gt) if isinstance(pred, (int, np.integer)) else (
                np.allclose(pred, gt, atol=0.1) if isinstance(pred, np.ndarray) else False
            )
            
            # Class bias
            if "class" in meta:
                biases["class_biases"][meta["class"]]["total"] += 1
                if correct:
                    biases["class_biases"][meta["class"]]["correct"] += 1
            
            # Dataset bias
            if "dataset" in meta:
                biases["dataset_biases"][meta["dataset"]]["total"] += 1
                if correct:
                    biases["dataset_biases"][meta["dataset"]]["correct"] += 1
            
            # Size bias (for images)
            if "size" in meta:
                size_category = "small" if meta["size"] < 100 else "medium" if meta["size"] < 500 else "large"
                biases["size_biases"][size_category]["total"] += 1
                if correct:
                    biases["size_biases"][size_category]["correct"] += 1
        
        # Calculate accuracies
        for bias_type in biases:
            for key, counts in biases[bias_type].items():
                if counts["total"] > 0:
                    counts["accuracy"] = counts["correct"] / counts["total"]
        
        return biases


def visualize_failure_cases(
    failures: List[Dict[str, Any]],
    save_path: Path,
    n_samples: int = 10
):
    """
    Visualize failure cases.
    
    Args:
        failures: List of failure cases
        save_path: Path to save visualization
        n_samples: Number of samples to visualize
    """
    n_samples = min(n_samples, len(failures))
    fig, axes = plt.subplots(n_samples, 3, figsize=(15, 5 * n_samples))
    
    if n_samples == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(n_samples):
        failure = failures[i]
        
        # Original image
        if failure.get("input") is not None:
            axes[i, 0].imshow(failure["input"], cmap='gray')
        axes[i, 0].set_title('Input')
        axes[i, 0].axis('off')
        
        # Ground truth
        if isinstance(failure["ground_truth"], np.ndarray):
            axes[i, 1].imshow(failure["ground_truth"], cmap='gray')
        else:
            axes[i, 1].text(0.5, 0.5, f"GT: {failure['ground_truth']}", 
                          ha='center', va='center')
        axes[i, 1].set_title('Ground Truth')
        axes[i, 1].axis('off')
        
        # Prediction
        if isinstance(failure["prediction"], np.ndarray):
            axes[i, 2].imshow(failure["prediction"], cmap='gray')
        else:
            axes[i, 2].text(0.5, 0.5, f"Pred: {failure['prediction']}", 
                          ha='center', va='center')
        axes[i, 2].set_title(f'Prediction (Error: {failure["error"]:.3f})')
        axes[i, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def generate_error_analysis_report(
    failure_analysis: Dict[str, Any],
    pattern_analysis: Dict[str, Any],
    output_path: Path
):
    """Generate comprehensive error analysis report."""
    report = []
    report.append("=" * 80)
    report.append("ERROR ANALYSIS REPORT")
    report.append("=" * 80)
    report.append("")
    
    # Failure summary
    report.append("FAILURE SUMMARY")
    report.append("-" * 80)
    report.append(f"Total Failures: {pattern_analysis.get('total_failures', 0)}")
    if pattern_analysis.get('error_distribution'):
        ed = pattern_analysis['error_distribution']
        report.append(f"Error Distribution:")
        report.append(f"  Mean: {ed.get('mean', 0):.4f}")
        report.append(f"  Std:  {ed.get('std', 0):.4f}")
        report.append(f"  Range: [{ed.get('min', 0):.4f}, {ed.get('max', 0):.4f}]")
    report.append("")
    
    # Error patterns
    if pattern_analysis.get('common_errors'):
        report.append("COMMON ERROR PATTERNS")
        report.append("-" * 80)
        for error in pattern_analysis['common_errors']:
            report.append(f"{error['description']}: {error['frequency']} occurrences")
        report.append("")
    
    # Systematic biases
    if failure_analysis.get('class_biases'):
        report.append("CLASS BIASES")
        report.append("-" * 80)
        for class_name, stats in failure_analysis['class_biases'].items():
            report.append(f"{class_name}: {stats.get('accuracy', 0):.4f} "
                         f"({stats.get('correct', 0)}/{stats.get('total', 0)})")
        report.append("")
    
    if failure_analysis.get('dataset_biases'):
        report.append("DATASET BIASES")
        report.append("-" * 80)
        for dataset, stats in failure_analysis['dataset_biases'].items():
            report.append(f"{dataset}: {stats.get('accuracy', 0):.4f} "
                         f"({stats.get('correct', 0)}/{stats.get('total', 0)})")
        report.append("")
    
    report.append("=" * 80)
    
    output_path.write_text("\n".join(report))
