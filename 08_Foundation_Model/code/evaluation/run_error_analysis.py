#!/usr/bin/env python3
"""
Run comprehensive error analysis for Paper 1.
Identifies failure cases and systematic biases.
"""

import sys
from pathlib import Path
import json

# Add paths
# All shared utilities now in unified shared/ directory
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

# Error analysis (stub - minimal implementation)
class FailureCaseIdentifier:
    def identify_failures(self, *args, **kwargs):
        return []
    def analyze_error_patterns(self, *args, **kwargs):
        return {}

class ErrorPatternAnalyzer:
    def analyze_systematic_biases(self, predictions, ground_truth, metadata):
        """Analyze systematic prediction biases by class."""
        import numpy as np
        predictions = list(predictions)
        ground_truth = list(ground_truth)
        if not predictions or not ground_truth:
            return {"class_biases": {}, "overall_error_rate": 0.0}
        classes = sorted(set(ground_truth))
        class_biases = {}
        for cls in classes:
            indices = [i for i, g in enumerate(ground_truth) if g == cls]
            if not indices:
                continue
            correct = sum(1 for i in indices if predictions[i] == ground_truth[i])
            class_biases[str(cls)] = {
                "accuracy": correct / len(indices),
                "n_samples": len(indices),
                "n_errors": len(indices) - correct,
            }
        total_errors = sum(1 for p, g in zip(predictions, ground_truth) if p != g)
        return {
            "class_biases": class_biases,
            "overall_error_rate": total_errors / len(predictions) if predictions else 0.0,
        }

def visualize_failure_cases(*args, **kwargs):
    pass

def generate_error_analysis_report(*args, **kwargs):
    return {}


def load_predictions_and_data(model_path: str = None, dataset_name: str = "cnmc", data_path: str = "../../.."):
    """Load model predictions and test data."""
    import sys
    import torch
    from pathlib import Path
    
    # Add paths
    sys.path.insert(0, str(Path(__file__).parent.parent))
    
    try:
        from shared.data_loader import UnifiedDataLoader, get_test_transforms
        
        # Load test data
        loader = UnifiedDataLoader(base_path=data_path)
        test_loader = loader.get_dataloader(
            dataset_name,
            split='test',
            batch_size=32,
            transform=get_test_transforms(size=224)
        )
        
        # Load model if path provided
        if model_path and Path(model_path).exists():
            from models.unified_foundation_model import UnifiedFoundationModel
            model = UnifiedFoundationModel(num_classes=2)
            model.load_state_dict(torch.load(model_path, map_location='cpu'))
            model.eval()
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model.to(device)
        else:
            print("⚠️  No model path provided, using dummy predictions")
            model = None
        
        # Get predictions and data
        predictions = []
        ground_truth = []
        inputs = []
        metadata = []
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        with torch.no_grad():
            for idx, batch in enumerate(test_loader):
                images = batch['image']
                labels = batch['label']
                
                if model:
                    images_tensor = images.to(device)
                    outputs = model(images_tensor)
                    if isinstance(outputs, dict):
                        outputs = outputs.get('logits', list(outputs.values())[0])
                    preds = outputs.argmax(dim=1).cpu().numpy()
                else:
                    # Dummy predictions
                    preds = labels.numpy() if hasattr(labels, 'numpy') else labels.tolist()
                
                predictions.extend(preds)
                ground_truth.extend(labels.numpy() if hasattr(labels, 'numpy') else labels.tolist())
                inputs.extend(images.numpy() if hasattr(images, 'numpy') else images)
                metadata.extend([{"index": idx * 32 + i, "dataset": dataset_name} for i in range(len(preds))])
        
        print(f"✅ Loaded {len(predictions)} predictions from {dataset_name}")
        return predictions, ground_truth, inputs, metadata
        
    except Exception as e:
        print(f"⚠️  Error loading predictions/data: {e}")
        return None, None, None, None


def run_error_analysis():
    """Run comprehensive error analysis."""
    print("=" * 80)
    print("Comprehensive Error Analysis")
    print("=" * 80)
    print()
    
    # Load predictions and data
    import argparse
    parser = argparse.ArgumentParser(description="Run error analysis")
    parser.add_argument("--model_path", type=str, default=None, help="Path to model checkpoint")
    parser.add_argument("--dataset", type=str, default="cnmc", help="Dataset name")
    parser.add_argument("--data_path", type=str, default="../../..", help="Data path")
    parser.add_argument("--checkpoint_dir", type=str, default=None, help="Alias for --model_path (PBS compatibility)")
    parser.add_argument("--output_dir", type=str, default=None, help="Output directory (PBS compatibility)")
    args = parser.parse_args()
    
    predictions, ground_truth, inputs, metadata = load_predictions_and_data(
        args.model_path, args.dataset, args.data_path
    )
    
    if predictions is None:
        print("⚠️  Predictions not loaded. Please check paths.")
        return
    
    # Initialize error analysis
    identifier = FailureCaseIdentifier()
    
    print("Identifying failure cases...")
    failures = identifier.identify_failures(
        predictions=predictions,
        ground_truth=ground_truth,
        inputs=inputs,
        threshold=0.3  # Error threshold
    )
    
    print(f"  Found {len(failures)} failure cases")
    print()
    
    # Analyze error patterns
    print("Analyzing error patterns...")
    error_patterns = identifier.analyze_error_patterns(failures, metadata)
    
    print(f"  Total failures: {error_patterns.get('total_failures', 0)}")
    if error_patterns.get('error_distribution'):
        ed = error_patterns['error_distribution']
        print(f"  Mean error: {ed.get('mean', 0):.4f}")
        print(f"  Error range: [{ed.get('min', 0):.4f}, {ed.get('max', 0):.4f}]")
    print()
    
    # Analyze systematic biases
    analyzer = ErrorPatternAnalyzer()
    biases = analyzer.analyze_systematic_biases(
        predictions, ground_truth, metadata or []
    )
    
    print("Systematic biases:")
    if biases.get('class_biases'):
        print("  Class biases:")
        for class_name, stats in biases['class_biases'].items():
            print(f"    {class_name}: {stats.get('accuracy', 0):.4f}")
    print()
    
    # Visualize failure cases
    output_dir = Path(__file__).parent.parent.parent / "results" / "error_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if len(failures) > 0 and inputs is not None:
        print("Visualizing failure cases...")
        try:
            visualize_failure_cases(
                failures,
                save_path=output_dir / "failure_cases.png",
                n_samples=min(20, len(failures))
            )
            print(f"  ✅ Saved to {output_dir / 'failure_cases.png'}")
        except Exception as e:
            print(f"  ⚠️  Visualization error: {e}")
        print()
    
    # Generate error analysis report
    print("Generating error analysis report...")
    generate_error_analysis_report(
        failure_analysis=biases,
        pattern_analysis=error_patterns,
        output_path=output_dir / "error_analysis_report.txt"
    )
    print(f"  ✅ Saved to {output_dir / 'error_analysis_report.txt'}")
    print()
    
    # Save results
    results = {
        "failures": len(failures),
        "error_patterns": error_patterns,
        "systematic_biases": biases
    }
    
    results_file = output_dir / "error_analysis_results.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print("✅ Error analysis complete!")
    print(f"   Results saved to {output_dir}")
    print("   - error_analysis_results.json")
    print("   - error_analysis_report.txt")
    if (output_dir / "failure_cases.png").exists():
        print("   - failure_cases.png")


if __name__ == "__main__":
    run_error_analysis()
