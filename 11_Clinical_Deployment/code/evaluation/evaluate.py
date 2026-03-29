"""
Evaluation Script for Paper 4: Clinical Deployment
Generates comprehensive evaluation with figures and tables
Includes adversarial robustness and uncertainty calibration metrics
"""
import os
import sys
import argparse
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))
from shared.data_loader import UnifiedDataLoader, get_test_transforms
from shared.evaluation_utils import (
    compute_all_metrics, plot_confusion_matrix, plot_roc_curve,
    generate_latex_table,
    save_evaluation_report
)

# Import model (same as training)
sys.path.insert(0, str(Path(__file__).parent.parent))
from training.train import RobustClassifier, fgsm_attack


def evaluate_model(model, dataloader, device, adversarial=False, epsilon=0.03):
    """Evaluate model and return predictions."""
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    all_uncertainties = []
    
    with torch.no_grad():
        for batch in dataloader:
            images = batch['image'].to(device)
            labels = batch['label'].to(device)
            
            if adversarial:
                images = fgsm_attack(model, images, labels, epsilon)
            
            # Get predictions with uncertainty
            mean_pred, uncertainty = model.predict_with_uncertainty(images, n_samples=10)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_uncertainties.extend(uncertainty.cpu().numpy())
    
    return {
        'predictions': np.array(all_preds),
        'labels': np.array(all_labels),
        'probabilities': np.array(all_probs),
        'uncertainties': np.array(all_uncertainties)
    }


def plot_uncertainty_distribution(uncertainties, correct_mask, output_path):
    """Plot uncertainty distribution for correct vs incorrect predictions."""
    plt.figure(figsize=(10, 6))
    plt.hist(uncertainties[correct_mask], bins=50, alpha=0.7, label='Correct', color='green')
    plt.hist(uncertainties[~correct_mask], bins=50, alpha=0.7, label='Incorrect', color='red')
    plt.xlabel('Uncertainty', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Uncertainty Distribution: Correct vs Incorrect Predictions', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✅ Saved uncertainty plot: {output_path}")


def _safe_stats(values):
    """Return mean/std with 0.0 defaults for empty arrays."""
    if values is None or len(values) == 0:
        return 0.0, 0.0
    return float(np.mean(values)), float(np.std(values))


def main():
    parser = argparse.ArgumentParser(description='Evaluate Paper 4: Clinical Deployment')
    parser.add_argument('--model_path', type=str, default='checkpoints/robust_model.pt',
                       help='Path to model checkpoint')
    parser.add_argument('--dataset', type=str, default='bmc',
                       help='Dataset to evaluate on')
    parser.add_argument('--data_path', type=str, default='../../..',
                       help='Path to dataset root')
    parser.add_argument('--output_dir', type=str, default='results/evaluation',
                       help='Output directory for results')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--adversarial', action='store_true',
                       help='Evaluate on adversarial examples')
    parser.add_argument('--epsilon', type=float, default=0.03,
                       help='Adversarial perturbation strength')
    parser.add_argument('--save_predictions', action='store_true',
                       help='Save per-image predictions for pathological validation')
    args = parser.parse_args()
    
    # Check for GPU availability
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print('✅ CUDA available: True')
        print(f'GPU: {torch.cuda.get_device_name(0)}')
        print(f'GPU count: {torch.cuda.device_count()}')
    else:
        device = torch.device('cpu')
        print('⚠️  CUDA not available, using CPU (this will be slow!)')
    
    print(f'Using device: {device}')
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load model
    loader = UnifiedDataLoader(base_path=args.data_path)
    train_loader = loader.get_dataloader(args.dataset, 'train', batch_size=1)
    num_classes = len(train_loader.dataset.classes) if hasattr(train_loader.dataset, 'classes') else 2
    class_names = train_loader.dataset.classes if hasattr(train_loader.dataset, 'classes') else ['Class 0', 'Class 1']
    
    model = RobustClassifier(num_classes=num_classes).to(device)
    
    if os.path.exists(args.model_path):
        try:
            checkpoint = torch.load(args.model_path, map_location=device)
            # Handle both state_dict and full checkpoint formats
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            else:
                # Try loading with strict=False to handle class mismatch
                model.load_state_dict(checkpoint, strict=False)
            print(f'✅ Loaded model from {args.model_path}')
        except RuntimeError as e:
            print(f'⚠️  Warning: Could not fully load checkpoint: {e}')
            print('   Continuing with partially loaded or randomly initialized model...')
    else:
        print(f'⚠️  Model not found at {args.model_path}, using random weights')
    
    # Load test data
    test_loader = loader.get_dataloader(
        args.dataset, 'test', batch_size=args.batch_size,
        transform=get_test_transforms(224)
    )
    
    eval_type = 'adversarial' if args.adversarial else 'clean'
    print(f'\nEvaluating on {args.dataset} dataset ({eval_type})...')
    results = evaluate_model(model, test_loader, device, args.adversarial, args.epsilon)
    
    # Save per-image predictions if requested
    if args.save_predictions:
        import json
        predictions_data = {
            'dataset': args.dataset,
            'predictions': results['predictions'].tolist(),
            'labels': results['labels'].tolist(),
            'probabilities': results['probabilities'].tolist(),
            'uncertainties': results['uncertainties'].tolist() if 'uncertainties' in results else None,
            'class_names': class_names,
            'eval_type': eval_type
        }
        predictions_file = os.path.join(args.output_dir, f'predictions_{eval_type}.json')
        with open(predictions_file, 'w') as f:
            json.dump(predictions_data, f, indent=2)
        print(f'✅ Saved per-image predictions to {predictions_file}')
    
    # Compute metrics
    metrics = compute_all_metrics(
        results['labels'],
        results['predictions'],
        results['probabilities'],
        class_names
    )
    
    # Add uncertainty metrics
    correct_mask = results['predictions'] == results['labels']
    correct_unc = results['uncertainties'][correct_mask]
    incorrect_unc = results['uncertainties'][~correct_mask]
    mean_correct, std_correct = _safe_stats(correct_unc)
    mean_incorrect, std_incorrect = _safe_stats(incorrect_unc)
    metrics['uncertainty'] = {
        'mean_correct': mean_correct,
        'mean_incorrect': mean_incorrect,
        'std_correct': std_correct,
        'std_incorrect': std_incorrect
    }
    
    # Print results
    print('\n' + '='*60)
    print(f'EVALUATION RESULTS ({eval_type.upper()})')
    print('='*60)
    print(f"Accuracy: {metrics['accuracy']*100:.2f}%")
    print(f"Precision: {metrics['precision']*100:.2f}%")
    print(f"Recall: {metrics['recall']*100:.2f}%")
    print(f"F1 Score: {metrics['f1']*100:.2f}%")
    if 'roc_auc' in metrics:
        print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
    print("\nUncertainty Metrics:")
    print(f"  Mean (correct): {metrics['uncertainty']['mean_correct']:.4f}")
    print(f"  Mean (incorrect): {metrics['uncertainty']['mean_incorrect']:.4f}")
    
    # Generate figures
    print('\n📊 Generating figures...')
    cm = np.array(metrics['confusion_matrix'])
    plot_confusion_matrix(
        cm, class_names,
        os.path.join(args.output_dir, f'confusion_matrix_{eval_type}.png'),
        title=f'Confusion Matrix - {args.dataset} ({eval_type})'
    )
    
    plot_roc_curve(
        results['labels'], results['probabilities'], class_names,
        os.path.join(args.output_dir, f'roc_curve_{eval_type}.png'),
        title=f'ROC Curve - {args.dataset} ({eval_type})'
    )
    
    plot_uncertainty_distribution(
        results['uncertainties'], correct_mask,
        os.path.join(args.output_dir, 'uncertainty_distribution.png')
    )
    
    # Generate tables
    print('\n📋 Generating tables...')
    method_name = f'Robust Classifier ({eval_type})'
    generate_latex_table(
        metrics, args.dataset, method_name,
        os.path.join(args.output_dir, f'results_table_{eval_type}.tex'),
        caption=f'Clinical Deployment Results on {args.dataset} Dataset ({eval_type})'
    )
    
    # Save report
    save_evaluation_report(
        metrics, os.path.join(args.output_dir, f'evaluation_report_{eval_type}.json'),
        args.dataset, method_name
    )
    
    print(f'\n✅ Evaluation complete! Results saved to {args.output_dir}')


if __name__ == '__main__':
    main()
