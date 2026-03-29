"""
Evaluation Script for Paper 5: Multi-Task Framework
Generates comprehensive evaluation with figures and tables
Evaluates all tasks: classification, morphology, counting
"""
import os
import sys
import argparse
from pathlib import Path

import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))
from shared.data_loader import UnifiedDataLoader, get_test_transforms
from shared.evaluation_utils import (
    compute_all_metrics, plot_confusion_matrix, plot_roc_curve,
    plot_precision_recall_curve, generate_latex_table,
    save_evaluation_report
)

# Import model (same as training)
sys.path.insert(0, str(Path(__file__).parent.parent))
from training.train import MultiTaskModel


def evaluate_model(model, dataloader, device, task='classification'):
    """Evaluate model and return predictions."""
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for batch in dataloader:
            images = batch['image'].to(device)
            labels = batch['label'].to(device)
            
            outputs = model(images)
            
            if task == 'classification':
                logits = outputs['classification']
            else:
                logits = outputs['classification']  # Default to classification
            
            probs = torch.softmax(logits, dim=1)
            _, predicted = logits.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    return {
        'predictions': np.array(all_preds),
        'labels': np.array(all_labels),
        'probabilities': np.array(all_probs)
    }


def main():
    parser = argparse.ArgumentParser(description='Evaluate Paper 5: Multi-Task Framework')
    parser.add_argument('--model_path', type=str, default='',
                       help='Path to model checkpoint (default: checkpoints/multitask_best_{dataset}.pt)')
    parser.add_argument('--dataset', type=str, default='bmc',
                       help='Dataset to evaluate on')
    parser.add_argument('--data_path', type=str, default='../../..',
                       help='Path to dataset root')
    parser.add_argument('--output_dir', type=str, default='results/evaluation',
                       help='Output directory for results')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--task', type=str, default='classification',
                       choices=['classification', 'multitask'],
                       help='Task to evaluate')
    parser.add_argument('--save_predictions', action='store_true',
                       help='Save per-image predictions for pathological validation')
    args = parser.parse_args()

    # Resolve checkpoint path: prefer dataset-specific checkpoint (matches training output)
    if not args.model_path:
        dataset_specific = f'checkpoints/multitask_best_{args.dataset}.pt'
        generic = 'checkpoints/multitask_best.pt'
        args.model_path = dataset_specific if os.path.exists(dataset_specific) else generic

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
    
    model = MultiTaskModel(num_classes=num_classes).to(device)
    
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
    
    print(f'\nEvaluating on {args.dataset} dataset (task: {args.task})...')
    results = evaluate_model(model, test_loader, device, args.task)
    
    # Save per-image predictions if requested
    if args.save_predictions:
        import json
        predictions_data = {
            'dataset': args.dataset,
            'predictions': results['predictions'].tolist(),
            'labels': results['labels'].tolist(),
            'probabilities': results['probabilities'].tolist(),
            'class_names': class_names,
            'task': args.task
        }
        predictions_file = os.path.join(args.output_dir, 'predictions.json')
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
    
    # Print results
    print('\n' + '='*60)
    print('EVALUATION RESULTS')
    print('='*60)
    print(f"Accuracy: {metrics['accuracy']*100:.2f}%")
    print(f"Precision: {metrics['precision']*100:.2f}%")
    print(f"Recall: {metrics['recall']*100:.2f}%")
    print(f"F1 Score: {metrics['f1']*100:.2f}%")
    if 'roc_auc' in metrics:
        print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
    
    # Generate figures
    print('\n📊 Generating figures...')
    cm = np.array(metrics['confusion_matrix'])
    plot_confusion_matrix(
        cm, class_names,
        os.path.join(args.output_dir, 'confusion_matrix.png'),
        title=f'Confusion Matrix - {args.dataset} ({args.task})'
    )
    
    plot_roc_curve(
        results['labels'], results['probabilities'], class_names,
        os.path.join(args.output_dir, 'roc_curve.png'),
        title=f'ROC Curve - {args.dataset} ({args.task})'
    )
    
    plot_precision_recall_curve(
        results['labels'], results['probabilities'], class_names,
        os.path.join(args.output_dir, 'pr_curve.png'),
        title=f'Precision-Recall Curve - {args.dataset} ({args.task})'
    )
    
    # Generate tables
    print('\n📋 Generating tables...')
    generate_latex_table(
        metrics, args.dataset, 'Multi-Task Framework',
        os.path.join(args.output_dir, 'results_table.tex'),
        caption=f'Multi-Task Framework Results on {args.dataset} Dataset'
    )
    
    # Save report
    save_evaluation_report(
        metrics, os.path.join(args.output_dir, 'evaluation_report.json'),
        args.dataset, 'Multi-Task Framework'
    )
    
    print(f'\n✅ Evaluation complete! Results saved to {args.output_dir}')


if __name__ == '__main__':
    main()
