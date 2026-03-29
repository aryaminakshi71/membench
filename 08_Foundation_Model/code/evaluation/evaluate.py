"""
Evaluation Script for Unified Foundation Model
Comprehensive evaluation including cross-lab generalization
"""
import sys
from pathlib import Path

# Add paths for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import os
import torch
import numpy as np
from torch.utils.data import DataLoader
from typing import Optional
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
import matplotlib.pyplot as plt
# Lazy import seaborn to avoid scipy/numpy compatibility issues
try:
    import seaborn as sns
    SEABORN_AVAILABLE = True
except (ImportError, TypeError):
    SEABORN_AVAILABLE = False
    sns = None
from tqdm import tqdm


from models import create_foundation_model
try:
    from utils.dataset import HematologyDataset, get_transforms
except ImportError:
    try:
        from shared.data_loader import get_test_transforms as get_transforms
        HematologyDataset = None
    except ImportError:
        HematologyDataset = None
        get_transforms = None


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate Unified Foundation Model')
    
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--test_dir', type=str, required=True,
                        help='Path to test dataset')
    parser.add_argument('--output_dir', type=str, default='results/evaluation',
                        help='Output directory for results')
    
    parser.add_argument('--model_config', type=str, default='base')
    parser.add_argument('--num_classes', type=int, default=2)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=4)
    
    # Cross-lab evaluation
    parser.add_argument('--cross_lab', action='store_true',
                        help='Evaluate cross-lab generalization')
    parser.add_argument('--stain_invariance', action='store_true',
                        help='Evaluate stain invariance metrics')
    parser.add_argument('--save_predictions', action='store_true',
                        help='Save per-image predictions for pathological validation')
    
    return parser.parse_args()


def evaluate(model, dataloader, device):
    """Evaluate model and return predictions."""
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    all_features = []
    all_stain_preds = []
    all_stain_labels = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Evaluating'):
            images = batch['image'].to(device)
            labels = batch['label']
            outputs = {}
            
            # Handle both foundation model (with mode='classify') and regular models
            try:
                outputs = model(images, mode='classify')
                if isinstance(outputs, dict):
                    logits = outputs.get('logits', outputs.get('classification', outputs.get('main', None)))
                    features = outputs.get('features', outputs.get('embedding', torch.zeros(images.size(0), 512).to(device)))
                else:
                    logits = outputs
                    features = torch.zeros(images.size(0), 512).to(device)
            except (TypeError, RuntimeError):
                # Fallback for regular models
                try:
                    outputs = model(images)
                    if isinstance(outputs, dict):
                        logits = outputs.get('logits', outputs.get('classification', outputs.get('main', None)))
                        features = outputs.get('features', torch.zeros(images.size(0), 512).to(device))
                    else:
                        logits = outputs
                        features = torch.zeros(images.size(0), 512).to(device)
                except Exception:
                    # Last resort: assume model returns logits directly
                    logits = model(images)
                    features = torch.zeros(images.size(0), 512).to(device)
            
            probs = torch.softmax(logits, dim=1)
            preds = probs.argmax(dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())
            all_features.extend(features.cpu().numpy())
            
            if isinstance(outputs, dict) and 'stain_logits' in outputs and 'stain_label' in batch:
                stain_preds = outputs['stain_logits'].argmax(dim=1)
                all_stain_preds.extend(stain_preds.cpu().numpy())
                all_stain_labels.extend(batch['stain_label'].numpy())
    
    return {
        'predictions': np.array(all_preds),
        'labels': np.array(all_labels),
        'probabilities': np.array(all_probs),
        'features': np.array(all_features),
        'stain_predictions': np.array(all_stain_preds) if all_stain_preds else None,
        'stain_labels': np.array(all_stain_labels) if all_stain_labels else None
    }


def compute_metrics(labels, predictions, probabilities, class_names=None):
    """Compute comprehensive metrics."""
    if labels is None or predictions is None or len(labels) == 0 or len(predictions) == 0:
        empty_cm = np.zeros((1, 1), dtype=int)
        return {
            'accuracy': 0.0,
            'precision': 0.0,
            'recall': 0.0,
            'f1': 0.0,
            'confusion_matrix': empty_cm,
            'classification_report': "No evaluation samples found (empty labels/predictions)."
        }

    metrics = {
        'accuracy': accuracy_score(labels, predictions),
        'precision': precision_score(labels, predictions, average='weighted'),
        'recall': recall_score(labels, predictions, average='weighted'),
        'f1': f1_score(labels, predictions, average='weighted'),
        'confusion_matrix': confusion_matrix(labels, predictions),
    }
    
    # ROC-AUC for binary classification
    if len(np.unique(labels)) == 2:
        metrics['roc_auc'] = roc_auc_score(labels, probabilities[:, 1])
    
    # Per-class metrics
    # Handle edge case when all predictions are the same class
    unique_preds = np.unique(predictions)
    unique_labels = np.unique(labels)
    all_classes = sorted(list(set(unique_preds) | set(unique_labels)))
    
    try:
        metrics['classification_report'] = classification_report(
            labels, predictions, 
            target_names=class_names,
            labels=all_classes,
            zero_division=0
        )
    except ValueError as e:
        # Fallback if classification_report fails
        print(f"⚠️  Warning: classification_report failed: {e}")
        metrics['classification_report'] = f"Error generating report: {e}"
    
    return metrics


def plot_confusion_matrix(cm, class_names, output_path):
    """Plot and save confusion matrix."""
    if cm is None or cm.size == 0:
        cm = np.zeros((1, 1), dtype=int)
        class_names = class_names or ['Unknown']

    plt.figure(figsize=(8, 6))
    if SEABORN_AVAILABLE and sns is not None:
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=class_names, yticklabels=class_names)
    else:
        # Fallback to matplotlib imshow if seaborn not available
        plt.imshow(cm, interpolation='nearest', cmap='Blues')
        plt.colorbar()
        tick_marks = np.arange(len(class_names))
        plt.xticks(tick_marks, class_names, rotation=45)
        plt.yticks(tick_marks, class_names)
        # Add text annotations
        thresh = cm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, format(cm[i, j], 'd'),
                        horizontalalignment="center",
                        color="white" if cm[i, j] > thresh else "black")
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def evaluate_stain_invariance(stain_predictions, stain_labels):
    """
    Evaluate stain invariance.
    Lower stain classification accuracy = better stain invariance.
    """
    if stain_predictions is None or stain_labels is None:
        return None
    
    stain_acc = accuracy_score(stain_labels, stain_predictions)
    
    # Perfect stain invariance would be random (50% for binary)
    num_domains = len(np.unique(stain_labels))
    random_acc = 1.0 / num_domains
    
    # Stain invariance score (higher is better)
    invariance_score = 1.0 - (stain_acc - random_acc) / (1.0 - random_acc)
    
    return {
        'stain_accuracy': stain_acc,
        'random_baseline': random_acc,
        'invariance_score': invariance_score
    }


def infer_dataset_name(test_dir: str) -> Optional[str]:
    """Infer dataset key from a user-provided test directory path."""
    value = test_dir.lower()
    aliases = {
        'cnmc': ['cnmc'],
        'blood_cancer': ['blood_cancer', 'blood cancer'],
        'bmc': ['bmc', 'bone marrow'],
        'all_idb': ['all_idb', 'all-idb', 'all idb'],
        'idb': ['idb'],
        'aml': ['aml', 'aml_data'],
        'multi_cancer': ['multi_cancer', 'multi cancer'],
        'blood_cell_all': ['blood_cell_all', 'blood cell cancer [all]', 'blood cell cancer']
    }
    for dataset_key, keys in aliases.items():
        if any(k in value for k in keys):
            return dataset_key
    return None


def infer_loader_base_path(test_dir: str) -> Path:
    """Pick a valid UnifiedDataLoader base path (expects <base>/dataset/*)."""
    project_root = Path(__file__).resolve().parents[3]
    if (project_root / 'dataset').exists():
        return project_root

    resolved = Path(test_dir).resolve()
    current = resolved
    while current != current.parent:
        if (current / 'dataset').exists():
            return current
        current = current.parent
    return resolved.parent


def main():
    args = parse_args()
    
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
    model = create_foundation_model(
        config=args.model_config,
        num_classes=args.num_classes
    )
    
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model checkpoint not found: {args.model_path}")
    
    try:
        checkpoint = torch.load(args.model_path, map_location=device)
    except Exception as e:
        raise RuntimeError(f"Failed to load checkpoint from {args.model_path}: {e}")
    
    try:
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
    model = model.to(device)
    
    # Data loading - use UnifiedDataLoader from shared
    try:
        from shared.data_loader import UnifiedDataLoader, get_test_transforms
        dataset_name = infer_dataset_name(args.test_dir)
        loader_base = infer_loader_base_path(args.test_dir)
        loader = UnifiedDataLoader(base_path=str(loader_base))
        if dataset_name:
            test_loader = loader.get_dataloader(
                dataset_name,
                split='test',
                batch_size=args.batch_size,
                transform=get_test_transforms(224)
            )
            class_names = test_loader.dataset.classes if hasattr(test_loader.dataset, 'classes') else ['Normal', 'Abnormal']
        else:
            raise ValueError(f"Could not identify dataset from path: {args.test_dir}")
    except Exception as e:
        print(f"⚠️  Error using UnifiedDataLoader: {e}")
        print("   Using fallback...")
        if HematologyDataset and get_transforms:
            _, test_transform = get_transforms()
            test_dataset = HematologyDataset(
                root_dir=args.test_dir,
                split='test',
                transform=test_transform
            )
            test_loader = DataLoader(
                test_dataset,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers
            )
            class_names = ['Normal', 'Abnormal']
        else:
            raise RuntimeError(f"Cannot load data: {e}")
    
    # Evaluate
    results = evaluate(model, test_loader, device)
    
    # Save per-image predictions if requested
    if args.save_predictions:
        import json
        predictions_data = {
            'dataset': args.test_dir,
            'predictions': results['predictions'].tolist(),
            'labels': results['labels'].tolist(),
            'probabilities': results['probabilities'].tolist(),
            'class_names': class_names
        }
        if results.get('features') is not None:
            # Don't save features (too large), just note they exist
            predictions_data['has_features'] = True
        predictions_file = os.path.join(args.output_dir, 'predictions.json')
        with open(predictions_file, 'w') as f:
            json.dump(predictions_data, f, indent=2)
        print(f'✅ Saved per-image predictions to {predictions_file}')
    
    # Compute metrics
    if not class_names:
        class_names = ['Normal', 'Abnormal']
    metrics = compute_metrics(
        results['labels'],
        results['predictions'],
        results['probabilities'],
        class_names
    )
    
    # Print results
    print('\n' + '='*50)
    print('EVALUATION RESULTS')
    print('='*50)
    print(f"Accuracy: {metrics['accuracy']*100:.2f}%")
    print(f"Precision: {metrics['precision']*100:.2f}%")
    print(f"Recall: {metrics['recall']*100:.2f}%")
    print(f"F1 Score: {metrics['f1']*100:.2f}%")
    if 'roc_auc' in metrics:
        print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
    print('\nClassification Report:')
    print(metrics['classification_report'])
    
    # Plot confusion matrix
    plot_confusion_matrix(
        metrics['confusion_matrix'],
        class_names,
        os.path.join(args.output_dir, 'confusion_matrix.png')
    )
    
    # Stain invariance evaluation
    if args.stain_invariance:
        stain_metrics = evaluate_stain_invariance(
            results['stain_predictions'],
            results['stain_labels']
        )
        if stain_metrics:
            print('\n' + '='*50)
            print('STAIN INVARIANCE METRICS')
            print('='*50)
            print(f"Stain Classification Accuracy: {stain_metrics['stain_accuracy']*100:.2f}%")
            print(f"Random Baseline: {stain_metrics['random_baseline']*100:.2f}%")
            print(f"Invariance Score: {stain_metrics['invariance_score']:.4f}")
    
    # Save results
    np.savez(
        os.path.join(args.output_dir, 'evaluation_results.npz'),
        predictions=results['predictions'],
        labels=results['labels'],
        probabilities=results['probabilities'],
        features=results['features']
    )
    
    print(f'\nResults saved to {args.output_dir}')


if __name__ == '__main__':
    main()
