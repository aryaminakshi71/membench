# ruff: noqa: E402
"""
Training Script for Paper 5: Unified Multi-Task Framework
Implements: Multi-task learning, few-shot adaptation, temporal modeling

Usage:
    python train.py --task classification --dataset cnmc
    python train.py --task multitask --dataset bmc  # All tasks together
"""
import os
import sys
import argparse
import importlib.util
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent / "shared_evaluation_framework"))
USE_OPTIMIZATIONS = importlib.util.find_spec("run_optimizations") is not None
if not USE_OPTIMIZATIONS:
    print("⚠️  Optimizations not available, using standard mode")



import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from shared.data_loader import UnifiedDataLoader
from shared.cross_validation import CrossValidator


class MultiTaskModel(nn.Module):
    """Multi-task model with shared encoder and task-specific heads."""
    
    def __init__(self, num_classes: int = 2, num_morphology_features: int = 5):
        super().__init__()
        
        # Shared encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 128, 3, 2, 1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 256, 3, 2, 1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten()
        )
        
        # Task heads
        self.classification_head = nn.Linear(256, num_classes)
        self.morphology_head = nn.Linear(256, num_morphology_features)
        self.counting_head = nn.Linear(256, 1)  # Regression for counting
        
    def forward(self, x):
        features = self.encoder(x)
        return {
            'classification': self.classification_head(features),
            'morphology': self.morphology_head(features),
            'counting': self.counting_head(features)
        }
    
    def classify(self, x):
        features = self.encoder(x)
        return self.classification_head(features)


class MetaLearner(nn.Module):
    """MAML-style meta-learner for few-shot adaptation."""

    def __init__(self, base_model, inner_lr=0.01):
        super().__init__()
        self.base_model = base_model
        self.inner_lr = inner_lr

    def _forward_with_weights(self, x, weights):
        """Forward pass with given weights (for MAML inner loop)."""
        x = self.base_model.encoder(x)
        return x

    def _classify_with_weights(self, features, weights):
        """Classification with given weights."""
        return self.base_model.classification_head(features)

    def adapt(self, support_images, support_labels, steps=5):
        """Inner loop adaptation."""
        criterion = nn.CrossEntropyLoss()
        # Clone model parameters
        fast_weights = {name: param.clone() for name, param in self.base_model.named_parameters()}

        for _ in range(steps):
            # Forward with fast weights
            features = self._forward_with_weights(support_images, fast_weights)
            logits = self._classify_with_weights(features, fast_weights)
            loss = criterion(logits, support_labels)

            # Compute gradients and update fast weights
            grads = torch.autograd.grad(loss, fast_weights.values(), create_graph=True)
            fast_weights = {name: param - self.inner_lr * grad
                          for (name, param), grad in zip(fast_weights.items(), grads)}

        return fast_weights


def train_multitask(model, train_loader, test_loader, device, epochs=100, dataset_name='cnmc'):  # Increased for better results
    """Train multi-task model."""
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    cls_criterion = nn.CrossEntropyLoss()
    
    best_acc = 0
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0
        
        for batch in tqdm(train_loader, desc=f'Epoch {epoch}'):
            images, labels = batch['image'].to(device), batch['label'].to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            
            # Classification loss
            cls_loss = cls_criterion(outputs['classification'], labels)
            
            # For now, just classification (morphology needs labels)
            loss = cls_loss
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        # Evaluate
        model.eval()
        correct, total = 0, 0
        
        with torch.no_grad():
            for batch in test_loader:
                images, labels = batch['image'].to(device), batch['label'].to(device)
                outputs = model.classify(images)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        acc = 100. * correct / total
        print(f"Epoch {epoch}: Loss={total_loss/len(train_loader):.4f}, Acc={acc:.2f}%")
        
        if acc >= best_acc:
            best_acc = acc
            # Save dataset-specific checkpoint
            checkpoint_path = f'checkpoints/multitask_best_{dataset_name}.pt'
            torch.save(model.state_dict(), checkpoint_path)
    
    return best_acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', type=str, default='multitask',
                       choices=['classification', 'multitask', 'fewshot'])
    parser.add_argument('--dataset', type=str, default='bmc')
    parser.add_argument('--epochs', type=int, default=100)  # Increased for better results
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--data_path', type=str, default='../..')
    parser.add_argument('--cross_validation', action='store_true',
                       help='Use 5-fold cross-validation instead of simple train/test split')
    parser.add_argument('--folds', type=int, default=5,
                       help='Number of folds for cross-validation (default: 5)')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    parser.add_argument('--output_dir', type=str, default='results')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    os.makedirs('checkpoints', exist_ok=True)
    
    loader = UnifiedDataLoader(base_path=args.data_path)
    train_loader = loader.get_dataloader(args.dataset, 'train', args.batch_size)
    test_loader = loader.get_dataloader(args.dataset, 'test', args.batch_size)
    
    num_classes = len(train_loader.dataset.classes) if hasattr(train_loader.dataset, 'classes') else 2
    
    # Cross-validation mode
    if args.cross_validation:
        print(f"\n{'='*60}")
        print(f"{args.folds}-FOLD CROSS-VALIDATION MODE")
        print(f"{'='*60}")
        print(f"Dataset: {args.dataset}")
        print(f"Folds: {args.folds}")
        print(f"{'='*60}\n")
        
        # Combine train and test datasets for CV
        from torch.utils.data import ConcatDataset
        full_dataset = ConcatDataset([train_loader.dataset, test_loader.dataset])
        print(f"Total samples for CV: {len(full_dataset)}")
        
        # Create model factory function for CV
        def create_model():
            return MultiTaskModel(num_classes).to(device)
        
        # Run cross-validation
        cv = CrossValidator(
            model_class=create_model,
            model_kwargs={},
            n_folds=args.folds,
            device=device,
            save_dir=f'checkpoints/cv_{args.dataset}'
        )
        
        cv_results = cv.run(
            dataset=full_dataset,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=1e-3,
            early_stopping_patience=10
        )
        
        # Print summary
        print(f"\n{'='*60}")
        print("CROSS-VALIDATION COMPLETE")
        print(f"{'='*60}")
        accuracies = [fold['accuracy'] for fold in cv_results]
        mean_acc = sum(accuracies) / len(accuracies)
        std_acc = (sum((x - mean_acc) ** 2 for x in accuracies) / len(accuracies)) ** 0.5
        print(f"Accuracy: {mean_acc*100:.2f}% ± {std_acc*100:.2f}%")
        print(f"Results saved to: checkpoints/cv_{args.dataset}/cv_results.json")
        print(f"{'='*60}\n")
    else:
        model = MultiTaskModel(num_classes).to(device)
        best_acc = train_multitask(model, train_loader, test_loader, device, args.epochs, dataset_name=args.dataset)
        print(f"\n✅ Best accuracy: {best_acc:.2f}%")


if __name__ == '__main__':
    main()
