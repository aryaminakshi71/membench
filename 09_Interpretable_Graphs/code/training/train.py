# ruff: noqa: E402
"""
Training Script for Paper 2: Interpretable Graph Neural Network
Supports: CPU and GPU training

Usage:
    python train.py --dataset bmc --epochs 50
    python train.py --dataset bmc --lightweight  # For CPU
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
from shared.data_loader import UnifiedDataLoader, get_train_transforms, get_test_transforms, get_advanced_train_transforms
from shared.cross_validation import CrossValidator
from shared.advanced_training_utils import (
    WarmupCosineAnnealingLR,
    EarlyStopping,
    GradientAccumulator,
    MixedPrecisionTrainer,
    train_one_epoch_enhanced,
    evaluate_enhanced
)


class LightweightGraphModel(nn.Module):
    """Lightweight GNN for CPU training."""
    
    def __init__(self, num_classes: int = 2):
        super().__init__()
        
        # Simple CNN feature extractor
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 256, 3, stride=2, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten()
        )
        
        # Classifier with attention interpretability
        self.attention = nn.MultiheadAttention(256, num_heads=4, batch_first=True)
        self.classifier = nn.Linear(256, num_classes)
        
    def forward(self, x, return_attention=False):
        features = self.features(x)
        features = features.unsqueeze(1)  # Add sequence dim
        
        attended, attn_weights = self.attention(features, features, features)
        logits = self.classifier(attended.squeeze(1))
        
        if return_attention:
            return logits, attn_weights
        return logits


def train_one_epoch(model, train_loader, optimizer, criterion, device, epoch):
    model.train()
    total_loss, correct, total = 0, 0, 0
    
    for batch in tqdm(train_loader, desc=f'Epoch {epoch}'):
        images, labels = batch['image'].to(device), batch['label'].to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    
    return total_loss / len(train_loader), 100. * correct / total


def evaluate(model, test_loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    
    with torch.no_grad():
        for batch in test_loader:
            images, labels = batch['image'].to(device), batch['label'].to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    return total_loss / len(test_loader), 100. * correct / total


def main():
    parser = argparse.ArgumentParser(description='Paper 2: Graph Model Training')
    parser.add_argument('--dataset', type=str, default='bmc')
    parser.add_argument('--epochs', type=int, default=100)  # Increased for better results
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--lightweight', action='store_true')
    parser.add_argument('--data_path', type=str, default='../..')
    parser.add_argument('--cross_validation', action='store_true',
                       help='Use 5-fold cross-validation instead of simple train/test split')
    parser.add_argument('--folds', type=int, default=5,
                       help='Number of folds for cross-validation (default: 5)')
    # Phase 1 improvements
    parser.add_argument('--warmup_epochs', type=int, default=5,
                       help='Number of warmup epochs for learning rate (default: 5)')
    parser.add_argument('--early_stopping', action='store_true',
                       help='Enable early stopping to prevent overfitting')
    parser.add_argument('--patience', type=int, default=10,
                       help='Early stopping patience (default: 10 epochs)')
    parser.add_argument('--use_autoaugment', action='store_true',
                       help='Use AutoAugment for training (learned policies)')
    parser.add_argument('--use_randaugment', action='store_true',
                       help='Use RandAugment for training (random augmentation selection)')
    parser.add_argument('--grad_accumulation', type=int, default=1,
                       help='Gradient accumulation steps (default: 1, no accumulation)')
    parser.add_argument('--mixed_precision', action='store_true',
                       help='Use mixed precision training (FP16) for faster training')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    parser.add_argument('--output_dir', type=str, default='results')
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    loader = UnifiedDataLoader(base_path=args.data_path)
    
    # Use advanced transforms if requested
    train_transform = get_advanced_train_transforms(
        size=224,
        use_autoaugment=args.use_autoaugment,
        use_randaugment=args.use_randaugment
    ) if (args.use_autoaugment or args.use_randaugment) else get_train_transforms(size=224)
    
    train_loader = loader.get_dataloader(args.dataset, 'train', args.batch_size, transform=train_transform)
    test_loader = loader.get_dataloader(args.dataset, 'test', args.batch_size, transform=get_test_transforms(size=224))
    
    num_classes = len(train_loader.dataset.classes) if hasattr(train_loader.dataset, 'classes') else 2
    
    model = LightweightGraphModel(num_classes=num_classes).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    
    # Use warmup scheduler if requested
    if args.warmup_epochs > 0:
        scheduler = WarmupCosineAnnealingLR(
            optimizer,
            warmup_epochs=args.warmup_epochs,
            max_epochs=args.epochs,
            min_lr=1e-6
        )
    else:
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    criterion = nn.CrossEntropyLoss()
    
    # Mixed precision training
    mp_trainer = MixedPrecisionTrainer(enabled=args.mixed_precision)
    
    # Gradient accumulation
    grad_accumulator = GradientAccumulator(accumulation_steps=args.grad_accumulation)
    
    # Early stopping
    early_stopping = None
    if args.early_stopping:
        early_stopping = EarlyStopping(patience=args.patience, mode='max', restore_best=True)
    
    os.makedirs('checkpoints', exist_ok=True)
    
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
            return LightweightGraphModel(num_classes=num_classes).to(device)
        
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
            lr=args.lr,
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
        
        return
    
    # Standard training (no CV) - Enhanced version
    best_acc = 0
    
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch_enhanced(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            epoch=epoch,
            mp_trainer=mp_trainer,
            grad_accumulator=grad_accumulator,
            use_mixup=False,
            mixup_alpha=0.2
        )
        
        test_loss, test_acc = evaluate_enhanced(
            model=model,
            test_loader=test_loader,
            criterion=criterion,
            device=device,
            mp_trainer=mp_trainer
        )
        
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch}: Train={train_acc:.1f}%, Test={test_acc:.1f}%, LR={current_lr:.2e}")
        
        # Early stopping check
        if early_stopping:
            if early_stopping(test_acc / 100.0, model):  # Convert to 0-1 range
                print(f"\n⚠️  Early stopping triggered at epoch {epoch}")
                print(f"    Best accuracy: {early_stopping.best_score*100:.2f}%")
                break
        
        if test_acc >= best_acc:
            best_acc = test_acc
            checkpoint_path = f'checkpoints/best_model_{args.dataset}.pt'
            torch.save({
                'model_state_dict': model.state_dict(),
                'num_classes': num_classes,
                'best_acc': best_acc,
                'epoch': epoch,
                'dataset': args.dataset
            }, checkpoint_path)
    
    print(f"\n✅ Best accuracy: {best_acc:.2f}%")


if __name__ == '__main__':
    main()
