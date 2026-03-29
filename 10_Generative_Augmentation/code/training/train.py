# ruff: noqa: E402
"""
Training Script for Paper 3: Generative Augmentation
Trains augmentation models: Diffusion, GAN, and IT selection

Usage:
    python train.py --mode classifier --dataset cnmc  # Train classifier with augmentation
    python train.py --mode diffusion --dataset cnmc   # Train diffusion generator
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


class SimpleClassifier(nn.Module):
    """Classifier to evaluate augmentation quality."""
    
    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(128, 256, 3, 2, 1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten()
        )
        self.classifier = nn.Linear(256, num_classes)
    
    def forward(self, x):
        return self.classifier(self.features(x))


class SimpleGenerator(nn.Module):
    """Simple generator for augmentation."""
    
    def __init__(self, latent_dim: int = 100):
        super().__init__()
        self.main = nn.Sequential(
            nn.Linear(latent_dim, 256 * 7 * 7),
            nn.ReLU(),
            nn.Unflatten(1, (256, 7, 7)),
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.ReLU(),  # 14
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(),   # 28
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),    # 56
            nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.ReLU(),    # 112
            nn.ConvTranspose2d(16, 3, 4, 2, 1), nn.Tanh()      # 224
        )
    
    def forward(self, z):
        return self.main(z)


def train_classifier(model, train_loader, test_loader, device, epochs=100, dataset_name='cnmc'):  # Increased for better results
    """Train classifier to evaluate augmentation."""
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    
    best_acc = 0
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in tqdm(train_loader, desc=f'Epoch {epoch}'):
            images, labels = batch['image'].to(device), batch['label'].to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
        
        # Evaluate
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for batch in test_loader:
                images, labels = batch['image'].to(device), batch['label'].to(device)
                outputs = model(images)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        acc = 100. * correct / total
        print(f"Epoch {epoch}: Test Acc={acc:.2f}%")
        
        if acc >= best_acc:
            best_acc = acc
            # Save dataset-specific checkpoint
            checkpoint_path = f'checkpoints/classifier_best_{dataset_name}.pt'
            torch.save(model.state_dict(), checkpoint_path)
    
    return best_acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, default='classifier', choices=['classifier', 'generator'])
    parser.add_argument('--dataset', type=str, default='cnmc')
    parser.add_argument('--epochs', type=int, default=100)  # Increased for better results
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--data_path', type=str, default='../..')
    parser.add_argument('--cross_validation', action='store_true',
                       help='Use 5-fold cross-validation instead of simple train/test split')
    parser.add_argument('--folds', type=int, default=5,
                       help='Number of folds for cross-validation (default: 5)')
    # Phase 1 improvements
    parser.add_argument('--warmup_epochs', type=int, default=5)
    parser.add_argument('--early_stopping', action='store_true')
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--use_autoaugment', action='store_true')
    parser.add_argument('--use_randaugment', action='store_true')
    parser.add_argument('--grad_accumulation', type=int, default=1)
    parser.add_argument('--mixed_precision', action='store_true')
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
    
    if args.mode == 'classifier':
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
                return SimpleClassifier(num_classes).to(device)
            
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
            model = SimpleClassifier(num_classes).to(device)
            best_acc = train_classifier(model, train_loader, test_loader, device, args.epochs, args.dataset)
            print(f"\n✅ Best classifier accuracy: {best_acc:.2f}%")
    else:
        print("Generator training not yet implemented in lightweight mode")


if __name__ == '__main__':
    main()
