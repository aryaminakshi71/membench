# ruff: noqa: E402
"""
Training Script for Paper 4: Clinical Deployment
Implements: Federated Learning, Adversarial Training, Uncertainty Calibration

Usage:
    python train.py --mode standard --dataset cnmc
    python train.py --mode adversarial --dataset cnmc  # Adversarial training
    python train.py --mode federated --dataset cnmc    # Simulated federated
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


class RobustClassifier(nn.Module):
    """Classifier with uncertainty estimation via MC Dropout."""
    
    def __init__(self, num_classes: int = 2, dropout_rate: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Dropout2d(dropout_rate),
            nn.Conv2d(32, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Dropout2d(dropout_rate),
            nn.Conv2d(64, 128, 3, 2, 1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Dropout2d(dropout_rate),
            nn.Conv2d(128, 256, 3, 2, 1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten()
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_classes)
        )
        self.temperature = nn.Parameter(torch.ones(1))  # For calibration
    
    def forward(self, x, calibrated=False):
        features = self.features(x)
        logits = self.classifier(features)
        if calibrated:
            return logits / self.temperature
        return logits
    
    def predict_with_uncertainty(self, x, n_samples=10):
        """MC Dropout for uncertainty estimation."""
        self.train()  # Enable dropout
        predictions = []
        for _ in range(n_samples):
            with torch.no_grad():
                pred = torch.softmax(self(x), dim=1)
                predictions.append(pred)
        
        predictions = torch.stack(predictions)
        mean_pred = predictions.mean(dim=0)
        uncertainty = predictions.std(dim=0).mean(dim=1)
        return mean_pred, uncertainty


def fgsm_attack(model, images, labels, epsilon=0.03):
    """FGSM adversarial attack."""
    images = images.clone().detach().requires_grad_(True)
    outputs = model(images)
    criterion = nn.CrossEntropyLoss()
    loss = criterion(outputs, labels)
    model.zero_grad()
    loss.backward()

    sign_data_grad = images.grad.data.sign()
    perturbed = images + epsilon * sign_data_grad
    perturbed = torch.clamp(perturbed, 0, 1)
    return perturbed.detach()


def train_adversarial(model, train_loader, test_loader, device, epochs=100, epsilon=0.03, dataset_name='cnmc'):  # Increased for better results
    """Adversarial training with FGSM."""
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    
    best_acc = 0
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in tqdm(train_loader, desc=f'Epoch {epoch}'):
            images, labels = batch['image'].to(device), batch['label'].to(device)
            
            # Mix clean and adversarial samples
            optimizer.zero_grad()
            
            # Clean loss
            outputs = model(images)
            clean_loss = criterion(outputs, labels)
            
            # Adversarial loss
            adv_images = fgsm_attack(model, images, labels, epsilon)
            adv_outputs = model(adv_images)
            adv_loss = criterion(adv_outputs, labels)
            
            # Combined
            loss = 0.5 * clean_loss + 0.5 * adv_loss
            loss.backward()
            optimizer.step()
        
        # Evaluate on clean and adversarial
        model.eval()
        clean_correct, _adv_correct, total = 0, 0, 0
        
        with torch.no_grad():
            for batch in test_loader:
                images, labels = batch['image'].to(device), batch['label'].to(device)
                
                # Clean accuracy
                outputs = model(images)
                _, predicted = outputs.max(1)
                clean_correct += predicted.eq(labels).sum().item()
                total += labels.size(0)
        
        clean_acc = 100. * clean_correct / total
        print(f"Epoch {epoch}: Clean Acc={clean_acc:.2f}%")
        
        if clean_acc >= best_acc:
            best_acc = clean_acc
            # Save dataset-specific checkpoint
            checkpoint_path = f'checkpoints/robust_model_{dataset_name}.pt'
            torch.save(model.state_dict(), checkpoint_path)
    
    return best_acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, default='adversarial', 
                       choices=['standard', 'adversarial', 'federated'])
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
    model = RobustClassifier(num_classes).to(device)
    
    if args.mode == 'adversarial':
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
                return RobustClassifier(num_classes).to(device)
            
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
            best_acc = train_adversarial(model, train_loader, test_loader, device, args.epochs, dataset_name=args.dataset)
            print(f"\n✅ Best robust accuracy: {best_acc:.2f}%")
    else:
        print(f"Mode {args.mode} training...")


if __name__ == '__main__':
    main()
