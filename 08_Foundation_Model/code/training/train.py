# ruff: noqa: E402
"""
Training Script for Paper 1: Stain-Invariant Foundation Model
Supports: CPU and GPU training, with lightweight options for CPU
Supports: Foundation Model Pretraining + Fine-tuning workflow

Usage:
    # Standard training (single dataset)
    python train.py --dataset cnmc --epochs 50 --batch_size 16
    
    # Foundation model pretraining (on large datasets)
    python train.py --pretrain --pretrain_datasets aml,bmc,cnmc,blood_cell_all --epochs 50
    
    # Fine-tuning on small dataset (using pretrained foundation)
    python train.py --dataset all_idb --foundation_checkpoint checkpoints/foundation_model.pt --epochs 30
"""
import os
import sys
import argparse
import time
import importlib.util
from pathlib import Path
from typing import List
sys.path.append(str(Path(__file__).parent.parent.parent / "shared_evaluation_framework"))
USE_OPTIMIZATIONS = importlib.util.find_spec("run_optimizations") is not None
if not USE_OPTIMIZATIONS:
    print("⚠️  Optimizations not available, using standard mode")



import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset
from tqdm import tqdm

# Add parent directory for shared imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from shared.data_loader import UnifiedDataLoader, get_train_transforms, get_test_transforms, get_advanced_train_transforms
from shared.enhanced_foundation_training import (
    enhanced_pretrain_foundation_model,
    test_time_augmentation,
    LabelSmoothingCrossEntropy
)
from shared.cross_validation import CrossValidator
from shared.advanced_training_utils import (
    WarmupCosineAnnealingLR,
    EarlyStopping,
    GradientAccumulator,
    MixedPrecisionTrainer,
    train_one_epoch_enhanced,
    evaluate_enhanced
)


# =============================================================================
# Lightweight Model for CPU Training
# =============================================================================

class LightweightFoundationModel(nn.Module):
    """Lightweight version for CPU training (~5M parameters)."""
    
    def __init__(self, num_classes: int = 2, num_stain_domains: int = 3):
        super().__init__()
        
        # Lightweight backbone (MobileNet-style)
        self.features = nn.Sequential(
            # Block 1: 224 -> 112
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            # Block 2: 112 -> 56
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # Block 3: 56 -> 28
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            # Block 4: 28 -> 14
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            # Block 5: 14 -> 7
            nn.Conv2d(256, 512, 3, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            
            # Global pooling
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten()
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        
        # Stain domain discriminator (for adversarial training)
        self.stain_discriminator = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_stain_domains)
        )
        
    def forward(self, x, return_features=False):
        features = self.features(x)
        logits = self.classifier(features)
        
        if return_features:
            return logits, features
        return logits
    
    def get_stain_prediction(self, features):
        return self.stain_discriminator(features)


# =============================================================================
# Training Functions
# =============================================================================

def train_one_epoch(model, train_loader, optimizer, criterion, device, epoch):
    """Train for one epoch."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch}')
    for batch in pbar:
        images = batch['image'].to(device)
        labels = batch['label'].to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        # Extract logits from dict if model returns dict
        if isinstance(outputs, dict):
            logits = outputs.get('logits', outputs.get('classification', list(outputs.values())[0]))
        else:
            logits = outputs
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = logits.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        pbar.set_postfix({
            'loss': f'{running_loss/total:.4f}',
            'acc': f'{100.*correct/total:.2f}%'
        })
    
    return running_loss / len(train_loader), 100. * correct / total


def evaluate(model, test_loader, criterion, device, use_tta=False):
    """Evaluate on test set with optional test-time augmentation."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in test_loader:
            images = batch['image'].to(device)
            labels = batch['label'].to(device)
            
            if use_tta:
                # Use test-time augmentation for better accuracy
                pred_probs = test_time_augmentation(model, images)
                _, predicted = pred_probs.max(1)
                # For loss calculation, use regular forward pass
                outputs = model(images)
                if isinstance(outputs, dict):
                    logits = outputs.get('logits', outputs.get('classification', list(outputs.values())[0]))
                else:
                    logits = outputs
                loss = criterion(logits, labels)
            else:
                outputs = model(images)
                # Extract logits from dict if model returns dict
                if isinstance(outputs, dict):
                    logits = outputs.get('logits', outputs.get('classification', list(outputs.values())[0]))
                else:
                    logits = outputs
                loss = criterion(logits, labels)
                _, predicted = logits.max(1)
            
            running_loss += loss.item()
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    return running_loss / len(test_loader), 100. * correct / total


# =============================================================================
# Main Training Loop
# =============================================================================

def pretrain_foundation_model(
    model: nn.Module,
    pretrain_datasets: List[str],
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    data_path: str,
    save_dir: str
):
    """
    Pre-train foundation model on multiple large datasets.
    This learns general features that can be fine-tuned on small datasets.
    """
    print(f"\n{'='*60}")
    print("FOUNDATION MODEL PRETRAINING")
    print(f"{'='*60}")
    print(f"Pre-training on: {', '.join(pretrain_datasets)}")
    print(f"Epochs: {epochs}, Batch Size: {batch_size}, LR: {lr}")
    print(f"{'='*60}\n")
    
    loader = UnifiedDataLoader(base_path=data_path)
    all_datasets = []
    total_samples = 0
    
    # Load all pretraining datasets
    for dataset_name in pretrain_datasets:
        try:
            dataset = loader.get_dataset(
                dataset_name,
                split='train',
                transform=get_train_transforms(size=224)
            )
            all_datasets.append(dataset)
            total_samples += len(dataset)
            print(f"  ✅ Added {dataset_name}: {len(dataset)} samples")
        except Exception as e:
            print(f"  ⚠️  Skipping {dataset_name}: {e}")
    
    if not all_datasets:
        raise ValueError("No datasets available for pretraining!")
    
    # Combine all datasets
    combined_dataset = ConcatDataset(all_datasets)
    train_loader = DataLoader(
        combined_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    print(f"\n📊 Total pretraining samples: {total_samples:,}")
    
    # Get number of classes (should be 2 for binary classification)
    num_classes = 2  # All leukemia datasets are binary
    
    # Reinitialize classifier if needed (in case num_classes differs)
    if hasattr(model, 'classifier'):
        if isinstance(model.classifier, nn.Sequential):
            # Get feature dim from last layer before classifier
            feature_dim = model.classifier[0].in_features if hasattr(model.classifier[0], 'in_features') else 512
            model.classifier = nn.Sequential(
                nn.Linear(feature_dim, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(256, num_classes)
            )
        model.classifier = model.classifier.to(device)
    
    # Optimizer and loss
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()
    
    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    
    # Pretraining loop
    print(f"\nStarting foundation model pretraining for {epochs} epochs...")
    best_loss = float('inf')
    
    start_time = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f'Pretrain Epoch {epoch}/{epochs}')
        for batch in pbar:
            images = batch['image'].to(device)
            labels = batch['label'].to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            
            # Extract logits from dict if model returns dict
            if isinstance(outputs, dict):
                logits = outputs.get('logits', outputs.get('classification', list(outputs.values())[0]))
            else:
                logits = outputs
            
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = logits.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({
                'loss': f'{running_loss/total:.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
        
        avg_loss = running_loss / len(train_loader)
        avg_acc = 100. * correct / total
        scheduler.step()
        
        print(f"Epoch {epoch}: Loss={avg_loss:.4f}, Acc={avg_acc:.2f}%")
        
        # Save best foundation model
        if avg_loss < best_loss:
            best_loss = avg_loss
            foundation_path = f'{save_dir}/foundation_model.pt'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_loss': best_loss,
                'pretrain_datasets': pretrain_datasets,
                'total_samples': total_samples
            }, foundation_path)
            print(f"  → Saved foundation model (Loss: {best_loss:.4f})")
    
    elapsed = time.time() - start_time
    print("\n✅ Foundation model pretraining complete!")
    print(f"Best loss: {best_loss:.4f}")
    print(f"Total time: {elapsed/60:.1f} minutes")
    print(f"Foundation model saved to: {save_dir}/foundation_model.pt")
    
    return model


def load_foundation_checkpoint(
    model: nn.Module,
    checkpoint_path: str,
    device: torch.device,
    num_classes: int,
    freeze_backbone: bool = False
):
    """
    Load foundation model checkpoint and adapt classifier for target dataset.
    
    Args:
        model: Model to load weights into
        checkpoint_path: Path to foundation model checkpoint
        device: Device to load model on
        num_classes: Number of classes for target dataset
        freeze_backbone: If True, freeze feature extractor and only train classifier
    """
    print(f"\n{'='*60}")
    print("LOADING FOUNDATION MODEL")
    print(f"{'='*60}")
    print(f"Checkpoint: {checkpoint_path}")
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Foundation checkpoint not found: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    # Handle both state_dict and full checkpoint formats
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        # If checkpoint is already a state_dict
        state_dict = checkpoint
    
    # Load backbone weights (everything except classifier)
    model_dict = model.state_dict()
    pretrained_dict = {}
    
    for k, v in state_dict.items():
        # Skip classifier if num_classes differs
        if 'classifier' in k:
            continue
        if k in model_dict and model_dict[k].shape == v.shape:
            pretrained_dict[k] = v
    
    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict, strict=False)
    
    print(f"  ✅ Loaded {len(pretrained_dict)} layers from foundation model")
    
    # Reinitialize classifier for target dataset
    if hasattr(model, 'classifier'):
        if isinstance(model.classifier, nn.Sequential):
            # Get feature dim
            feature_dim = model.classifier[0].in_features if hasattr(model.classifier[0], 'in_features') else 512
            model.classifier = nn.Sequential(
                nn.Linear(feature_dim, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(256, num_classes)
            )
        model.classifier = model.classifier.to(device)
        print(f"  ✅ Reinitialized classifier for {num_classes} classes")
    
    # Freeze backbone if requested (for fine-tuning)
    if freeze_backbone:
        for name, param in model.named_parameters():
            if 'classifier' not in name:
                param.requires_grad = False
        print("  ✅ Frozen backbone (only classifier will be trained)")
    else:
        # Use lower learning rate for backbone, higher for classifier
        print("  ✅ Using differential learning rates (backbone: lower, classifier: higher)")
    
    return model


def main():
    parser = argparse.ArgumentParser(description='Paper 1: Foundation Model Training')
    parser.add_argument('--dataset', type=str, default=None,
                       choices=['cnmc', 'bmc', 'all_idb', 'blood_cancer', 'idb', 'aml', 'multi_cancer', 'lymphoma', 'blood_cell_all'],
                       help='Target dataset to train/fine-tune on')
    parser.add_argument('--pretrain', action='store_true',
                       help='Pre-train foundation model on large datasets')
    parser.add_argument('--pretrain_datasets', type=str, default='aml,bmc,cnmc,blood_cell_all',
                       help='Comma-separated list of datasets for pretraining (default: large datasets)')
    parser.add_argument('--foundation_checkpoint', type=str, default=None,
                       help='Path to foundation model checkpoint for fine-tuning')
    parser.add_argument('--freeze_backbone', action='store_true',
                       help='Freeze backbone and only train classifier (for small datasets)')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--finetune_lr', type=float, default=1e-4,
                       help='Learning rate for fine-tuning (lower than pretraining)')
    parser.add_argument('--lightweight', action='store_true',
                       help='Use lightweight model for CPU training')
    parser.add_argument('--data_path', type=str, default='../..',
                       help='Path to dataset folder')
    parser.add_argument('--save_dir', type=str, default='checkpoints')
    parser.add_argument('--checkpoint_dir', type=str, default=None,
                       help='Alias for --save_dir (PBS compatibility)')
    parser.add_argument('--output_dir', type=str, default=None,
                       help='Output directory for results (PBS compatibility)')
    parser.add_argument('--enhanced', action='store_true',
                       help='Use enhanced training with Mixup, CutMix, label smoothing')
    parser.add_argument('--use_tta', action='store_true',
                       help='Use test-time augmentation for evaluation')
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
    args = parser.parse_args()
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    if device.type == 'cpu' and not args.lightweight:
        print("⚠ Warning: CPU training detected. Consider using --lightweight flag.")
    
    # Handle foundation model pretraining
    if args.pretrain:
        # Initialize model
        if args.lightweight:
            model = LightweightFoundationModel(num_classes=2)
        else:
            from models.unified_foundation_model import UnifiedFoundationModel
            model = UnifiedFoundationModel(num_classes=2)
        
        model = model.to(device)
        
        # Parse pretrain datasets
        pretrain_datasets = [d.strip() for d in args.pretrain_datasets.split(',')]
        
        # Pre-train foundation model (enhanced or standard)
        if args.enhanced:
            enhanced_pretrain_foundation_model(
                model=model,
                pretrain_datasets=pretrain_datasets,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                device=device,
                data_path=args.data_path,
                save_dir=args.save_dir,
                use_mixup=True,
                use_cutmix=True,
                label_smoothing=0.1
            )
        else:
            pretrain_foundation_model(
                model=model,
                pretrain_datasets=pretrain_datasets,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                device=device,
                data_path=args.data_path,
                save_dir=args.save_dir
            )
        return
    
    # Standard training or fine-tuning
    if args.dataset is None:
        parser.error("--dataset is required when not using --pretrain")
    
    # Data
    print(f"\nLoading dataset: {args.dataset}")
    loader = UnifiedDataLoader(base_path=args.data_path)
    
    # Use advanced transforms if requested
    img_size = 224 if not args.lightweight else 128
    train_transform = get_advanced_train_transforms(
        size=img_size,
        use_autoaugment=args.use_autoaugment,
        use_randaugment=args.use_randaugment
    ) if (args.use_autoaugment or args.use_randaugment) else get_train_transforms(size=img_size)
    
    try:
        train_loader = loader.get_dataloader(
            args.dataset,
            split='train',
            batch_size=args.batch_size,
            transform=train_transform
        )
        
        test_loader = loader.get_dataloader(
            args.dataset,
            split='test',
            batch_size=args.batch_size,
            transform=get_test_transforms(size=img_size)
        )
        
        # Check if datasets are empty
        train_size = len(train_loader.dataset) if hasattr(train_loader.dataset, '__len__') else 0
        test_size = len(test_loader.dataset) if hasattr(test_loader.dataset, '__len__') else 0
        
        if train_size == 0:
            print("❌ ERROR: Train dataset is empty (0 samples). Check dataset path.")
            print(f"   Expected path: {args.data_path}/dataset/{args.dataset}")
            return
        
        if test_size == 0:
            print("⚠️  WARNING: Test dataset is empty (0 samples). Continuing with train only.")
        
        print(f"Train samples: {train_size}, Test samples: {test_size}")
        
    except Exception as e:
        print(f"❌ ERROR: Failed to load dataset '{args.dataset}': {e}")
        print(f"   Check dataset path: {args.data_path}/dataset/{args.dataset}")
        import traceback
        traceback.print_exc()
        return
    
    # Get number of classes
    num_classes = len(train_loader.dataset.classes) if hasattr(train_loader.dataset, 'classes') else 2
    print(f"Number of classes: {num_classes}")
    
    # Model
    print("\nInitializing model...")
    if args.lightweight:
        model = LightweightFoundationModel(num_classes=num_classes)
        print("Using lightweight model (CPU-friendly)")
    else:
        # Import full model
        from models.unified_foundation_model import UnifiedFoundationModel
        model = UnifiedFoundationModel(num_classes=num_classes)
    
    model = model.to(device)
    
    # Load foundation checkpoint if provided (for fine-tuning)
    is_finetuning = args.foundation_checkpoint is not None
    if is_finetuning:
        model = load_foundation_checkpoint(
            model=model,
            checkpoint_path=args.foundation_checkpoint,
            device=device,
            num_classes=num_classes,
            freeze_backbone=args.freeze_backbone
        )
        print(f"\n{'='*60}")
        print("FINE-TUNING MODE")
        print(f"{'='*60}")
        print(f"Fine-tuning on: {args.dataset}")
        print(f"Foundation model: {args.foundation_checkpoint}")
        if args.freeze_backbone:
            print("Mode: Frozen backbone (classifier-only training)")
        else:
            print("Mode: Full fine-tuning (differential learning rates)")
        print(f"{'='*60}\n")
    
    # Count parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Optimizer and loss
    # Use differential learning rates for fine-tuning
    if is_finetuning and not args.freeze_backbone:
        # Separate learning rates for backbone and classifier
        backbone_params = []
        classifier_params = []
        for name, param in model.named_parameters():
            if 'classifier' in name:
                classifier_params.append(param)
            else:
                backbone_params.append(param)
        
        optimizer = optim.AdamW([
            {'params': backbone_params, 'lr': args.finetune_lr * 0.1},  # Lower LR for backbone
            {'params': classifier_params, 'lr': args.finetune_lr}  # Higher LR for classifier
        ], weight_decay=1e-4)
        print(f"Using differential LRs: backbone={args.finetune_lr * 0.1:.2e}, classifier={args.finetune_lr:.2e}")
    else:
        lr = args.finetune_lr if is_finetuning else args.lr
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        print(f"Using uniform LR: {lr:.2e}")
    
    # Use warmup scheduler if requested
    if args.warmup_epochs > 0:
        scheduler = WarmupCosineAnnealingLR(
            optimizer,
            warmup_epochs=args.warmup_epochs,
            max_epochs=args.epochs,
            min_lr=1e-6
        )
        print(f"Using warmup scheduler: {args.warmup_epochs} warmup epochs")
    else:
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    # Loss function
    if args.enhanced:
        criterion = LabelSmoothingCrossEntropy(smoothing=0.1)
    else:
        criterion = nn.CrossEntropyLoss()
    
    # Mixed precision training
    mp_trainer = MixedPrecisionTrainer(enabled=args.mixed_precision)
    if args.mixed_precision:
        print("✅ Mixed precision training enabled (FP16)")
    
    # Gradient accumulation
    grad_accumulator = GradientAccumulator(accumulation_steps=args.grad_accumulation)
    if args.grad_accumulation > 1:
        print(f"✅ Gradient accumulation: {args.grad_accumulation} steps (effective batch size: {args.batch_size * args.grad_accumulation})")
    
    # Early stopping
    early_stopping = None
    if args.early_stopping:
        early_stopping = EarlyStopping(patience=args.patience, mode='max', restore_best=True)
        print(f"✅ Early stopping enabled (patience: {args.patience} epochs)")
    
    # Create save directory
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Cross-validation mode
    if args.cross_validation:
        print(f"\n{'='*60}")
        print(f"{args.folds}-FOLD CROSS-VALIDATION MODE")
        print(f"{'='*60}")
        print(f"Dataset: {args.dataset}")
        print(f"Folds: {args.folds}")
        if is_finetuning:
            print(f"Foundation model: {args.foundation_checkpoint}")
        print(f"{'='*60}\n")
        
        # Combine train and test datasets for CV
        from torch.utils.data import ConcatDataset
        full_dataset = ConcatDataset([train_loader.dataset, test_loader.dataset])
        print(f"Total samples for CV: {len(full_dataset)}")
        
        # Create model factory function for CV
        def create_model():
            if args.lightweight:
                cv_model = LightweightFoundationModel(num_classes=num_classes)
            else:
                from models.unified_foundation_model import UnifiedFoundationModel
                cv_model = UnifiedFoundationModel(num_classes=num_classes)
            
            cv_model = cv_model.to(device)
            
            # Load foundation checkpoint if provided
            if is_finetuning:
                cv_model = load_foundation_checkpoint(
                    model=cv_model,
                    checkpoint_path=args.foundation_checkpoint,
                    device=device,
                    num_classes=num_classes,
                    freeze_backbone=args.freeze_backbone
                )
            
            return cv_model
        
        # Run cross-validation
        cv = CrossValidator(
            model_class=create_model,
            model_kwargs={},
            n_folds=args.folds,
            device=device,
            save_dir=f'{args.save_dir}/cv_{args.dataset}'
        )
        
        # Determine learning rate for CV
        cv_lr = args.finetune_lr if is_finetuning else args.lr
        
        cv_results = cv.run(
            dataset=full_dataset,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=cv_lr,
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
        print(f"Results saved to: {args.save_dir}/cv_{args.dataset}/cv_results.json")
        print(f"{'='*60}\n")
        
        return
    
    # Standard training (no CV) - Enhanced version
    print(f"\nStarting enhanced training for {args.epochs} epochs...")
    if args.use_autoaugment:
        print("  ✅ Using AutoAugment")
    if args.use_randaugment:
        print("  ✅ Using RandAugment")
    if args.enhanced:
        print("  ✅ Using Mixup/CutMix + Label Smoothing")
    
    best_acc = 0.0
    start_time = time.time()
    
    for epoch in range(1, args.epochs + 1):
        # Enhanced training with mixed precision and gradient accumulation
        train_loss, train_acc = train_one_epoch_enhanced(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            epoch=epoch,
            mp_trainer=mp_trainer,
            grad_accumulator=grad_accumulator,
            use_mixup=args.enhanced,
            mixup_alpha=0.2
        )
        
        # Enhanced evaluation with mixed precision
        test_loss, test_acc = evaluate_enhanced(
            model=model,
            test_loader=test_loader,
            criterion=criterion,
            device=device,
            mp_trainer=mp_trainer
        )
        
        # Apply TTA if requested (for evaluation only)
        if args.use_tta:
            tta_acc = test_time_augmentation(model, test_loader, device)
            print(f"Epoch {epoch}: Train Acc={train_acc:.2f}%, Test Acc={test_acc:.2f}%, TTA Acc={tta_acc:.2f}%")
        else:
            print(f"Epoch {epoch}: Train Acc={train_acc:.2f}%, Test Acc={test_acc:.2f}%")
        
        # Learning rate scheduling
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        print(f"  LR: {current_lr:.2e}")
        
        # Early stopping check
        if early_stopping:
            if early_stopping(test_acc, model):
                print(f"\n⚠️  Early stopping triggered at epoch {epoch}")
                print(f"    Best accuracy: {early_stopping.best_score*100:.2f}%")
                break
        
        # Save best model
        if test_acc >= best_acc:
            best_acc = test_acc
            checkpoint_path = f'{args.save_dir}/best_model_{args.dataset}.pt'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_acc': best_acc,
                'dataset': args.dataset
            }, checkpoint_path)
            print(f"  → Saved best model (Acc: {best_acc:.2f}%)")
    
    elapsed = time.time() - start_time
    print(f"\n✅ Training complete! Best accuracy: {best_acc:.2f}%")
    print(f"Total time: {elapsed/60:.1f} minutes")


if __name__ == '__main__':
    main()
