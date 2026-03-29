"""
Enhanced Foundation Model Training with Advanced Techniques for >95% Accuracy
Includes: Advanced augmentation, ensemble methods, regularization, and optimization strategies
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset
from typing import List
import numpy as np
import os
import time
from tqdm import tqdm


# =============================================================================
# Advanced Data Augmentation: Mixup and CutMix
# =============================================================================

def mixup_data(x, y, alpha=1.0):
    """Mixup augmentation."""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """Mixup loss."""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def cutmix_data(x, y, alpha=1.0):
    """CutMix augmentation."""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    
    # Generate random bounding box
    W, H = x.size(3), x.size(2)
    cut_rat = np.sqrt(1. - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)
    
    cx = np.random.randint(W)
    cy = np.random.randint(H)
    
    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)
    
    x[:, :, bby1:bby2, bbx1:bbx2] = x[index, :, bby1:bby2, bbx1:bbx2]
    
    # Adjust lambda to match pixel ratio
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))
    y_a, y_b = y, y[index]
    return x, y_a, y_b, lam


# =============================================================================
# Label Smoothing
# =============================================================================

class LabelSmoothingCrossEntropy(nn.Module):
    """Label smoothing cross-entropy loss."""
    
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing
    
    def forward(self, pred, target):
        log_prob = F.log_softmax(pred, dim=1)
        nll_loss = -log_prob.gather(dim=1, index=target.unsqueeze(1)).squeeze(1)
        smooth_loss = -log_prob.mean(dim=1)
        loss = (1 - self.smoothing) * nll_loss + self.smoothing * smooth_loss
        return loss.mean()


# =============================================================================
# Advanced Learning Rate Scheduling
# =============================================================================

class WarmupCosineAnnealingLR(optim.lr_scheduler._LRScheduler):
    """Warmup + Cosine annealing learning rate scheduler."""
    
    def __init__(self, optimizer, warmup_epochs, max_epochs, min_lr=1e-6):
        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs
        self.min_lr = min_lr
        super().__init__(optimizer)
    
    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            # Warmup phase
            return [base_lr * (self.last_epoch + 1) / self.warmup_epochs 
                   for base_lr in self.base_lrs]
        else:
            # Cosine annealing
            progress = (self.last_epoch - self.warmup_epochs) / (self.max_epochs - self.warmup_epochs)
            return [self.min_lr + (base_lr - self.min_lr) * 0.5 * (1 + np.cos(np.pi * progress))
                   for base_lr in self.base_lrs]


# =============================================================================
# Enhanced Foundation Model Pretraining
# =============================================================================

def enhanced_pretrain_foundation_model(
    model: nn.Module,
    pretrain_datasets: List[str],
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    data_path: str,
    save_dir: str,
    use_mixup: bool = True,
    use_cutmix: bool = True,
    mixup_alpha: float = 0.2,
    label_smoothing: float = 0.1,
    weight_decay: float = 1e-4,
    warmup_epochs: int = 5
):
    """
    Enhanced foundation model pretraining with advanced techniques.
    
    Techniques:
    - Mixup and CutMix augmentation
    - Label smoothing
    - Warmup + Cosine annealing LR
    - Advanced regularization
    """
    print(f"\n{'='*60}")
    print("ENHANCED FOUNDATION MODEL PRETRAINING")
    print(f"{'='*60}")
    print(f"Pre-training on: {', '.join(pretrain_datasets)}")
    print(f"Epochs: {epochs}, Batch Size: {batch_size}, LR: {lr}")
    print("Advanced techniques:")
    print(f"  - Mixup: {use_mixup} (alpha={mixup_alpha})")
    print(f"  - CutMix: {use_cutmix} (alpha={mixup_alpha})")
    print(f"  - Label Smoothing: {label_smoothing}")
    print(f"  - Warmup epochs: {warmup_epochs}")
    print(f"{'='*60}\n")
    
    from shared.data_loader import UnifiedDataLoader, get_train_transforms
    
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
        pin_memory=True,
        drop_last=True  # For mixup/cutmix
    )
    
    print(f"\n📊 Total pretraining samples: {total_samples:,}")
    
    # Reinitialize classifier if needed
    num_classes = 2
    if hasattr(model, 'classifier'):
        if isinstance(model.classifier, nn.Sequential):
            # Try to get feature dim from first layer
            feature_dim = 768 # Default for base model
            first_layer = model.classifier[0]
            
            if hasattr(first_layer, 'in_features'):
                feature_dim = first_layer.in_features
            elif hasattr(first_layer, 'normalized_shape'):
                # Handle LayerNorm
                if isinstance(first_layer.normalized_shape, (tuple, list)):
                     feature_dim = first_layer.normalized_shape[0]
                else:
                     feature_dim = first_layer.normalized_shape
            elif hasattr(model, 'feature_dim'):
                feature_dim = model.feature_dim
                
            model.classifier = nn.Sequential(
                nn.Linear(feature_dim, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(256, num_classes)
            )
        model.classifier = model.classifier.to(device)
    
    # Optimizer with weight decay
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    # Advanced learning rate scheduling
    scheduler = WarmupCosineAnnealingLR(
        optimizer, 
        warmup_epochs=warmup_epochs,
        max_epochs=epochs,
        min_lr=lr * 0.01
    )
    
    # Label smoothing loss
    criterion = LabelSmoothingCrossEntropy(smoothing=label_smoothing)
    
    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    
    # Enhanced pretraining loop
    print(f"\nStarting enhanced foundation model pretraining for {epochs} epochs...")
    best_loss = float('inf')
    best_acc = 0.0
    
    start_time = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f'Pretrain Epoch {epoch}/{epochs}')
        for batch_idx, batch in enumerate(pbar):
            images = batch['image'].to(device)
            labels = batch['label'].to(device)
            
            # Advanced augmentation: Mixup or CutMix
            use_aug = np.random.rand() < 0.5 if (use_mixup and use_cutmix) else False
            if use_aug and use_mixup and np.random.rand() < 0.5:
                # Mixup
                images, y_a, y_b, lam = mixup_data(images, labels, mixup_alpha)
                optimizer.zero_grad()
                outputs = model(images)
                if isinstance(outputs, dict):
                    logits = outputs.get('logits', outputs.get('classification', list(outputs.values())[0]))
                else:
                    logits = outputs
                loss = mixup_criterion(criterion, logits, y_a, y_b, lam)
            elif use_aug and use_cutmix:
                # CutMix
                images, y_a, y_b, lam = cutmix_data(images, labels, mixup_alpha)
                optimizer.zero_grad()
                outputs = model(images)
                if isinstance(outputs, dict):
                    logits = outputs.get('logits', outputs.get('classification', list(outputs.values())[0]))
                else:
                    logits = outputs
                loss = mixup_criterion(criterion, logits, y_a, y_b, lam)
            else:
                # Standard training
                optimizer.zero_grad()
                outputs = model(images)
                if isinstance(outputs, dict):
                    logits = outputs.get('logits', outputs.get('classification', list(outputs.values())[0]))
                else:
                    logits = outputs
                loss = criterion(logits, labels)
            
            loss.backward()
            
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = logits.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({
                'loss': f'{running_loss/(batch_idx+1):.4f}',
                'acc': f'{100.*correct/total:.2f}%',
                'lr': f'{scheduler.get_last_lr()[0]:.2e}'
            })
        
        scheduler.step()
        
        avg_loss = running_loss / len(train_loader)
        avg_acc = 100. * correct / total
        
        print(f"Epoch {epoch}: Loss={avg_loss:.4f}, Acc={avg_acc:.2f}%, LR={scheduler.get_last_lr()[0]:.2e}")
        
        # Save best foundation model
        if avg_loss < best_loss or avg_acc > best_acc:
            if avg_loss < best_loss:
                best_loss = avg_loss
            if avg_acc > best_acc:
                best_acc = avg_acc
            foundation_path = f'{save_dir}/foundation_model.pt'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_loss': best_loss,
                'best_acc': best_acc,
                'pretrain_datasets': pretrain_datasets,
                'total_samples': total_samples,
                'config': {
                    'use_mixup': use_mixup,
                    'use_cutmix': use_cutmix,
                    'label_smoothing': label_smoothing
                }
            }, foundation_path)
            print(f"  → Saved foundation model (Loss: {best_loss:.4f}, Acc: {best_acc:.2f}%)")
    
    elapsed = time.time() - start_time
    print("\n✅ Enhanced foundation model pretraining complete!")
    print(f"Best loss: {best_loss:.4f}, Best acc: {best_acc:.2f}%")
    print(f"Total time: {elapsed/60:.1f} minutes")
    print(f"Foundation model saved to: {save_dir}/foundation_model.pt")
    
    return model


# =============================================================================
# Test-Time Augmentation (TTA) for Better Accuracy
# =============================================================================

def test_time_augmentation(model, images, n_augments=5):
    """Apply test-time augmentation for better accuracy."""
    model.eval()
    predictions = []
    
    # Original
    with torch.no_grad():
        outputs = model(images)
        if isinstance(outputs, dict):
            logits = outputs.get('logits', outputs.get('classification', list(outputs.values())[0]))
        else:
            logits = outputs
        predictions.append(F.softmax(logits, dim=1))
    
    # Horizontal flip
    with torch.no_grad():
        outputs = model(torch.flip(images, [3]))
        if isinstance(outputs, dict):
            logits = outputs.get('logits', outputs.get('classification', list(outputs.values())[0]))
        else:
            logits = outputs
        predictions.append(F.softmax(logits, dim=1))
    
    # Average predictions
    avg_pred = torch.stack(predictions).mean(dim=0)
    return avg_pred


# =============================================================================
# Ensemble Evaluation
# =============================================================================

def ensemble_predict(models: List[nn.Module], images: torch.Tensor, use_tta: bool = True):
    """Ensemble prediction from multiple models."""
    all_predictions = []
    
    for model in models:
        model.eval()
        if use_tta:
            pred = test_time_augmentation(model, images)
        else:
            with torch.no_grad():
                outputs = model(images)
                if isinstance(outputs, dict):
                    logits = outputs.get('logits', outputs.get('classification', list(outputs.values())[0]))
                else:
                    logits = outputs
                pred = F.softmax(logits, dim=1)
        all_predictions.append(pred)
    
    # Average ensemble
    ensemble_pred = torch.stack(all_predictions).mean(dim=0)
    return ensemble_pred
