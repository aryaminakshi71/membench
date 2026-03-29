"""
Advanced Training Utilities for Improved Accuracy
Includes: LR warmup, early stopping, gradient accumulation, mixed precision
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from typing import Optional
import numpy as np


# =============================================================================
# Learning Rate Warmup Scheduler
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
            # Linear warmup
            return [base_lr * (self.last_epoch + 1) / self.warmup_epochs 
                   for base_lr in self.base_lrs]
        else:
            # Cosine annealing
            progress = (self.last_epoch - self.warmup_epochs) / (self.max_epochs - self.warmup_epochs)
            return [self.min_lr + (base_lr - self.min_lr) * 0.5 * (1 + np.cos(np.pi * progress))
                   for base_lr in self.base_lrs]


# =============================================================================
# Early Stopping
# =============================================================================

class EarlyStopping:
    """Early stopping to prevent overfitting."""
    
    def __init__(self, patience=10, min_delta=0.0, mode='max', restore_best=True):
        """
        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as improvement
            mode: 'max' for accuracy (higher is better), 'min' for loss (lower is better)
            restore_best: Whether to restore best model weights on stop
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.restore_best = restore_best
        self.best_score = None
        self.counter = 0
        self.best_weights = None
        self.early_stop = False
        
    def __call__(self, score, model):
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(model)
        elif self.is_better(score, self.best_score):
            self.best_score = score
            self.counter = 0
            self.save_checkpoint(model)
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                if self.restore_best:
                    model.load_state_dict(self.best_weights)
        
        return self.early_stop
    
    def is_better(self, current, best):
        if self.mode == 'max':
            return current > best + self.min_delta
        else:
            return current < best - self.min_delta
    
    def save_checkpoint(self, model):
        self.best_weights = model.state_dict().copy()


# =============================================================================
# Gradient Accumulation
# =============================================================================

class GradientAccumulator:
    """Helper for gradient accumulation."""
    
    def __init__(self, accumulation_steps=1):
        self.accumulation_steps = accumulation_steps
        self.step_count = 0
    
    def should_step(self):
        """Check if we should perform optimizer step."""
        self.step_count += 1
        return self.step_count % self.accumulation_steps == 0
    
    def reset(self):
        """Reset step counter (call at start of epoch)."""
        self.step_count = 0


# =============================================================================
# Mixed Precision Training
# =============================================================================

class MixedPrecisionTrainer:
    """Wrapper for mixed precision training."""
    
    def __init__(self, enabled=True):
        self.enabled = enabled and torch.cuda.is_available()
        self.scaler = GradScaler() if self.enabled else None
    
    def autocast_context(self):
        """Get autocast context manager."""
        return autocast(enabled=self.enabled)
    
    def scale_loss(self, loss):
        """Scale loss for mixed precision."""
        if self.scaler is not None:
            return self.scaler.scale(loss)
        return loss
    
    def step(self, optimizer):
        """Step optimizer with gradient scaling."""
        if self.scaler is not None:
            self.scaler.step(optimizer)
            self.scaler.update()
        else:
            optimizer.step()
    
    def backward(self, loss):
        """Backward pass with gradient scaling."""
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()


# =============================================================================
# Enhanced Training Loop
# =============================================================================

def train_one_epoch_enhanced(
    model: nn.Module,
    train_loader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    mp_trainer: Optional[MixedPrecisionTrainer] = None,
    grad_accumulator: Optional[GradientAccumulator] = None,
    use_mixup: bool = False,
    mixup_alpha: float = 0.2
):
    """
    Enhanced training loop with mixed precision and gradient accumulation.
    
    Returns:
        (avg_loss, accuracy)
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    if mp_trainer is None:
        mp_trainer = MixedPrecisionTrainer(enabled=False)
    if grad_accumulator is None:
        grad_accumulator = GradientAccumulator(accumulation_steps=1)
    else:
        grad_accumulator.reset()
    
    for batch_idx, batch in enumerate(train_loader):
        images = batch['image'].to(device)
        labels = batch['label'].to(device)
        
        # Mixup augmentation (if enabled)
        if use_mixup and np.random.random() < 0.5:
            from shared.enhanced_foundation_training import mixup_data, mixup_criterion
            images, y_a, y_b, lam = mixup_data(images, labels, alpha=mixup_alpha)
        
        # Forward pass with mixed precision
        with mp_trainer.autocast_context():
            outputs = model(images)
            
            if isinstance(outputs, dict):
                logits = outputs.get('logits', outputs.get('classification', list(outputs.values())[0]))
            else:
                logits = outputs
            
            if use_mixup and 'y_a' in locals():
                loss = mixup_criterion(criterion, logits, y_a, y_b, lam)
            else:
                loss = criterion(logits, labels)
            
            # Scale loss for gradient accumulation
            loss = loss / grad_accumulator.accumulation_steps
        
        # Backward pass
        mp_trainer.backward(loss)
        
        # Optimizer step (with accumulation)
        if grad_accumulator.should_step():
            # Gradient clipping
            if mp_trainer.scaler is not None:
                mp_trainer.scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            mp_trainer.step(optimizer)
            optimizer.zero_grad()
        
        # Metrics
        running_loss += loss.item() * grad_accumulator.accumulation_steps
        
        # Accuracy (use hard labels)
        _, predicted = logits.max(1)
        if use_mixup and 'y_a' in locals():
            # For mixup, use original labels for accuracy
            total += labels.size(0)
            correct += (lam * predicted.eq(y_a).sum().item() + 
                      (1 - lam) * predicted.eq(y_b).sum().item())
        else:
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    return running_loss / len(train_loader), 100. * correct / total


def evaluate_enhanced(
    model: nn.Module,
    test_loader,
    criterion: nn.Module,
    device: torch.device,
    mp_trainer: Optional[MixedPrecisionTrainer] = None
):
    """
    Enhanced evaluation with mixed precision.
    
    Returns:
        (avg_loss, accuracy)
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    
    if mp_trainer is None:
        mp_trainer = MixedPrecisionTrainer(enabled=False)
    
    with torch.no_grad():
        for batch in test_loader:
            images = batch['image'].to(device)
            labels = batch['label'].to(device)
            
            with mp_trainer.autocast_context():
                outputs = model(images)
                
                if isinstance(outputs, dict):
                    logits = outputs.get('logits', outputs.get('classification', list(outputs.values())[0]))
                else:
                    logits = outputs
                
                loss = criterion(logits, labels)
            
            total_loss += loss.item()
            _, predicted = logits.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    return total_loss / len(test_loader), 100. * correct / total
