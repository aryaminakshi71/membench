"""
Medical-Specific Augmentations for Foundation Model Training
Includes contrastive augmentations and morphology-preserving transforms
"""
import torch
import torch.nn as nn
import torchvision.transforms as T
import torchvision.transforms.functional as TF
import numpy as np
from typing import Tuple, Optional
import random


class ContrastiveAugmentation(nn.Module):
    """
    Medical-specific augmentations for contrastive learning.
    Designed to preserve morphological features while varying appearance.
    """
    
    def __init__(self, img_size: int = 224):
        super().__init__()
        
        self.base_transforms = T.Compose([
            T.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(180),
        ])
        
        # Color augmentations (more aggressive for stain variation simulation)
        self.color_transforms = T.Compose([
            T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.2),
            T.RandomGrayscale(p=0.1),
        ])
        
        # Blur and noise
        self.blur = T.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply augmentations to create contrastive view."""
        # Clone to avoid modifying original
        x_aug = x.clone()
        
        # Apply base geometric transforms
        x_aug = self.base_transforms(x_aug)
        
        # Apply color jitter
        x_aug = self.color_transforms(x_aug)
        
        # Optional blur
        if random.random() < 0.5:
            x_aug = self.blur(x_aug)
        
        return x_aug


class StainAugmentation(nn.Module):
    """
    Stain-specific augmentation to simulate different staining protocols.
    Uses color transfer and channel mixing.
    """
    
    def __init__(self, stain_matrix: Optional[torch.Tensor] = None):
        super().__init__()
        
        # Default H&E stain vectors (simplified)
        if stain_matrix is None:
            self.stain_matrix = torch.tensor([
                [0.65, 0.70, 0.29],  # Hematoxylin
                [0.07, 0.99, 0.11],  # Eosin
            ])
        else:
            self.stain_matrix = stain_matrix
            
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply stain augmentation."""
        # Random stain mixing coefficients
        alpha = torch.rand(2) * 0.3 + 0.85  # [0.85, 1.15]
        beta = torch.rand(2) * 0.1 - 0.05   # [-0.05, 0.05]
        
        # Simple channel-wise adjustment
        x_aug = x.clone()
        x_aug = x_aug * alpha.view(1, 2, 1, 1)[:, :x.size(1)] + beta.view(1, 2, 1, 1)[:, :x.size(1)]
        x_aug = torch.clamp(x_aug, 0, 1)
        
        return x_aug


class MorphologyPreservingAugmentation(nn.Module):
    """
    Augmentations that preserve cell morphology while varying other aspects.
    Important for SSL pretraining on morphology tasks.
    """
    
    def __init__(self, preserve_shape: bool = True):
        super().__init__()
        self.preserve_shape = preserve_shape
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply morphology-preserving augmentation."""
        x_aug = x.clone()
        
        # Only apply color changes, no geometric transforms
        if random.random() < 0.7:
            # Random brightness/contrast
            brightness = random.uniform(0.8, 1.2)
            contrast = random.uniform(0.8, 1.2)
            x_aug = TF.adjust_brightness(x_aug, brightness)
            x_aug = TF.adjust_contrast(x_aug, contrast)
        
        if random.random() < 0.5:
            # Random saturation/hue (stain variation)
            saturation = random.uniform(0.7, 1.3)
            x_aug = TF.adjust_saturation(x_aug, saturation)
        
        return x_aug


class MixUp(nn.Module):
    """MixUp augmentation for regularization."""
    
    def __init__(self, alpha: float = 0.2):
        super().__init__()
        self.alpha = alpha
        
    def forward(self, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """
        Apply MixUp.
        
        Returns:
            mixed_x, y_a, y_b, lambda
        """
        lam = np.random.beta(self.alpha, self.alpha) if self.alpha > 0 else 1.0
        
        batch_size = x.size(0)
        index = torch.randperm(batch_size).to(x.device)
        
        mixed_x = lam * x + (1 - lam) * x[index]
        y_a, y_b = y, y[index]
        
        return mixed_x, y_a, y_b, lam


class CutOut(nn.Module):
    """CutOut augmentation - mask random patches."""
    
    def __init__(self, n_holes: int = 1, length: int = 16):
        super().__init__()
        self.n_holes = n_holes
        self.length = length
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply CutOut."""
        h, w = x.size(-2), x.size(-1)
        
        mask = torch.ones_like(x)
        
        for _ in range(self.n_holes):
            y = random.randint(0, h - self.length)
            x_pos = random.randint(0, w - self.length)
            
            mask[..., y:y+self.length, x_pos:x_pos+self.length] = 0
        
        return x * mask


def get_augmentation_pipeline(mode: str = 'contrastive') -> nn.Module:
    """
    Get augmentation pipeline based on training mode.
    
    Args:
        mode: 'contrastive', 'stain', 'morphology', or 'standard'
        
    Returns:
        Augmentation module
    """
    if mode == 'contrastive':
        return ContrastiveAugmentation()
    elif mode == 'stain':
        return StainAugmentation()
    elif mode == 'morphology':
        return MorphologyPreservingAugmentation()
    else:
        return nn.Identity()
