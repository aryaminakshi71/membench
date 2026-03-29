"""
Paper 1: Stain-Invariant Foundation Model - Advanced Architecture
Novel: Multi-domain stain normalization + Contrastive learning + Multi-magnification
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class StainNormalizationLayer(nn.Module):
    """Learns to normalize different staining protocols."""
    def __init__(self, in_channels=3):
        super().__init__()
        self.color_transform = nn.Sequential(
            nn.Conv2d(in_channels, 16, 1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 3, 1),
            nn.Tanh()
        )
        
    def forward(self, x):
        correction = self.color_transform(x)
        return x + 0.1 * correction  # Residual stain correction


class MultiMagnificationBlock(nn.Module):
    """Processes features at multiple scales."""
    def __init__(self, in_channels):
        super().__init__()
        self.branch1 = nn.Conv2d(in_channels, in_channels//4, 1)
        self.branch2 = nn.Conv2d(in_channels, in_channels//4, 3, padding=1, dilation=1)
        self.branch3 = nn.Conv2d(in_channels, in_channels//4, 3, padding=2, dilation=2)
        self.branch4 = nn.Conv2d(in_channels, in_channels//4, 3, padding=4, dilation=4)
        self.fusion = nn.Conv2d(in_channels, in_channels, 1)
        
    def forward(self, x):
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)
        b4 = self.branch4(x)
        out = torch.cat([b1, b2, b3, b4], dim=1)
        return self.fusion(out) + x


class AdvancedFoundationModel(nn.Module):
    """
    Paper 1 Advanced Model: Stain-Invariant Foundation Model
    
    Innovations:
    - Learnable stain normalization layer
    - Multi-magnification feature extraction
    - Contrastive learning head for domain invariance
    - EfficientNet-B4 backbone
    """
    def __init__(self, num_classes=2, pretrained=True):
        super().__init__()
        
        # Stain normalization
        self.stain_norm = StainNormalizationLayer()
        
        # Backbone
        backbone = models.efficientnet_b4(weights='IMAGENET1K_V1' if pretrained else None)
        self.features = backbone.features
        
        # Multi-magnification processing
        self.multi_mag = MultiMagnificationBlock(1792)
        
        # Domain discriminator (for adversarial training)
        self.domain_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(1792, 256),
            nn.ReLU(),
            nn.Linear(256, 3)  # 3 stain domains
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(1792, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
        
        # Contrastive projection head
        self.projection = nn.Sequential(
            nn.Linear(1792, 512),
            nn.ReLU(),
            nn.Linear(512, 128)
        )
        
        self.activations = None
        
    def forward(self, x, return_features=False, return_domain=False):
        # Stain normalization
        x = self.stain_norm(x)
        
        # Extract features
        features = self.features(x)
        
        # Multi-magnification
        features = self.multi_mag(features)
        self.activations = features
        
        # Classification
        logits = self.classifier(features)
        
        if return_domain:
            domain_logits = self.domain_head(features)
            return logits, domain_logits
        
        if return_features:
            pooled = F.adaptive_avg_pool2d(features, 1).flatten(1)
            proj = self.projection(pooled)
            return logits, proj
            
        return logits


def get_paper1_model(num_classes=2, pretrained=True):
    return AdvancedFoundationModel(num_classes, pretrained)


if __name__ == '__main__':
    model = get_paper1_model()
    x = torch.randn(2, 3, 224, 224)
    out = model(x)
    print(f"Paper 1 Advanced Model: output shape {out.shape}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
