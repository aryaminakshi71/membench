"""
Paper 3: Generative Augmentation - Advanced Architecture
Novel: Diffusion-based augmentation + Contrastive classifier + Information-theoretic regularization
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import math


class SinusoidalPositionEmbeddings(nn.Module):
    """Time embeddings for diffusion."""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        
    def forward(self, t):
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t[:, None] * emb[None, :]
        return torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)


class LightweightUNet(nn.Module):
    """Simplified U-Net for diffusion denoising."""
    def __init__(self, in_channels=3, out_channels=3, time_dim=128):
        super().__init__()
        
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.GELU()
        )
        
        # Encoder
        self.enc1 = self._block(in_channels, 64)
        self.enc2 = self._block(64, 128)
        self.enc3 = self._block(128, 256)
        
        # Time injection
        self.time_inj = nn.Linear(time_dim, 256)
        
        # Decoder
        self.dec3 = self._block(256, 128)
        self.dec2 = self._block(256, 64)  # +skip
        self.dec1 = self._block(128, 32)  # +skip
        
        self.out = nn.Conv2d(32, out_channels, 1)
        
    def _block(self, in_c, out_c):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1),
            nn.GroupNorm(8, out_c),
            nn.GELU(),
            nn.Conv2d(out_c, out_c, 3, padding=1),
            nn.GroupNorm(8, out_c),
            nn.GELU()
        )
        
    def forward(self, x, t):
        t_emb = self.time_mlp(t)
        
        # Encode
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        
        # Time injection
        e3 = e3 + self.time_inj(t_emb)[:, :, None, None]
        
        # Decode
        d3 = self.dec3(e3)
        d2 = self.dec2(torch.cat([F.interpolate(d3, e2.shape[2:]), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, e1.shape[2:]), e1], dim=1))
        
        return self.out(F.interpolate(d1, x.shape[2:]))


class InformationTheoreticRegularizer(nn.Module):
    """Maximizes mutual information for better representations."""
    def __init__(self, feature_dim):
        super().__init__()
        self.discriminator = nn.Sequential(
            nn.Linear(feature_dim * 2, 512),
            nn.ReLU(),
            nn.Linear(512, 1)
        )
        
    def forward(self, z1, z2):
        # InfoNCE loss
        B = z1.shape[0]
        pos = torch.cat([z1, z2], dim=1)
        neg_z2 = z2[torch.randperm(B)]
        neg = torch.cat([z1, neg_z2], dim=1)
        
        pos_score = self.discriminator(pos)
        neg_score = self.discriminator(neg)
        
        loss = -torch.mean(F.logsigmoid(pos_score) + F.logsigmoid(-neg_score))
        return loss


class AdvancedAugmentationModel(nn.Module):
    """
    Paper 3 Advanced Model: Generative Augmentation Framework
    
    Innovations:
    - Lightweight diffusion model for synthetic samples
    - Contrastive learning with augmented views
    - Information-theoretic regularization
    - GAN discriminator for quality check
    """
    def __init__(self, num_classes=2, pretrained=True):
        super().__init__()
        
        # Main classifier (EfficientNet backbone)
        backbone = models.efficientnet_b3(weights='IMAGENET1K_V1' if pretrained else None)
        self.features = backbone.features
        
        # Projection head for contrastive learning
        self.projection = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(1536, 512),
            nn.ReLU(),
            nn.Linear(512, 256)
        )
        
        # Classifier head
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(1536, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
        
        # Diffusion model for augmentation
        self.diffusion = LightweightUNet()
        
        # Information regularizer
        self.info_reg = InformationTheoreticRegularizer(256)
        
        # GAN discriminator
        self.discriminator = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, 4, 2, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.LeakyReLU(0.2),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 1)
        )
        
        self.activations = None
        
    def forward(self, x, return_features=False):
        features = self.features(x)
        self.activations = features
        
        logits = self.classifier(features)
        
        if return_features:
            proj = self.projection(features)
            return logits, proj
        return logits
    
    def generate_augmented(self, x, noise_level=0.3):
        """Generate augmented samples using diffusion."""
        B = x.shape[0]
        t = torch.ones(B, device=x.device) * noise_level
        
        # Add noise
        noise = torch.randn_like(x) * noise_level
        noisy = x + noise
        
        # Denoise
        with torch.no_grad():
            pred_noise = self.diffusion(noisy, t)
            augmented = noisy - pred_noise * noise_level
            
        return augmented.clamp(0, 1)


def get_paper3_model(num_classes=2, pretrained=True):
    return AdvancedAugmentationModel(num_classes, pretrained)


if __name__ == '__main__':
    model = get_paper3_model()
    x = torch.randn(2, 3, 224, 224)
    out = model(x)
    print(f"Paper 3 Advanced Model: output shape {out.shape}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
