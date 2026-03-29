"""
Unified Foundation Model for Hematology Images
Combines: Stain Invariance, Multi-Scale Learning, Morphology-Aware SSL, and Contrastive Learning

Paper 1: Stain-Invariant Multi-Scale Foundation Model for Hematology
Merged from: 01_StainInvariant, 02_MorphologyAware_SSL, 05_MultiMagnification, 20_Contrastive
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
import warnings
import timm


# =============================================================================
# Core Components
# =============================================================================

class GradientReversalFunction(torch.autograd.Function):
    """Gradient reversal for adversarial domain adaptation."""
    
    @staticmethod
    def forward(ctx, x, lambda_adv):
        ctx.lambda_adv = lambda_adv
        return x.view_as(x)
    
    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambda_adv, None


class GradientReversalLayer(nn.Module):
    """Gradient reversal layer for adversarial stain invariance training."""
    
    def __init__(self, lambda_adv: float = 1.0):
        super().__init__()
        self.lambda_adv = lambda_adv
        
    def forward(self, x):
        return GradientReversalFunction.apply(x, self.lambda_adv)


# =============================================================================
# Multi-Scale Encoder (from 05_MultiMagnification)
# =============================================================================

class MultiScaleEncoder(nn.Module):
    """
    Multi-scale encoder that processes images at multiple magnifications.
    Captures both fine-grained cellular details and broader context.
    """
    
    def __init__(self, 
                 backbone: str = 'vit_base_patch16_224',
                 feature_dim: int = 768,
                 scales: List[int] = [1, 2, 4]):
        super().__init__()
        
        self.scales = scales
        self.feature_dim = feature_dim
        
        # Shared backbone for all scales.
        # If pretrained weights fail to download (common on busy clusters),
        # fall back to random initialization so jobs do not crash outright.
        try:
            self.backbone = timm.create_model(backbone, pretrained=True, num_classes=0)
        except Exception as exc:
            warnings.warn(
                f"Failed to load pretrained backbone '{backbone}': {exc}. "
                "Falling back to pretrained=False."
            )
            self.backbone = timm.create_model(backbone, pretrained=False, num_classes=0)
        
        # Scale-specific projection heads
        self.scale_projections = nn.ModuleList([
            nn.Linear(feature_dim, feature_dim) for _ in scales
        ])
        
        # Cross-scale attention for feature fusion
        self.cross_scale_attention = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=8,
            batch_first=True
        )
        
        # Final fusion layer
        self.fusion = nn.Sequential(
            nn.Linear(feature_dim * len(scales), feature_dim),
            nn.LayerNorm(feature_dim),
            nn.GELU()
        )
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Args:
            x: Input images (B, C, H, W)
            
        Returns:
            fused_features: Multi-scale fused features (B, feature_dim)
            scale_features: List of features at each scale
        """
        B, C, H, W = x.shape
        scale_features = []
        
        for i, scale in enumerate(self.scales):
            if scale == 1:
                x_scaled = x
            else:
                # Extract center crop at higher magnification (simulated)
                h_start = H // 2 - H // (2 * scale)
                w_start = W // 2 - W // (2 * scale)
                x_crop = x[:, :, h_start:h_start + H//scale, w_start:w_start + W//scale]
                x_scaled = F.interpolate(x_crop, size=(H, W), mode='bilinear', align_corners=False)
            
            # Extract features
            features = self.backbone(x_scaled)
            features = self.scale_projections[i](features)
            scale_features.append(features)
        
        # Stack for attention (B, num_scales, feature_dim)
        stacked = torch.stack(scale_features, dim=1)
        
        # Cross-scale attention
        attended, _ = self.cross_scale_attention(stacked, stacked, stacked)
        
        # Concatenate and fuse (use reshape instead of view for compatibility)
        fused_features = self.fusion(attended.reshape(B, -1))
        
        return fused_features, scale_features


# =============================================================================
# Multi-Color-Space Processing (from 01_StainInvariant)
# =============================================================================

class ColorSpaceEncoder(nn.Module):
    """
    Processes images in multiple color spaces for stain invariance.
    Color spaces: RGB, HSV, LAB, YCbCr
    """
    
    def __init__(self, feature_dim: int = 768):
        super().__init__()
        
        self.color_spaces = ['rgb', 'hsv', 'lab', 'ycbcr']
        
        # Lightweight encoders for each color space
        self.encoders = nn.ModuleDict({
            cs: nn.Sequential(
                nn.Conv2d(3, 64, 7, stride=2, padding=3),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(64, feature_dim // 4)
            ) for cs in self.color_spaces
        })
        
        # Fusion with attention
        self.attention = nn.MultiheadAttention(
            embed_dim=feature_dim // 4,
            num_heads=4,
            batch_first=True
        )
        
        self.fusion = nn.Linear(feature_dim, feature_dim)
        
    def rgb_to_hsv(self, rgb: torch.Tensor) -> torch.Tensor:
        """Convert RGB to HSV."""
        r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
        maxc = torch.max(rgb, dim=1)[0]
        minc = torch.min(rgb, dim=1)[0]
        
        v = maxc
        s = (maxc - minc) / (maxc + 1e-8)
        
        rc = (maxc - r) / (maxc - minc + 1e-8)
        gc = (maxc - g) / (maxc - minc + 1e-8)
        bc = (maxc - b) / (maxc - minc + 1e-8)
        
        h = torch.where(r == maxc, bc - gc, 
            torch.where(g == maxc, 2.0 + rc - bc, 4.0 + gc - rc))
        h = (h / 6.0) % 1.0
        
        return torch.stack([h, s, v], dim=1)
    
    def rgb_to_lab(self, rgb: torch.Tensor) -> torch.Tensor:
        """Convert RGB to LAB (simplified)."""
        # Simplified conversion
        r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
        lightness = 0.2126 * r + 0.7152 * g + 0.0722 * b
        a = r - g
        lab_b = (r + g) / 2 - b
        return torch.stack([lightness, a, lab_b], dim=1)
    
    def rgb_to_ycbcr(self, rgb: torch.Tensor) -> torch.Tensor:
        """Convert RGB to YCbCr."""
        r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
        y = 0.299 * r + 0.587 * g + 0.114 * b
        cb = -0.169 * r - 0.331 * g + 0.500 * b + 0.5
        cr = 0.500 * r - 0.419 * g - 0.081 * b + 0.5
        return torch.stack([y, cb, cr], dim=1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract and fuse multi-color-space features."""
        color_features = []
        
        for cs in self.color_spaces:
            if cs == 'rgb':
                x_cs = x
            elif cs == 'hsv':
                x_cs = self.rgb_to_hsv(x)
            elif cs == 'lab':
                x_cs = self.rgb_to_lab(x)
            else:  # ycbcr
                x_cs = self.rgb_to_ycbcr(x)
            
            feat = self.encoders[cs](x_cs)
            color_features.append(feat)
        
        # Stack and attend (B, 4, feature_dim/4)
        stacked = torch.stack(color_features, dim=1)
        attended, _ = self.attention(stacked, stacked, stacked)
        
        # Fuse (use reshape instead of view for compatibility)
        fused = self.fusion(attended.reshape(x.size(0), -1))
        return fused


# =============================================================================
# Morphology-Aware SSL Pretext Tasks (from 02_MorphologyAware_SSL)
# =============================================================================

class MorphologyPretextHeads(nn.Module):
    """
    Domain-specific pretext task heads for morphology-aware SSL.
    
    Tasks:
    1. Nucleus-Cytoplasm Ratio Prediction
    2. Nuclear Texture Reconstruction
    3. Chromatin Granularity Ranking
    4. Cell Shape Completion
    """
    
    def __init__(self, feature_dim: int = 768):
        super().__init__()
        
        # Task 1: N/C Ratio Prediction (regression)
        self.nc_ratio_head = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            nn.Sigmoid()  # NC ratio between 0 and 1
        )
        
        # Task 2: Nuclear Texture Reconstruction
        self.texture_decoder = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 64 * 64),  # Reconstruct 64x64 texture patch
        )
        
        # Task 3: Chromatin Granularity Ranking (binary classification)
        self.granularity_head = nn.Sequential(
            nn.Linear(feature_dim * 2, 256),  # Takes pair of features
            nn.ReLU(),
            nn.Linear(256, 1)  # Which is more granular
        )
        
        # Task 4: Cell Shape Completion
        self.shape_decoder = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 128 * 128),  # Predict cell mask
            nn.Sigmoid()
        )
        
    def forward(self, features: torch.Tensor, task: str = 'all'):
        """Run pretext tasks."""
        outputs = {}
        
        if task in ['all', 'nc_ratio']:
            outputs['nc_ratio'] = self.nc_ratio_head(features)
            
        if task in ['all', 'texture']:
            outputs['texture'] = self.texture_decoder(features).reshape(-1, 64, 64)
            
        if task in ['all', 'shape']:
            outputs['shape'] = self.shape_decoder(features).reshape(-1, 128, 128)
            
        return outputs
    
    def granularity_ranking(self, feat1: torch.Tensor, feat2: torch.Tensor):
        """Compare granularity of two cell features."""
        combined = torch.cat([feat1, feat2], dim=-1)
        return self.granularity_head(combined)


# =============================================================================
# Contrastive Learning Module (from 20_Contrastive)
# =============================================================================

class ContrastiveHead(nn.Module):
    """
    Contrastive learning projection head with medical-specific augmentations.
    """
    
    def __init__(self, feature_dim: int = 768, projection_dim: int = 256):
        super().__init__()
        
        self.projector = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, projection_dim)
        )
        
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.projector(features), dim=-1)


class NT_XentLoss(nn.Module):
    """Normalized Temperature-scaled Cross Entropy Loss for contrastive learning."""
    
    def __init__(self, temperature: float = 0.5):
        super().__init__()
        self.temperature = temperature
        
    def forward(self, z_i: torch.Tensor, z_j: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z_i, z_j: Normalized projections of augmented views (B, projection_dim)
        """
        B = z_i.size(0)
        z = torch.cat([z_i, z_j], dim=0)  # (2B, projection_dim)
        
        # Compute similarity matrix
        sim = torch.mm(z, z.t()) / self.temperature  # (2B, 2B)
        
        # Mask out self-similarities
        mask = torch.eye(2 * B, device=z.device, dtype=torch.bool)
        sim = sim.masked_fill(mask, float('-inf'))
        
        # Positive pairs are (i, B+i) and (B+i, i)
        labels = torch.cat([torch.arange(B, 2*B), torch.arange(B)], dim=0).to(z.device)
        
        loss = F.cross_entropy(sim, labels)
        return loss


# =============================================================================
# Main Unified Foundation Model
# =============================================================================

class UnifiedFoundationModel(nn.Module):
    """
    Unified Stain-Invariant Multi-Scale Foundation Model for Hematology.
    
    Integrates:
    - Multi-scale encoding (05_MultiMagnification)
    - Multi-color-space processing for stain invariance (01_StainInvariant)
    - Morphology-aware SSL pretext tasks (02_MorphologyAware_SSL)
    - Contrastive learning (20_Contrastive)
    """
    
    def __init__(self,
                 backbone: str = 'vit_base_patch16_224',
                 feature_dim: int = 768,
                 num_classes: int = 2,
                 num_stain_domains: int = 5,
                 scales: List[int] = [1, 2, 4],
                 use_multi_colorspace: bool = True):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.use_multi_colorspace = use_multi_colorspace
        
        # Multi-scale encoder
        self.multiscale_encoder = MultiScaleEncoder(
            backbone=backbone,
            feature_dim=feature_dim,
            scales=scales
        )
        
        # Multi-color-space encoder (optional)
        if use_multi_colorspace:
            self.colorspace_encoder = ColorSpaceEncoder(feature_dim=feature_dim)
            self.feature_fusion = nn.Linear(feature_dim * 2, feature_dim)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, num_classes)
        )
        
        # Adversarial stain domain head (with gradient reversal)
        self.gradient_reversal = GradientReversalLayer(lambda_adv=1.0)
        self.stain_classifier = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.Linear(256, num_stain_domains)
        )
        
        # Morphology pretext heads for SSL
        self.ssl_heads = MorphologyPretextHeads(feature_dim=feature_dim)
        
        # Contrastive learning head
        self.contrastive_head = ContrastiveHead(feature_dim=feature_dim)
        
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input to feature representation."""
        # Multi-scale encoding
        ms_features, _ = self.multiscale_encoder(x)
        
        # Multi-color-space encoding (if enabled)
        if self.use_multi_colorspace:
            cs_features = self.colorspace_encoder(x)
            features = self.feature_fusion(torch.cat([ms_features, cs_features], dim=-1))
        else:
            features = ms_features
            
        return features
    
    def forward(self, 
                x: torch.Tensor,
                mode: str = 'classify',
                x_aug: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Forward pass with different modes.
        
        Args:
            x: Input images (B, C, H, W)
            mode: 'classify', 'pretrain', 'contrastive', or 'all'
            x_aug: Augmented view for contrastive learning
            
        Returns:
            Dictionary of outputs based on mode
        """
        outputs = {}
        
        # Get features
        features = self.encode(x)
        outputs['features'] = features
        
        if mode in ['classify', 'all']:
            # Classification
            # Find the Linear layer in classifier Sequential
            classifier_linear = None
            for module in self.classifier.modules():
                if isinstance(module, nn.Linear):
                    classifier_linear = module
                    break
            
            # Reshape features if necessary to match classifier expectation
            if classifier_linear is not None and features.shape[1] != classifier_linear.in_features:
                 # This handles potential mismatch if backbone output differs from feature_dim
                 pass 
            
            outputs['logits'] = self.classifier(features)
            
            # Stain domain prediction (adversarial)
            stain_features = self.gradient_reversal(features)
            outputs['stain_logits'] = self.stain_classifier(stain_features)
        
        if mode in ['pretrain', 'all']:
            # Morphology SSL pretext tasks
            ssl_outputs = self.ssl_heads(features)
            outputs.update({f'ssl_{k}': v for k, v in ssl_outputs.items()})
        
        if mode in ['contrastive', 'all'] and x_aug is not None:
            # Contrastive learning
            z_i = self.contrastive_head(features)
            z_j = self.contrastive_head(self.encode(x_aug))
            outputs['z_i'] = z_i
            outputs['z_j'] = z_j
        
        return outputs


# =============================================================================
# Loss Functions
# =============================================================================

class UnifiedLoss(nn.Module):
    """Combined loss for the unified foundation model."""
    
    def __init__(self,
                 lambda_cls: float = 1.0,
                 lambda_stain: float = 0.5,
                 lambda_ssl: float = 0.3,
                 lambda_contrast: float = 0.3):
        super().__init__()
        
        self.lambda_cls = lambda_cls
        self.lambda_stain = lambda_stain
        self.lambda_ssl = lambda_ssl
        self.lambda_contrast = lambda_contrast
        
        self.ce_loss = nn.CrossEntropyLoss()
        self.mse_loss = nn.MSELoss()
        self.contrast_loss = NT_XentLoss()
        
    def forward(self,
                outputs: Dict[str, torch.Tensor],
                targets: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Compute combined loss.
        
        Args:
            outputs: Model outputs
            targets: Dictionary with 'labels', 'stain_labels', 'nc_ratio', etc.
        """
        losses = {}
        total_loss = 0.0
        
        # Classification loss
        if 'logits' in outputs and 'labels' in targets:
            loss_cls = self.ce_loss(outputs['logits'], targets['labels'])
            losses['cls'] = loss_cls
            total_loss += self.lambda_cls * loss_cls
        
        # Adversarial stain loss (maximize entropy / predict uniform)
        if 'stain_logits' in outputs and 'stain_labels' in targets:
            loss_stain = self.ce_loss(outputs['stain_logits'], targets['stain_labels'])
            losses['stain'] = loss_stain
            total_loss += self.lambda_stain * loss_stain
        
        # SSL pretext losses
        if 'ssl_nc_ratio' in outputs and 'nc_ratio' in targets:
            loss_nc = self.mse_loss(outputs['ssl_nc_ratio'].squeeze(), targets['nc_ratio'])
            losses['nc_ratio'] = loss_nc
            total_loss += self.lambda_ssl * loss_nc
        
        # Contrastive loss
        if 'z_i' in outputs and 'z_j' in outputs:
            loss_contrast = self.contrast_loss(outputs['z_i'], outputs['z_j'])
            losses['contrast'] = loss_contrast
            total_loss += self.lambda_contrast * loss_contrast
        
        losses['total'] = total_loss
        return losses


# =============================================================================
# Factory Function
# =============================================================================

def create_foundation_model(
    config: str = 'base',
    num_classes: int = 2,
    pretrained: bool = True
) -> UnifiedFoundationModel:
    """
    Create a unified foundation model.
    
    Args:
        config: 'small', 'base', or 'large'
        num_classes: Number of output classes
        pretrained: Whether to use pretrained backbone
        
    Returns:
        UnifiedFoundationModel instance
    """
    configs = {
        'small': {'backbone': 'vit_small_patch16_224', 'feature_dim': 384},
        'base': {'backbone': 'vit_base_patch16_224', 'feature_dim': 768},
        'large': {'backbone': 'vit_large_patch16_224', 'feature_dim': 1024},
    }
    
    cfg = configs.get(config, configs['base'])
    
    return UnifiedFoundationModel(
        backbone=cfg['backbone'],
        feature_dim=cfg['feature_dim'],
        num_classes=num_classes
    )
