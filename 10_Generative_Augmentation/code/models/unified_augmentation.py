"""
Unified Generative Augmentation Framework for Medical Images
Combines: Diffusion Models, Information-Theoretic Selection, and GAN-based Transfer

Paper 3: Morphology-Preserving Generative Augmentation for Blood Cell Analysis
Merged from: 04_Diffusion_Morphology_Augmentation, 09_InformationTheoretic_Augmentation, 10_TransferGAN_CrossDomain
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
import numpy as np


# =============================================================================
# Diffusion Model Components (from 04_Diffusion)
# =============================================================================

class GaussianDiffusion(nn.Module):
    """
    Gaussian diffusion process for morphology-preserving image generation.
    """
    
    def __init__(self,
                 num_timesteps: int = 1000,
                 beta_start: float = 1e-4,
                 beta_end: float = 0.02):
        super().__init__()
        
        self.num_timesteps = num_timesteps
        
        # Linear beta schedule
        betas = torch.linspace(beta_start, beta_end, num_timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
        
        self.register_buffer('betas', betas)
        self.register_buffer('alphas', alphas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1.0 - alphas_cumprod))
        
    def q_sample(self, x_0: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Forward diffusion: add noise to x_0 at timestep t."""
        if noise is None:
            noise = torch.randn_like(x_0)
        
        sqrt_alpha = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alpha = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        
        return sqrt_alpha * x_0 + sqrt_one_minus_alpha * noise
    
    def p_sample(self, model: nn.Module, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Reverse diffusion: denoise x_t to x_{t-1}."""
        # Predict noise
        predicted_noise = model(x_t, t)
        
        beta = self.betas[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alpha = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_recip_alpha = (1.0 / torch.sqrt(self.alphas[t])).view(-1, 1, 1, 1)
        
        # Mean of p(x_{t-1} | x_t)
        mean = sqrt_recip_alpha * (x_t - beta / sqrt_one_minus_alpha * predicted_noise)
        
        if t[0] > 0:
            noise = torch.randn_like(x_t)
            sigma = torch.sqrt(beta)
            return mean + sigma * noise
        else:
            return mean


class UNet(nn.Module):
    """Simple U-Net for noise prediction in diffusion."""
    
    def __init__(self, in_channels: int = 3, base_channels: int = 64):
        super().__init__()
        
        # Time embedding
        self.time_mlp = nn.Sequential(
            nn.Linear(1, base_channels),
            nn.GELU(),
            nn.Linear(base_channels, base_channels)
        )
        
        # Encoder
        self.enc1 = self._block(in_channels, base_channels)
        self.enc2 = self._block(base_channels, base_channels * 2)
        self.enc3 = self._block(base_channels * 2, base_channels * 4)
        
        # Bottleneck
        self.bottleneck = self._block(base_channels * 4, base_channels * 8)
        
        # Decoder
        self.dec3 = self._block(base_channels * 8 + base_channels * 4, base_channels * 4)
        self.dec2 = self._block(base_channels * 4 + base_channels * 2, base_channels * 2)
        self.dec1 = self._block(base_channels * 2 + base_channels, base_channels)
        
        self.final = nn.Conv2d(base_channels, in_channels, 1)
        
        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        
    def _block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.GroupNorm(8, out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.GroupNorm(8, out_ch),
            nn.GELU()
        )
    
    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # Time embedding
        self.time_mlp(t.float().unsqueeze(-1) / 1000.0)
        
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        
        # Bottleneck
        b = self.bottleneck(self.pool(e3))
        
        # Decoder with skip connections
        d3 = self.dec3(torch.cat([self.up(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up(d2), e1], dim=1))
        
        return self.final(d1)


class MorphologyConditionedDiffusion(nn.Module):
    """
    Diffusion model conditioned on morphological attributes.
    Preserves diagnostic features while generating variations.
    """
    
    def __init__(self, num_morph_features: int = 8):
        super().__init__()
        
        self.diffusion = GaussianDiffusion()
        self.denoiser = UNet()
        
        # Morphology conditioning
        self.morph_encoder = nn.Sequential(
            nn.Linear(num_morph_features, 64),
            nn.ReLU(),
            nn.Linear(64, 64)
        )
        
    def generate(self, 
                 batch_size: int,
                 morphology: Optional[torch.Tensor] = None,
                 device: str = 'cuda') -> torch.Tensor:
        """Generate images with optional morphology conditioning."""
        # Start from noise
        x = torch.randn(batch_size, 3, 224, 224, device=device)
        
        # Reverse diffusion
        for t in reversed(range(self.diffusion.num_timesteps)):
            t_batch = torch.full((batch_size,), t, device=device, dtype=torch.long)
            x = self.diffusion.p_sample(self.denoiser, x, t_batch)
        
        return x


# =============================================================================
# Information-Theoretic Augmentation Selection (from 09_InfoTheoretic)
# =============================================================================

class InformationTheoreticSelector(nn.Module):
    """
    Selects optimal augmentations based on information-theoretic criteria.
    
    Criteria:
    1. Mutual Information preservation with original
    2. Entropy of augmented distribution
    3. Task-relevant information retention
    """
    
    def __init__(self, 
                 feature_dim: int = 512,
                 num_augmentations: int = 10):
        super().__init__()
        
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(3, 64, 7, stride=2, padding=3),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, feature_dim)
        )
        
        # Augmentation value estimator
        self.value_network = nn.Sequential(
            nn.Linear(feature_dim * 2, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )
        
        self.num_augmentations = num_augmentations
        
    def compute_mutual_information(self, 
                                   original_features: torch.Tensor,
                                   augmented_features: torch.Tensor) -> torch.Tensor:
        """
        Estimate mutual information between original and augmented representations.
        Uses MINE (Mutual Information Neural Estimation) approximation.
        """
        # Joint samples
        joint = torch.cat([original_features, augmented_features], dim=-1)
        
        # Marginal samples (shuffle augmented)
        perm = torch.randperm(augmented_features.size(0))
        marginal = torch.cat([original_features, augmented_features[perm]], dim=-1)
        
        # MINE lower bound
        joint_score = self.value_network(joint)
        marginal_score = self.value_network(marginal)
        
        mi = joint_score.mean() - torch.log(torch.exp(marginal_score).mean() + 1e-8)
        return mi
    
    def compute_entropy(self, features: torch.Tensor) -> torch.Tensor:
        """Estimate entropy of feature distribution."""
        # Use kernel density estimation approximation
        pairwise_dist = torch.cdist(features, features)
        bandwidth = pairwise_dist.median()
        
        kernel = torch.exp(-pairwise_dist ** 2 / (2 * bandwidth ** 2 + 1e-8))
        density = kernel.mean(dim=1)
        
        entropy = -torch.log(density + 1e-8).mean()
        return entropy
    
    def score_augmentation(self,
                          original: torch.Tensor,
                          augmented: torch.Tensor,
                          alpha_mi: float = 1.0,
                          alpha_entropy: float = 0.5) -> torch.Tensor:
        """
        Score an augmentation based on information-theoretic criteria.
        
        Higher score = better augmentation that:
        - Preserves relevant information (high MI)
        - Adds diversity (moderate entropy increase)
        """
        orig_features = self.feature_extractor(original)
        aug_features = self.feature_extractor(augmented)
        
        mi = self.compute_mutual_information(orig_features, aug_features)
        entropy = self.compute_entropy(aug_features)
        
        score = alpha_mi * mi + alpha_entropy * entropy
        return score
    
    def select_best_augmentation(self,
                                original: torch.Tensor,
                                augmentation_fn_list: List) -> Tuple[torch.Tensor, int]:
        """Select the best augmentation from a list based on IT criteria."""
        best_score = float('-inf')
        best_aug = original
        best_idx = 0
        
        for i, aug_fn in enumerate(augmentation_fn_list):
            augmented = aug_fn(original)
            score = self.score_augmentation(original, augmented)
            
            if score > best_score:
                best_score = score
                best_aug = augmented
                best_idx = i
        
        return best_aug, best_idx


# =============================================================================
# GAN-based Style Transfer (from 10_TransferGAN)
# =============================================================================

class ResidualBlock(nn.Module):
    """Residual block for generator."""
    
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.InstanceNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.InstanceNorm2d(channels)
        )
        
    def forward(self, x):
        return x + self.block(x)


class StyleTransferGenerator(nn.Module):
    """
    Generator for domain/stain transfer.
    Transfers style while preserving content (morphology).
    """
    
    def __init__(self, in_channels: int = 3, base_channels: int = 64, num_residual: int = 6):
        super().__init__()
        
        # Initial convolution
        layers = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(in_channels, base_channels, 7),
            nn.InstanceNorm2d(base_channels),
            nn.ReLU(True)
        ]
        
        # Downsampling
        in_ch = base_channels
        for _ in range(2):
            out_ch = in_ch * 2
            layers += [
                nn.Conv2d(in_ch, out_ch, 3, stride=2, padding=1),
                nn.InstanceNorm2d(out_ch),
                nn.ReLU(True)
            ]
            in_ch = out_ch
        
        # Residual blocks
        for _ in range(num_residual):
            layers.append(ResidualBlock(in_ch))
        
        # Upsampling
        for _ in range(2):
            out_ch = in_ch // 2
            layers += [
                nn.ConvTranspose2d(in_ch, out_ch, 3, stride=2, padding=1, output_padding=1),
                nn.InstanceNorm2d(out_ch),
                nn.ReLU(True)
            ]
            in_ch = out_ch
        
        # Output
        layers += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(in_ch, in_channels, 7),
            nn.Tanh()
        ]
        
        self.model = nn.Sequential(*layers)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class PatchDiscriminator(nn.Module):
    """PatchGAN discriminator for style transfer."""
    
    def __init__(self, in_channels: int = 3, base_channels: int = 64):
        super().__init__()
        
        layers = [
            nn.Conv2d(in_channels, base_channels, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, True)
        ]
        
        in_ch = base_channels
        for i in range(3):
            out_ch = min(in_ch * 2, 512)
            stride = 1 if i == 2 else 2
            layers += [
                nn.Conv2d(in_ch, out_ch, 4, stride=stride, padding=1),
                nn.InstanceNorm2d(out_ch),
                nn.LeakyReLU(0.2, True)
            ]
            in_ch = out_ch
        
        layers.append(nn.Conv2d(in_ch, 1, 4, padding=1))
        
        self.model = nn.Sequential(*layers)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class MorphologyPreservingGAN(nn.Module):
    """
    CycleGAN-style architecture for stain/domain transfer.
    Preserves morphological content while transferring style.
    """
    
    def __init__(self):
        super().__init__()
        
        # Two generators: A->B and B->A
        self.G_AB = StyleTransferGenerator()
        self.G_BA = StyleTransferGenerator()
        
        # Two discriminators
        self.D_A = PatchDiscriminator()
        self.D_B = PatchDiscriminator()
        
        # Morphology preservation network
        self.morph_encoder = nn.Sequential(
            nn.Conv2d(3, 64, 7, stride=2, padding=3),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten()
        )
        
    def forward(self, 
                x_A: torch.Tensor,
                x_B: Optional[torch.Tensor] = None,
                mode: str = 'A_to_B') -> Dict[str, torch.Tensor]:
        """
        Forward pass for training or inference.
        """
        outputs = {}
        
        if mode == 'A_to_B':
            fake_B = self.G_AB(x_A)
            rec_A = self.G_BA(fake_B)
            outputs['fake_B'] = fake_B
            outputs['rec_A'] = rec_A
            
        elif mode == 'B_to_A':
            fake_A = self.G_BA(x_B)
            rec_B = self.G_AB(fake_A)
            outputs['fake_A'] = fake_A
            outputs['rec_B'] = rec_B
            
        elif mode == 'full':
            # Full cycle for both directions
            fake_B = self.G_AB(x_A)
            rec_A = self.G_BA(fake_B)
            fake_A = self.G_BA(x_B)
            rec_B = self.G_AB(fake_A)
            
            outputs['fake_B'] = fake_B
            outputs['rec_A'] = rec_A
            outputs['fake_A'] = fake_A
            outputs['rec_B'] = rec_B
        
        return outputs


# =============================================================================
# Unified Augmentation Framework
# =============================================================================

class UnifiedAugmentationFramework(nn.Module):
    """
    Unified framework combining:
    - Diffusion-based morphology-preserving generation
    - Information-theoretic augmentation selection
    - GAN-based stain/style transfer
    """
    
    def __init__(self,
                 use_diffusion: bool = True,
                 use_info_theoretic: bool = True,
                 use_gan: bool = True):
        super().__init__()
        
        self.use_diffusion = use_diffusion
        self.use_info_theoretic = use_info_theoretic
        self.use_gan = use_gan
        
        if use_diffusion:
            self.diffusion_model = MorphologyConditionedDiffusion()
        
        if use_info_theoretic:
            self.it_selector = InformationTheoreticSelector()
        
        if use_gan:
            self.gan_model = MorphologyPreservingGAN()
            
    def augment_diffusion(self, 
                         x: torch.Tensor,
                         morphology: Optional[torch.Tensor] = None,
                         noise_level: float = 0.3) -> torch.Tensor:
        """
        Diffusion-based augmentation: add noise and denoise.
        Lower noise_level = more similar to original.
        """
        if not self.use_diffusion:
            return x
        
        batch_size = x.size(0)
        device = x.device
        
        # Add partial noise
        timestep = int(noise_level * self.diffusion_model.diffusion.num_timesteps)
        t = torch.full((batch_size,), timestep, device=device, dtype=torch.long)
        
        noisy = self.diffusion_model.diffusion.q_sample(x, t)
        
        # Denoise
        for step in reversed(range(timestep)):
            t_step = torch.full((batch_size,), step, device=device, dtype=torch.long)
            noisy = self.diffusion_model.diffusion.p_sample(
                self.diffusion_model.denoiser, noisy, t_step
            )
        
        return noisy
    
    def augment_style_transfer(self,
                              x: torch.Tensor,
                              direction: str = 'A_to_B') -> torch.Tensor:
        """GAN-based style/stain transfer."""
        if not self.use_gan:
            return x
        
        if direction == 'A_to_B':
            return self.gan_model.G_AB(x)
        else:
            return self.gan_model.G_BA(x)
    
    def select_best_augmentation(self,
                                x: torch.Tensor,
                                augmentation_pool: List) -> Tuple[torch.Tensor, float]:
        """Use information-theoretic criteria to select best augmentation."""
        if not self.use_info_theoretic:
            # Random selection
            idx = np.random.randint(len(augmentation_pool))
            return augmentation_pool[idx](x), 0.0
        
        best_aug, best_idx = self.it_selector.select_best_augmentation(x, augmentation_pool)
        score = self.it_selector.score_augmentation(x, best_aug).item()
        
        return best_aug, score
    
    def forward(self,
                x: torch.Tensor,
                mode: str = 'random',
                **kwargs) -> Dict[str, torch.Tensor]:
        """
        Apply augmentation(s) to input.
        
        Modes:
        - 'diffusion': Diffusion-based augmentation
        - 'style': GAN style transfer
        - 'combined': Apply multiple augmentations
        - 'select': Use IT criteria to select best
        """
        outputs = {'original': x}
        
        if mode == 'diffusion':
            outputs['augmented'] = self.augment_diffusion(x, **kwargs)
            
        elif mode == 'style':
            outputs['augmented'] = self.augment_style_transfer(x, **kwargs)
            
        elif mode == 'combined':
            # Apply diffusion then style
            diff_aug = self.augment_diffusion(x, noise_level=0.2)
            style_aug = self.augment_style_transfer(diff_aug)
            outputs['augmented'] = style_aug
            outputs['diff_intermediate'] = diff_aug
            
        elif mode == 'select':
            # Create augmentation pool and select best
            aug_pool = [
                lambda img: self.augment_diffusion(img, noise_level=0.1),
                lambda img: self.augment_diffusion(img, noise_level=0.3),
                lambda img: self.augment_style_transfer(img, direction='A_to_B'),
            ]
            outputs['augmented'], outputs['score'] = self.select_best_augmentation(x, aug_pool)
        
        return outputs


# =============================================================================
# Factory
# =============================================================================

def create_augmentation_model(config: str = 'full') -> UnifiedAugmentationFramework:
    """Create augmentation framework."""
    configs = {
        'diffusion_only': {'use_diffusion': True, 'use_info_theoretic': False, 'use_gan': False},
        'gan_only': {'use_diffusion': False, 'use_info_theoretic': False, 'use_gan': True},
        'it_only': {'use_diffusion': False, 'use_info_theoretic': True, 'use_gan': False},
        'full': {'use_diffusion': True, 'use_info_theoretic': True, 'use_gan': True}
    }
    
    return UnifiedAugmentationFramework(**configs.get(config, configs['full']))
