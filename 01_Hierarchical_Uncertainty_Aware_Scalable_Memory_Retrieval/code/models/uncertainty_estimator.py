"""
Uncertainty estimation for memory retrieval.
Estimates per-memory uncertainty and retrieval uncertainty.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Optional, Union
from sklearn.mixture import GaussianMixture


class UncertaintyEstimator(nn.Module):
    """
    Estimates uncertainty for memory embeddings.
    Uses ensemble methods and distance-based uncertainty.
    """
    
    def __init__(
        self,
        embedding_dim: int,
        n_components: int = 5,
        method: str = "ensemble"
    ):
        """
        Initialize uncertainty estimator.
        
        Args:
            embedding_dim: Dimension of embeddings
            n_components: Number of components for GMM (if using GMM method)
            method: Uncertainty estimation method ('ensemble', 'distance', 'gmm')
        """
        super().__init__()
        
        self.embedding_dim = embedding_dim
        self.n_components = n_components
        self.method = method
        
        if method == "ensemble":
            # Create multiple projection heads for ensemble
            self.projections = nn.ModuleList([
                nn.Linear(embedding_dim, embedding_dim)
                for _ in range(3)
            ])
        elif method == "gmm":
            # Gaussian Mixture Model for density estimation
            self.gmm = None
            self.is_fitted = False
        elif method == "distance":
            # Distance-based uncertainty (no learnable params)
            pass
        elif method == "none":
            # No uncertainty estimation (ablation baseline)
            pass
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def fit_gmm(self, embeddings: np.ndarray):
        """
        Fit GMM to embeddings for density-based uncertainty.
        
        Args:
            embeddings: Training embeddings (n_samples, embedding_dim)
        """
        if self.method != "gmm":
            return
        
        self.gmm = GaussianMixture(n_components=self.n_components)
        self.gmm.fit(embeddings)
        self.is_fitted = True
    
    def estimate_uncertainty(
        self,
        embeddings: Union[torch.Tensor, np.ndarray],
        reference_embeddings: Optional[Union[torch.Tensor, np.ndarray]] = None
    ) -> np.ndarray:
        """
        Estimate uncertainty for embeddings.
        
        Args:
            embeddings: Embeddings to estimate uncertainty for
            reference_embeddings: Reference embeddings for distance-based uncertainty
            
        Returns:
            Array of uncertainty scores (n_samples,)
        """
        if isinstance(embeddings, torch.Tensor):
            embeddings_np = embeddings.detach().cpu().numpy()
        else:
            embeddings_np = embeddings
        
        if self.method == "ensemble":
            return self._ensemble_uncertainty(embeddings)
        elif self.method == "distance":
            if reference_embeddings is None:
                raise ValueError("reference_embeddings required for distance method")
            return self._distance_uncertainty(embeddings_np, reference_embeddings)
        elif self.method == "gmm":
            if not self.is_fitted:
                raise ValueError("GMM must be fitted before use")
            return self._gmm_uncertainty(embeddings_np)
        elif self.method == "none":
            # No uncertainty — return uniform scores (ablation baseline)
            return np.ones(len(embeddings_np), dtype=np.float32) * 0.5
        else:
            raise ValueError(f"Unknown method: {self.method}")
    
    def _ensemble_uncertainty(self, embeddings: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
        """Estimate uncertainty using ensemble of projections."""
        # Convert to tensor if needed
        if isinstance(embeddings, np.ndarray):
            embeddings = torch.from_numpy(embeddings).float()
        
        # Move to same device as model
        device = next(self.projections[0].parameters()).device
        embeddings = embeddings.to(device)
        
        if not self.training:
            self.eval()
        
        with torch.no_grad():
            projections = []
            for proj in self.projections:
                proj_emb = proj(embeddings)
                projections.append(proj_emb)
            
            # Uncertainty is variance across projections
            stacked = torch.stack(projections, dim=0)  # (n_projections, n_samples, dim)
            variance = torch.var(stacked, dim=0)  # (n_samples, dim)
            uncertainty = torch.mean(variance, dim=1)  # (n_samples,)
            
            return uncertainty.cpu().numpy()
    
    def _distance_uncertainty(
        self,
        embeddings: np.ndarray,
        reference: Union[torch.Tensor, np.ndarray]
    ) -> np.ndarray:
        """
        Estimate uncertainty based on distance to reference embeddings.
        Calibrated to produce more realistic uncertainty values.
        """
        if isinstance(reference, torch.Tensor):
            reference = reference.detach().cpu().numpy()
        
        # Compute distances to nearest neighbors
        from sklearn.metrics.pairwise import cosine_distances
        
        distances = cosine_distances(embeddings, reference)
        
        # Uncertainty = mean distance to k nearest neighbors (more stable than min)
        k = min(5, len(reference))
        nearest_distances = np.partition(distances, k-1, axis=1)[:, :k]
        uncertainty = np.mean(nearest_distances, axis=1)
        
        # Calibrate uncertainty: normalize to [0, 1] range and apply scaling
        # Cosine distance is in [0, 2], so normalize
        uncertainty_normalized = uncertainty / 2.0
        
        # Apply calibration: use square root to spread values more evenly
        # This prevents all values from clustering near 0
        uncertainty_calibrated = np.sqrt(uncertainty_normalized)
        
        # Ensure values are in reasonable range [0.01, 1.0]
        uncertainty_calibrated = np.clip(uncertainty_calibrated, 0.01, 1.0)
        
        return uncertainty_calibrated
    
    def _gmm_uncertainty(self, embeddings: np.ndarray) -> np.ndarray:
        """Estimate uncertainty using GMM density."""
        # Negative log-likelihood as uncertainty measure
        log_probs = self.gmm.score_samples(embeddings)
        uncertainty = -log_probs  # Higher uncertainty = lower density
        
        return uncertainty
    
    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for PyTorch compatibility.
        
        Args:
            embeddings: Input embeddings
            
        Returns:
            Uncertainty scores
        """
        uncertainty = self.estimate_uncertainty(embeddings)
        return torch.from_numpy(uncertainty).to(embeddings.device)
