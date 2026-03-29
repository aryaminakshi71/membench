"""
Models for Contrastive Forgetting with Fidelity-Guaranteed Compression
"""

from .forgetting_model import ContrastiveForgettingModel
from .compression_model import FidelityGuaranteedCompressor

__all__ = ['ContrastiveForgettingModel', 'FidelityGuaranteedCompressor']
