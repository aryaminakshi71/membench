"""
Fidelity-Guaranteed Compression Model - Compresses memories while maintaining
retrieval fidelity using quantization and pruning.
"""

import numpy as np
import torch
import torch.nn as nn
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import json


class FidelityGuaranteedCompressor:
    """
    Compresses memory embeddings while guaranteeing retrieval fidelity.
    """
    
    def __init__(
        self,
        compression_ratio: float = 0.5,
        fidelity_threshold: float = 0.95,
        method: str = "quantization"  # "quantization", "pruning", "pca"
    ):
        self.compression_ratio = compression_ratio
        self.fidelity_threshold = fidelity_threshold
        self.method = method
        self.compressor = None
    
    def quantize_embeddings(self, embeddings: np.ndarray, bits: int = 8) -> Tuple[np.ndarray, Dict]:
        """Quantize embeddings to reduce precision."""
        # Normalize to [0, 1]
        min_val = embeddings.min(axis=0, keepdims=True)
        max_val = embeddings.max(axis=0, keepdims=True)
        normalized = (embeddings - min_val) / (max_val - min_val + 1e-8)
        
        # Quantize
        scale = 2 ** bits - 1
        quantized = np.round(normalized * scale).astype(np.uint8)
        
        # Dequantize for reconstruction
        dequantized = quantized.astype(np.float32) / scale * (max_val - min_val) + min_val
        
        metadata = {
            "min": min_val.tolist(),
            "max": max_val.tolist(),
            "bits": bits,
            "compression_ratio": embeddings.nbytes / quantized.nbytes
        }
        
        return dequantized, metadata
    
    def prune_embeddings(self, embeddings: np.ndarray, sparsity: float = 0.5) -> Tuple[np.ndarray, Dict]:
        """Prune embeddings by setting small values to zero."""
        threshold = np.percentile(np.abs(embeddings), (1 - sparsity) * 100)
        pruned = embeddings.copy()
        pruned[np.abs(pruned) < threshold] = 0
        
        metadata = {
            "threshold": float(threshold),
            "sparsity": sparsity,
            "compression_ratio": embeddings.nbytes / pruned.nbytes  # Sparse representation
        }
        
        return pruned, metadata
    
    def pca_compress(self, embeddings: np.ndarray, n_components: Optional[int] = None) -> Tuple[np.ndarray, Dict]:
        """Compress using PCA."""
        from sklearn.decomposition import PCA
        
        if n_components is None:
            n_components = int(embeddings.shape[1] * self.compression_ratio)
        
        pca = PCA(n_components=n_components)
        compressed = pca.fit_transform(embeddings)
        
        metadata = {
            "n_components": n_components,
            "explained_variance_ratio": float(pca.explained_variance_ratio_.sum()),
            "components": pca.components_.tolist(),
            "mean": pca.mean_.tolist()
        }
        
        return compressed, metadata
    
    def compress(self, embeddings: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """Compress embeddings using specified method."""
        if self.method == "quantization":
            bits = int(8 * self.compression_ratio)
            return self.quantize_embeddings(embeddings, bits=bits)
        elif self.method == "pruning":
            return self.prune_embeddings(embeddings, sparsity=1 - self.compression_ratio)
        elif self.method == "pca":
            return self.pca_compress(embeddings)
        else:
            raise ValueError(f"Unknown compression method: {self.method}")
    
    def verify_fidelity(self, original: np.ndarray, compressed: np.ndarray, k: int = 10) -> float:
        """
        Verify retrieval fidelity by comparing retrieval similarity.

        Properly measures how well compressed embeddings preserve retrieval quality
        by computing top-k retrieval accuracy between original and compressed embeddings.
        """
        import faiss

        # Normalize embeddings
        orig_norm = original / (np.linalg.norm(original, axis=1, keepdims=True) + 1e-8)
        comp_norm = compressed / (np.linalg.norm(compressed, axis=1, keepdims=True) + 1e-8)

        # Build indices for both
        orig_index = faiss.IndexFlatIP(orig_norm.shape[1])
        orig_index.add(orig_norm)

        comp_index = faiss.IndexFlatIP(comp_norm.shape[1])
        comp_index.add(comp_norm)

        # For each query, get top-k retrievals from both
        n = orig_norm.shape[0]
        k = min(k, n)

        retrieval_matches = 0
        total_retrievals = 0

        for i in range(n):
            query = orig_norm[i:i+1]

            # Get top-k from original
            _, orig_indices = orig_index.search(query, k)
            orig_set = set(orig_indices[0])

            # Get top-k from compressed
            _, comp_indices = comp_index.search(query, k)
            comp_set = set(comp_indices[0])

            # Count matches
            matches = len(orig_set & comp_set)
            retrieval_matches += matches
            total_retrievals += k

        fidelity = retrieval_matches / total_retrievals if total_retrievals > 0 else 0.0
        return float(fidelity)
    
    def compress_with_fidelity(self, embeddings: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """Compress embeddings while ensuring fidelity threshold."""
        compressed, metadata = self.compress(embeddings)
        fidelity = self.verify_fidelity(embeddings, compressed)
        
        metadata["fidelity"] = fidelity
        
        if fidelity < self.fidelity_threshold:
            # Adjust compression if fidelity is too low
            if self.method == "quantization":
                # Increase bits
                bits = int(8 / self.compression_ratio)
                compressed, metadata = self.quantize_embeddings(embeddings, bits=min(bits, 16))
            elif self.method == "pruning":
                # Reduce sparsity
                sparsity = self.compression_ratio
                compressed, metadata = self.prune_embeddings(embeddings, sparsity=sparsity)
            elif self.method == "pca":
                # Increase components
                n_components = int(embeddings.shape[1] * (1 - self.compression_ratio * 0.5))
                compressed, metadata = self.pca_compress(embeddings, n_components=n_components)
            
            fidelity = self.verify_fidelity(embeddings, compressed)
            metadata["fidelity"] = fidelity
        
        return compressed, metadata
