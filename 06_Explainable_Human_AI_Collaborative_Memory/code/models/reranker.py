"""
Reranking module for improving retrieval relevance.
"""

import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class RerankingConfig:
    """Configuration for reranking."""
    use_reranking: bool = True
    rerank_top_k: int = 50  # Rerank top K candidates
    method: str = "cross_encoder"  # "cross_encoder", "bm25", "hybrid"
    uncertainty_weight: float = 0.1  # Weight for uncertainty in reranking
    diversity_weight: float = 0.05  # Weight for diversity


class Reranker:
    """
    Reranker for improving retrieval relevance.
    """
    
    def __init__(self, config: Optional[RerankingConfig] = None):
        self.config = config or RerankingConfig()
    
    def rerank(
        self,
        query_embedding: np.ndarray,
        candidate_embeddings: np.ndarray,
        candidate_ids: List[str],
        candidate_texts: List[str],
        uncertainties: Optional[np.ndarray] = None,
        k: int = 10
    ) -> Tuple[List[str], np.ndarray, np.ndarray]:
        """
        Rerank candidates based on multiple factors.
        
        Args:
            query_embedding: Query embedding (embedding_dim,)
            candidate_embeddings: Candidate embeddings (n_candidates, embedding_dim)
            candidate_ids: Candidate IDs
            candidate_texts: Candidate texts
            uncertainties: Optional uncertainty values
            k: Number of results to return
            
        Returns:
            (reranked_ids, reranked_similarities, reranked_uncertainties)
        """
        if not self.config.use_reranking or len(candidate_embeddings) == 0:
            # Return original order
            return candidate_ids[:k], np.array([1.0] * min(k, len(candidate_ids))), \
                   uncertainties[:k] if uncertainties is not None else None
        
        n_candidates = len(candidate_embeddings)
        k = min(k, n_candidates)
        
        # Normalize embeddings
        query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)
        candidate_norms = candidate_embeddings / (
            np.linalg.norm(candidate_embeddings, axis=1, keepdims=True) + 1e-8
        )
        
        # Base similarity scores (cosine similarity)
        similarities = np.dot(candidate_norms, query_norm)
        
        # Apply reranking based on method
        if self.config.method == "cross_encoder":
            # Enhanced similarity with uncertainty and diversity
            rerank_scores = self._cross_encoder_rerank(
                similarities, uncertainties, candidate_texts
            )
        elif self.config.method == "bm25":
            # BM25-style reranking (simplified)
            rerank_scores = self._bm25_rerank(
                query_embedding, candidate_embeddings, similarities
            )
        elif self.config.method == "hybrid":
            # Combine multiple signals
            rerank_scores = self._hybrid_rerank(
                similarities, uncertainties, candidate_texts, query_embedding, candidate_embeddings
            )
        else:
            rerank_scores = similarities
        
        # Get top k
        top_k_indices = np.argsort(rerank_scores)[::-1][:k]
        
        reranked_ids = [candidate_ids[i] for i in top_k_indices]
        reranked_similarities = similarities[top_k_indices]
        reranked_uncertainties = uncertainties[top_k_indices] if uncertainties is not None else None
        
        return reranked_ids, reranked_similarities, reranked_uncertainties
    
    def _cross_encoder_rerank(
        self,
        similarities: np.ndarray,
        uncertainties: Optional[np.ndarray],
        texts: List[str]
    ) -> np.ndarray:
        """Cross-encoder style reranking with uncertainty."""
        scores = similarities.copy()
        
        # Adjust by uncertainty (lower uncertainty = higher score)
        if uncertainties is not None:
            uncertainty_penalty = uncertainties * self.config.uncertainty_weight
            scores = scores - uncertainty_penalty
        
        # Add diversity bonus (simplified - prefer longer texts for diversity)
        text_lengths = np.array([len(t) for t in texts])
        length_bonus = (text_lengths / text_lengths.max()) * self.config.diversity_weight
        scores = scores + length_bonus
        
        return scores
    
    def _bm25_rerank(
        self,
        query_embedding: np.ndarray,
        candidate_embeddings: np.ndarray,
        similarities: np.ndarray
    ) -> np.ndarray:
        """BM25-style reranking (simplified)."""
        # Use embedding-based BM25 approximation
        # In practice, this would use actual term frequencies
        # For now, use similarity as base and add term frequency approximation
        scores = similarities.copy()
        
        # Approximate term frequency from embedding magnitude
        tf_approx = np.linalg.norm(candidate_embeddings, axis=1)
        tf_norm = tf_approx / (tf_approx.max() + 1e-8)
        
        # Combine similarity with TF approximation
        scores = 0.7 * scores + 0.3 * tf_norm
        
        return scores
    
    def _hybrid_rerank(
        self,
        similarities: np.ndarray,
        uncertainties: Optional[np.ndarray],
        texts: List[str],
        query_embedding: np.ndarray,
        candidate_embeddings: np.ndarray
    ) -> np.ndarray:
        """Hybrid reranking combining multiple signals."""
        # Start with base similarity
        scores = similarities.copy()
        
        # Uncertainty adjustment
        if uncertainties is not None:
            uncertainty_penalty = uncertainties * self.config.uncertainty_weight
            scores = scores - uncertainty_penalty
        
        # BM25-style term frequency
        tf_approx = np.linalg.norm(candidate_embeddings, axis=1)
        tf_norm = tf_approx / (tf_approx.max() + 1e-8) if tf_approx.max() > 0 else tf_approx
        scores = 0.8 * scores + 0.2 * tf_norm
        
        # Diversity bonus
        text_lengths = np.array([len(t) for t in texts])
        length_bonus = (text_lengths / text_lengths.max()) * self.config.diversity_weight
        scores = scores + length_bonus
        
        return scores
