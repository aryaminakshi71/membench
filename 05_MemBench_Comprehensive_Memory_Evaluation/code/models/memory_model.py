"""
Simple Memory Model for retrieval evaluation.
"""

import numpy as np
from typing import List, Tuple, Optional, Dict, Any
import faiss


class SimpleMemoryModel:
    """
    Simple memory model using FAISS for retrieval.
    """
    
    def __init__(self, embeddings: np.ndarray, memory_ids: List[str], config: Optional[Dict] = None):
        """
        Initialize the simple memory model.
        
        Args:
            embeddings: Memory embeddings array (n_memories, embedding_dim)
            memory_ids: List of memory IDs corresponding to embeddings
            config: Optional configuration dictionary
        """
        self.embeddings = embeddings.astype('float32')
        self.memory_ids = memory_ids
        self.config = config or {}
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(self.embeddings)

    def reset(self):
        """Reset the model state for fresh evaluation (used between seed runs)."""
        # For SimpleMemoryModel, embeddings are set at init and shouldn't change
        pass

    def retrieve(self, query_embedding: np.ndarray, k: int = 10) -> List[Tuple[str, float]]:
        """
        Retrieve top-k memories for a query.
        
        Args:
            query_embedding: Query embedding vector
            k: Number of results to return
            
        Returns:
            List of (memory_id, similarity_score) tuples
        """
        query_emb = query_embedding.astype('float32').reshape(1, -1)
        faiss.normalize_L2(query_emb)
        
        # Use FAISS for efficient retrieval
        index = faiss.IndexFlatIP(self.embeddings.shape[1])
        index.add(self.embeddings)
        distances, indices = index.search(query_emb, min(k, len(self.memory_ids)))
        
        return [(self.memory_ids[idx], float(distances[0][i])) for i, idx in enumerate(indices[0])]
    
    @classmethod
    def from_checkpoint(cls, checkpoint_path: str):
        """Load model from checkpoint (not implemented for simple model)."""
        raise NotImplementedError("SimpleMemoryModel does not support checkpoint loading")
    
    @classmethod
    def from_config(cls, config: Dict[str, Any]):
        """Create model from config (requires embeddings to be provided separately)."""
        # This is a placeholder - embeddings must be provided separately
        return cls(embeddings=np.array([]), memory_ids=[])
