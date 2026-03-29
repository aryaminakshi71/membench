"""
Locality-Sensitive Hashing (LSH) for approximate nearest neighbor search.
Provides sub-linear retrieval complexity.
"""

import numpy as np
import hashlib
from typing import List, Tuple, Dict, Set, Optional
from dataclasses import dataclass
from collections import defaultdict


@dataclass
class LSHHashTable:
    """A single hash table for LSH."""
    table: Dict[int, List[int]]  # hash_value -> list of indices
    hash_functions: List[np.ndarray]  # Random projection vectors


class LSHIndex:
    """
    Locality-Sensitive Hashing index for approximate nearest neighbor search.
    Uses random projections for cosine similarity.
    """
    
    def __init__(
        self,
        embedding_dim: int,
        n_tables: int = 10,
        n_bits: int = 16,
        random_seed: int = 42
    ):
        """
        Initialize LSH index.
        
        Args:
            embedding_dim: Dimension of embeddings
            n_tables: Number of hash tables (more = better recall, slower)
            n_bits: Number of bits per hash (more = fewer collisions, more tables)
            random_seed: Random seed for reproducibility
        """
        self.embedding_dim = embedding_dim
        self.n_tables = n_tables
        self.n_bits = n_bits
        self.random_seed = random_seed
        
        np.random.seed(random_seed)
        
        # Create hash tables
        self.hash_tables: List[LSHHashTable] = []
        self.embeddings: Optional[np.ndarray] = None
        self.size: int = 0
        
        for _ in range(n_tables):
            # Generate random projection vectors
            hash_functions = [
                np.random.randn(embedding_dim) for _ in range(n_bits)
            ]
            hash_table = LSHHashTable(
                table=defaultdict(list),
                hash_functions=hash_functions
            )
            self.hash_tables.append(hash_table)
    
    def add(self, embeddings: np.ndarray):
        """
        Add embeddings to the index.
        
        Args:
            embeddings: Embeddings to add (n_samples, embedding_dim)
        """
        if self.embeddings is None:
            self.embeddings = embeddings
        else:
            self.embeddings = np.vstack([self.embeddings, embeddings])
        
        start_idx = self.size
        self.size += len(embeddings)
        
        # Normalize embeddings for cosine similarity
        normalized = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8)
        
        # Add to each hash table
        for table_idx, hash_table in enumerate(self.hash_tables):
            for emb_idx, emb in enumerate(normalized):
                global_idx = start_idx + emb_idx
                hash_value = self._hash(emb, hash_table.hash_functions)
                hash_table.table[hash_value].append(global_idx)
    
    def _hash(self, embedding: np.ndarray, hash_functions: List[np.ndarray]) -> int:
        """
        Compute hash value for an embedding.
        
        Args:
            embedding: Normalized embedding vector
            hash_functions: List of random projection vectors
            
        Returns:
            Hash value (integer)
        """
        bits = []
        for proj_vec in hash_functions:
            # Project and threshold
            projection = np.dot(embedding, proj_vec)
            bit = 1 if projection >= 0 else 0
            bits.append(str(bit))
        
        # Convert bits to integer hash
        hash_str = ''.join(bits)
        return int(hash_str, 2)
    
    def search(
        self,
        query: np.ndarray,
        k: int = 10,
        max_candidates: int = 1000
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Search for nearest neighbors.
        
        Args:
            query: Query embedding (embedding_dim,)
            k: Number of results to return
            max_candidates: Maximum candidates to consider
            
        Returns:
            (distances, indices) - cosine distances and indices
        """
        if self.size == 0:
            return np.array([]), np.array([])
        
        # Normalize query
        query = query / (np.linalg.norm(query) + 1e-8)
        
        # Collect candidates from all hash tables
        candidate_set: Set[int] = set()
        
        for hash_table in self.hash_tables:
            hash_value = self._hash(query, hash_table.hash_functions)
            if hash_value in hash_table.table:
                candidate_set.update(hash_table.table[hash_value])
        
        if len(candidate_set) == 0:
            # No candidates found, return empty
            return np.array([]), np.array([])
        
        # Limit candidates
        candidates = list(candidate_set)[:max_candidates]
        candidate_embeddings = self.embeddings[candidates]
        
        # Compute cosine distances
        normalized_candidates = candidate_embeddings / (
            np.linalg.norm(candidate_embeddings, axis=1, keepdims=True) + 1e-8
        )
        cosine_similarities = np.dot(normalized_candidates, query)
        cosine_distances = 1 - cosine_similarities
        
        # Get top k
        top_k_indices = np.argsort(cosine_distances)[:k]
        top_k_distances = cosine_distances[top_k_indices]
        top_k_original_indices = np.array([candidates[i] for i in top_k_indices])
        
        return top_k_distances, top_k_original_indices
    
    def clear(self):
        """Clear the index."""
        self.embeddings = None
        self.size = 0
        for hash_table in self.hash_tables:
            hash_table.table.clear()
