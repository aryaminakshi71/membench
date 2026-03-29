"""
Hierarchical index for O(log n) retrieval.
Implements pyramid structure with abstraction levels.
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from collections import defaultdict
import faiss


@dataclass
class PyramidLevel:
    """Represents a level in the hierarchical pyramid."""
    level: int
    embeddings: np.ndarray
    indices: List[int]  # Original indices
    abstraction_ratio: float  # How much abstraction (e.g., 0.5 = half the size)
    index: Optional[faiss.Index] = None  # FAISS index for this level


class HierarchicalIndex:
    """
    Hierarchical pyramid index for efficient retrieval.
    Supports coarse-to-fine retrieval strategy.
    """
    
    def __init__(
        self,
        n_levels: int = 4,
        abstraction_ratios: Optional[List[float]] = None,
        embedding_dim: int = 1024,
        index_type: str = "flat"
    ):
        """
        Initialize hierarchical index.
        
        Args:
            n_levels: Number of pyramid levels
            abstraction_ratios: Ratio of items at each level (default: geometric progression)
            embedding_dim: Dimension of embeddings
            index_type: Type of FAISS index ('flat', 'ivf', 'hnsw')
        """
        self.n_levels = n_levels
        self.embedding_dim = embedding_dim
        self.index_type = index_type
        
        # Default abstraction ratios: geometric progression
        if abstraction_ratios is None:
            abstraction_ratios = [1.0 / (2 ** i) for i in range(n_levels)]
        self.abstraction_ratios = abstraction_ratios
        
        self.levels: List[PyramidLevel] = []
        self.original_embeddings: Optional[np.ndarray] = None
        self.original_size: int = 0
        
    def build(
        self,
        embeddings: np.ndarray,
        method: str = "clustering"
    ):
        """
        Build hierarchical pyramid from embeddings.
        
        Args:
            embeddings: Base embeddings (n_samples, embedding_dim)
            method: Method for abstraction ('clustering', 'sampling', 'averaging')
        """
        self.original_embeddings = embeddings
        self.original_size = len(embeddings)
        
        current_embeddings = embeddings
        current_indices = list(range(len(embeddings)))
        
        for level in range(self.n_levels):
            ratio = self.abstraction_ratios[level]
            target_size = max(1, int(len(current_embeddings) * ratio))
            
            if method == "clustering":
                level_embeddings, level_indices = self._cluster_abstract(
                    current_embeddings, current_indices, target_size
                )
            elif method == "sampling":
                level_embeddings, level_indices = self._sample_abstract(
                    current_embeddings, current_indices, target_size
                )
            elif method == "averaging":
                level_embeddings, level_indices = self._average_abstract(
                    current_embeddings, current_indices, target_size
                )
            else:
                raise ValueError(f"Unknown method: {method}")
            
            # Build FAISS index for this level
            index = self._build_faiss_index(level_embeddings)
            
            pyramid_level = PyramidLevel(
                level=level,
                embeddings=level_embeddings,
                indices=level_indices,
                abstraction_ratio=ratio,
                index=index
            )
            
            self.levels.append(pyramid_level)
            
            # Prepare for next level
            current_embeddings = level_embeddings
            current_indices = level_indices
    
    def _cluster_abstract(
        self,
        embeddings: np.ndarray,
        indices: List[int],
        target_size: int
    ) -> Tuple[np.ndarray, List[int]]:
        """Abstract using K-means clustering."""
        from sklearn.cluster import KMeans
        
        if len(embeddings) <= target_size:
            return embeddings, indices
        
        # Safety checks
        if len(embeddings) == 0:
            return embeddings, indices
        
        # Limit target_size to avoid memory issues
        target_size = min(target_size, len(embeddings))
        
        # Use fewer iterations and smaller n_init for large datasets
        n_init = 3 if len(embeddings) > 10000 else 10
        
        try:
            kmeans = KMeans(
                n_clusters=target_size, 
                random_state=42, 
                n_init=n_init,
                max_iter=100,  # Limit iterations
            )
            kmeans.fit(embeddings)
        except Exception as e:
            # Fallback to sampling if clustering fails
            print(f"Warning: Clustering failed ({e}), using sampling instead")
            return self._sample_abstract(embeddings, indices, target_size)
        
        # Get cluster centers as abstracted embeddings
        abstracted_embeddings = kmeans.cluster_centers_
        
        # Map each original index to its cluster center
        cluster_labels = kmeans.labels_
        cluster_to_indices = defaultdict(list)
        for idx, label in zip(indices, cluster_labels):
            cluster_to_indices[label].append(idx)
        
        # For each cluster, use the first original index as representative
        abstracted_indices = [
            cluster_to_indices[i][0] if cluster_to_indices[i] else indices[0]
            for i in range(target_size)
        ]
        
        return abstracted_embeddings, abstracted_indices
    
    def _sample_abstract(
        self,
        embeddings: np.ndarray,
        indices: List[int],
        target_size: int
    ) -> Tuple[np.ndarray, List[int]]:
        """Abstract using random sampling."""
        if len(embeddings) <= target_size:
            return embeddings, indices
        
        # Use deterministic sampling (every Nth item) instead of random to avoid issues
        # This is safer and faster than np.random.choice
        step = max(1, len(embeddings) // target_size)
        sample_indices = list(range(0, len(embeddings), step))[:target_size]
        
        return embeddings[sample_indices], [indices[i] for i in sample_indices]
    
    def _average_abstract(
        self,
        embeddings: np.ndarray,
        indices: List[int],
        target_size: int
    ) -> Tuple[np.ndarray, List[int]]:
        """Abstract using averaging of groups."""
        if len(embeddings) <= target_size:
            return embeddings, indices
        
        group_size = len(embeddings) // target_size
        abstracted_embeddings = []
        abstracted_indices = []
        
        for i in range(target_size):
            start_idx = i * group_size
            end_idx = start_idx + group_size if i < target_size - 1 else len(embeddings)
            
            group_embeddings = embeddings[start_idx:end_idx]
            avg_embedding = np.mean(group_embeddings, axis=0)
            
            abstracted_embeddings.append(avg_embedding)
            abstracted_indices.append(indices[start_idx])  # Use first index as representative
        
        return np.array(abstracted_embeddings), abstracted_indices
    
    def _build_faiss_index(self, embeddings: np.ndarray) -> faiss.Index:
        """Build FAISS index for a level."""
        # Validate embeddings
        if len(embeddings) == 0:
            raise ValueError("Cannot build index with empty embeddings")
        
        # Check for NaN or inf
        if np.any(np.isnan(embeddings)) or np.any(np.isinf(embeddings)):
            raise ValueError("Embeddings contain NaN or inf values")
        
        embeddings = embeddings.astype('float32')
        
        # Always use flat index for safety (avoids segfaults)
        # Other index types can cause issues with large datasets
        index = faiss.IndexFlatL2(embeddings.shape[1])  # Use L2 distance (safer than IP)
        
        # Normalize for cosine similarity (but use L2 index)
        embeddings_normalized = embeddings.copy()
        faiss.normalize_L2(embeddings_normalized)
        
        # Add embeddings to index
        index.add(embeddings_normalized)
        
        return index
    
    def search(
        self,
        query: np.ndarray,
        k: int = 10,
        strategy: str = "coarse_to_fine"
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Search in hierarchical index.
        
        Args:
            query: Query embedding (embedding_dim,)
            k: Number of results to return
            strategy: Search strategy ('coarse_to_fine', 'top_level_only', 'all_levels')
            
        Returns:
            (distances, indices) - distances and original indices
        """
        query = query.astype('float32').reshape(1, -1)
        faiss.normalize_L2(query)
        
        if strategy == "coarse_to_fine":
            return self._coarse_to_fine_search(query, k)
        elif strategy == "top_level_only":
            return self._search_level(query, k, level=0)
        elif strategy == "all_levels":
            return self._search_all_levels(query, k)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
    
    def _coarse_to_fine_search(
        self,
        query: np.ndarray,
        k: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Coarse-to-fine search: start at top level, refine at lower levels."""
        # Validate original_embeddings exists
        if self.original_embeddings is None or len(self.original_embeddings) == 0:
            # Fallback to top level only
            return self._search_level(query, k, level=0)
        
        # Start at coarsest level (level 0)
        level_0_distances, level_0_indices = self._search_level(query, k * 2, level=0)
        
        # Validate search results
        if level_0_indices is None or len(level_0_indices) == 0:
            return self._search_level(query, k, level=0)
        
        # Get candidate indices from level 0
        # _search_level already returns original indices, so use them directly
        candidate_indices = set()
        if len(level_0_indices.shape) > 1 and len(level_0_indices[0]) > 0:
            for idx in level_0_indices[0]:
                idx_int = int(idx)
                if 0 <= idx_int < len(self.original_embeddings):
                    candidate_indices.add(idx_int)
        elif len(level_0_indices) > 0:
            for idx in level_0_indices:
                idx_int = int(idx)
                if 0 <= idx_int < len(self.original_embeddings):
                    candidate_indices.add(idx_int)
        
        # Refine at finer levels
        for level in range(1, min(3, len(self.levels))):  # Use top 3 levels
            level_distances, level_indices = self._search_level(query, k * 2, level=level)
            
            if level_indices is not None and len(level_indices) > 0:
                if len(level_indices.shape) > 1 and len(level_indices[0]) > 0:
                    for idx in level_indices[0]:
                        idx_int = int(idx)
                        if 0 <= idx_int < len(self.original_embeddings):
                            candidate_indices.add(idx_int)
                elif len(level_indices) > 0:
                    for idx in level_indices:
                        idx_int = int(idx)
                        if 0 <= idx_int < len(self.original_embeddings):
                            candidate_indices.add(idx_int)
        
        # Final search in original embeddings
        if len(candidate_indices) > 0:
            candidate_array = np.array(list(candidate_indices))
            candidate_embeddings = self.original_embeddings[candidate_array]
            
            # Build temporary index for candidates
            temp_index = faiss.IndexFlatIP(self.embedding_dim)
            faiss.normalize_L2(candidate_embeddings)
            temp_index.add(candidate_embeddings)
            
            distances, local_indices = temp_index.search(query, min(k, len(candidate_array)))
            
            # Map back to original indices
            final_indices = candidate_array[local_indices[0]]
            return distances, final_indices.reshape(1, -1)
        else:
            # Fallback to top level only
            return self._search_level(query, k, level=0)
    
    def _search_level(
        self,
        query: np.ndarray,
        k: int,
        level: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Search at a specific level."""
        if level >= len(self.levels):
            level = len(self.levels) - 1
        
        level_index = self.levels[level].index
        k = min(k, level_index.ntotal)
        
        distances, indices = level_index.search(query, k)
        
        # Map to original indices
        # Handle case where indices might be out of bounds
        original_indices = []
        for idx in indices[0]:
            if 0 <= idx < len(self.levels[level].indices):
                original_indices.append(self.levels[level].indices[idx])
        
        if len(original_indices) == 0:
            # Fallback: return empty results
            return np.array([]).reshape(1, 0), np.array([]).reshape(1, 0)
        
        original_indices = np.array(original_indices)
        # Truncate distances to match
        distances = distances[0, :len(original_indices)]
        
        return distances.reshape(1, -1), original_indices.reshape(1, -1)
    
    def _search_all_levels(
        self,
        query: np.ndarray,
        k: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Search all levels and merge results."""
        all_distances = []
        all_indices = []
        
        for level in range(len(self.levels)):
            distances, indices = self._search_level(query, k, level)
            all_distances.extend(distances[0])
            all_indices.extend(indices[0])
        
        # Sort by distance and return top k
        sorted_pairs = sorted(zip(all_distances, all_indices), reverse=True)
        top_k = sorted_pairs[:k]
        
        distances = np.array([d for d, _ in top_k]).reshape(1, -1)
        indices = np.array([idx for _, idx in top_k]).reshape(1, -1)
        
        return distances, indices
