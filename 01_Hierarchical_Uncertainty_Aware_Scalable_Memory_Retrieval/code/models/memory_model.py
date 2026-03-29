"""
Unified memory retrieval model combining:
- Hierarchical pyramid structures
- Uncertainty quantification
- Sub-linear indexing (LSH, Bloom filters)
"""

import numpy as np
import torch
from typing import List, Dict, Tuple, Optional, Union
from dataclasses import dataclass
from pathlib import Path

from .encoder import EmbeddingEncoder
from .uncertainty_estimator import UncertaintyEstimator
from .hierarchical_index import HierarchicalIndex
from .lsh_index import LSHIndex
from .bloom_filter import BloomFilter
from .reranker import Reranker, RerankingConfig
from utils.device import default_device


@dataclass
class MemoryItem:
    """Represents a memory item."""
    id: str
    text: str
    embedding: Optional[np.ndarray] = None
    uncertainty: Optional[float] = None
    metadata: Optional[Dict] = None


class HierarchicalUncertaintyMemoryModel:
    """
    Unified memory retrieval model combining hierarchical structures,
    uncertainty quantification, and sub-linear indexing.
    """
    
    def __init__(
        self,
        embedding_model: str = "BAAI/bge-large-en-v1.5",
        n_pyramid_levels: int = 4,
        use_lsh: bool = True,
        use_bloom: bool = True,
        uncertainty_method: str = "ensemble",
        device: Optional[str] = None,
        config: Optional[Dict] = None
    ):
        """
        Initialize the memory model.
        
        Args:
            embedding_model: Name of embedding model
            n_pyramid_levels: Number of pyramid levels
            use_lsh: Whether to use LSH for sub-linear retrieval
            use_bloom: Whether to use Bloom filter for membership testing
            uncertainty_method: Uncertainty estimation method
            device: Device to run on
            config: Additional configuration
        """
        self.config = config or {}
        self.device = default_device(device)
        
        # Initialize encoder
        self.encoder = EmbeddingEncoder(
            model_name=embedding_model,
            device=self.device
        )
        embedding_dim = self.encoder.get_embedding_dim()
        
        # Initialize uncertainty estimator
        self.uncertainty_estimator = UncertaintyEstimator(
            embedding_dim=embedding_dim,
            method=uncertainty_method
        )
        
        # Initialize hierarchical index
        self.hierarchical_index = HierarchicalIndex(
            n_levels=n_pyramid_levels,
            embedding_dim=embedding_dim,
            index_type=self.config.get("index_type", "flat")
        )
        
        # Initialize LSH index (optional)
        self.lsh_index: Optional[LSHIndex] = None
        if use_lsh:
            self.lsh_index = LSHIndex(
                embedding_dim=embedding_dim,
                n_tables=self.config.get("lsh_n_tables", 10),
                n_bits=self.config.get("lsh_n_bits", 16)
            )
        
        # Initialize Bloom filter (optional)
        self.bloom_filter: Optional[BloomFilter] = None
        if use_bloom:
            # Use target error rate of 0.05 (5%) for better performance
            estimated_capacity = self.config.get("bloom_capacity", 100000)
            target_error_rate = self.config.get("bloom_error_rate", 0.05)  # 5% target FPR
            self.bloom_filter = BloomFilter(
                capacity=estimated_capacity,
                error_rate=target_error_rate
            )
        
        # Initialize reranker
        rerank_config_dict = self.config.get("reranking", {})
        rerank_config = RerankingConfig(
            use_reranking=rerank_config_dict.get("enabled", True),
            rerank_top_k=rerank_config_dict.get("rerank_top_k", 50),
            method=rerank_config_dict.get("method", "hybrid"),
            uncertainty_weight=rerank_config_dict.get("uncertainty_weight", 0.1),
            diversity_weight=rerank_config_dict.get("diversity_weight", 0.05)
        )
        self.reranker = Reranker(rerank_config)

        # Storage
        self.memories: Dict[str, MemoryItem] = {}
        self.embeddings: Optional[np.ndarray] = None
        self.uncertainties: Optional[np.ndarray] = None
        self.is_built = False

    def reset(self):
        """Reset the model state for fresh evaluation (used between seed runs)."""
        self.memories.clear()
        self.embeddings = None
        self.uncertainties = None
        self.is_built = False

    def add_memory(
        self,
        memory_id: str,
        text: str,
        embedding: Optional[np.ndarray] = None,
        metadata: Optional[Dict] = None,
        compute_uncertainty: bool = False
    ):
        """
        Add a memory item.
        
        Args:
            memory_id: Unique identifier
            text: Memory text
            embedding: Optional precomputed embedding. If provided, avoids re-encoding.
            metadata: Optional metadata
            compute_uncertainty: Whether to compute uncertainty immediately
        """
        # Backward compatibility: older callers passed `metadata` as 3rd positional arg.
        # If we get a dict-like object in `embedding`, treat it as metadata.
        if embedding is not None and metadata is None and isinstance(embedding, dict):
            metadata = embedding
            embedding = None

        # Encode text if embedding not provided.
        if embedding is None:
            embedding = self.encoder.encode([text])[0]
        else:
            embedding = np.asarray(embedding, dtype=np.float32)
            if embedding.ndim > 1:
                embedding = embedding.reshape(-1)
        
        # Create memory item
        memory = MemoryItem(
            id=memory_id,
            text=text,
            embedding=embedding,
            metadata=metadata
        )
        
        # Compute uncertainty if requested
        if compute_uncertainty:
            if self.uncertainty_estimator.method == "distance":
                # For distance method, need reference embeddings
                # Use existing embeddings if available, otherwise use single embedding as reference
                if hasattr(self, 'embeddings') and self.embeddings is not None and len(self.embeddings) > 0:
                    reference = self.embeddings
                else:
                    # Use single embedding as reference for itself (will be recomputed during build_index)
                    reference = embedding.reshape(1, -1)
                uncertainty = self.uncertainty_estimator.estimate_uncertainty(
                    embedding.reshape(1, -1),
                    reference_embeddings=reference
                )[0]
                memory.uncertainty = float(uncertainty)
            else:
                uncertainty = self.uncertainty_estimator.estimate_uncertainty(
                    embedding.reshape(1, -1)
                )[0]
                memory.uncertainty = float(uncertainty)
        
        self.memories[memory_id] = memory
        
        # Add to Bloom filter
        if self.bloom_filter is not None:
            self.bloom_filter.add(memory_id)
    
    def add_memories_batch(
        self,
        memories: List[Tuple[str, str, Optional[Dict]]],
        compute_uncertainty: bool = False
    ):
        """
        Add multiple memories in batch.
        
        Args:
            memories: List of (memory_id, text) or (memory_id, text, metadata) tuples
            compute_uncertainty: Whether to compute uncertainty
        """
        # Handle both 2-tuple and 3-tuple formats
        texts = []
        memory_ids = []
        metadatas = []
        
        for mem in memories:
            memory_ids.append(mem[0])
            texts.append(mem[1])
            if len(mem) >= 3:
                metadatas.append(mem[2])
            else:
                metadatas.append(None)
        
        # Batch encode
        embeddings = self.encoder.encode(texts)
        
        # Compute uncertainties if requested
        uncertainties = None
        if compute_uncertainty:
            if self.uncertainty_estimator.method == "distance":
                # For distance method, need reference embeddings
                # Use existing embeddings if available, otherwise use current batch as reference
                if hasattr(self, 'embeddings') and self.embeddings is not None and len(self.embeddings) > 0:
                    # Use all existing embeddings as reference
                    reference = self.embeddings
                else:
                    # Use current batch as reference for itself
                    reference = embeddings
                uncertainties = self.uncertainty_estimator.estimate_uncertainty(
                    embeddings,
                    reference_embeddings=reference
                )
            else:
                uncertainties = self.uncertainty_estimator.estimate_uncertainty(embeddings)
        
        # Add to storage
        for i, mem in enumerate(memories):
            mem_id = mem[0]
            text = mem[1]
            metadata = mem[2] if len(mem) >= 3 else None
            
            memory = MemoryItem(
                id=mem_id,
                text=text,
                embedding=embeddings[i],
                uncertainty=float(uncertainties[i]) if uncertainties is not None else None,
                metadata=metadata
            )
            self.memories[mem_id] = memory
            
            if self.bloom_filter is not None:
                self.bloom_filter.add(mem_id)
    
    def build_index(
        self,
        abstraction_method: str = "clustering",
        fit_uncertainty: bool = True
    ):
        """
        Build the hierarchical index and prepare for retrieval.
        
        Args:
            abstraction_method: Method for hierarchical abstraction
            fit_uncertainty: Whether to fit uncertainty estimator
        """
        if len(self.memories) == 0:
            raise ValueError("No memories to index")
        
        # Collect embeddings and IDs
        memory_ids = list(self.memories.keys())
        embeddings_list = []
        valid_ids = []
        
        # Filter out None embeddings and invalid values
        for mid in memory_ids:
            emb = self.memories[mid].embedding
            if emb is not None:
                emb_array = np.array(emb)
                if not (np.any(np.isnan(emb_array)) or np.any(np.isinf(emb_array))):
                    embeddings_list.append(emb_array)
                    valid_ids.append(mid)
        
        if len(embeddings_list) == 0:
            raise ValueError("No valid embeddings found in memories")
        
        self.embeddings = np.array(embeddings_list)
        
        # Log if some embeddings were filtered
        if len(valid_ids) < len(memory_ids):
            from utils.logger import setup_logger
            logger = setup_logger("memory_model")
            logger.warning(f"⚠️  Filtered out {len(memory_ids) - len(valid_ids)} invalid embeddings")
        
        # Compute uncertainties for all memories
        if self.uncertainty_estimator.method == "distance":
            # For distance method, use all embeddings as reference
            self.uncertainties = self.uncertainty_estimator.estimate_uncertainty(
                self.embeddings,
                reference_embeddings=self.embeddings
            )
        else:
            self.uncertainties = self.uncertainty_estimator.estimate_uncertainty(
                self.embeddings
            )
        
        # Update memory items with uncertainties
        for i, mem_id in enumerate(memory_ids):
            self.memories[mem_id].uncertainty = float(self.uncertainties[i])
        
        # Fit uncertainty estimator if needed
        if fit_uncertainty and hasattr(self.uncertainty_estimator, 'fit_gmm'):
            self.uncertainty_estimator.fit_gmm(self.embeddings)
        
        # Build hierarchical index with error handling
        from utils.logger import setup_logger
        import traceback
        
        logger = setup_logger("memory_model")
        
        try:
            logger.info(f"Building hierarchical index with {len(self.embeddings)} embeddings...")
            logger.info(f"Requested method: {abstraction_method}")
            
            # For large datasets, automatically use sampling instead of clustering
            # Clustering (KMeans) can cause segfaults with large datasets
            if len(self.embeddings) > 10000 and abstraction_method == "clustering":
                logger.warning(f"⚠️  Large dataset ({len(self.embeddings)} embeddings) detected.")
                logger.warning("⚠️  Switching from 'clustering' to 'sampling' to avoid segfault.")
                abstraction_method = "sampling"
            
            # For large datasets, use flat index directly to avoid segfaults
            # Hierarchical index building with FAISS can cause segfaults even with sampling
            if len(self.embeddings) > 10000:
                logger.warning(f"⚠️  Large dataset ({len(self.embeddings)} embeddings) detected.")
                logger.warning("⚠️  Using flat index instead of hierarchical to avoid segfault.")
                logger.warning("⚠️  Flat index is safer and still efficient for retrieval.")
                self._create_flat_index_fallback()
                return
            
            logger.info(f"Using method: {abstraction_method}")
            
            # Try building hierarchical index
            self.hierarchical_index.build(
                embeddings=self.embeddings,
                method=abstraction_method
            )
            logger.info("✅ Hierarchical index built successfully")
            
            # Build LSH index if enabled
            if self.lsh_index is not None:
                try:
                    self.lsh_index.add(self.embeddings)
                    logger.info("✅ LSH index built successfully")
                except Exception as e:
                    logger.warning(f"⚠️  Could not build LSH index: {e}")
            
            # Mark index as built
            self.is_built = True
        except (Exception, SystemExit, KeyboardInterrupt) as e:
            logger.error(f"❌ Error building hierarchical index: {e}")
            logger.error(traceback.format_exc())
            # Fallback to flat index
            logger.warning("⚠️  Falling back to flat index...")
            self._create_flat_index_fallback()
    
    def _create_flat_index_fallback(self):
        """Create a flat index as fallback when hierarchical index fails."""
        from utils.logger import setup_logger
        logger = setup_logger("memory_model")
        logger.warning("Creating flat index as fallback...")
        
        try:
            self.hierarchical_index.n_levels = 1
            self.hierarchical_index.levels = []
            
            # Validate embeddings
            if self.embeddings is None or len(self.embeddings) == 0:
                raise ValueError("No embeddings available for flat index")
            
            # Check for NaN/Inf
            if not np.isfinite(self.embeddings).all():
                logger.warning("⚠️  Filtering NaN/Inf from embeddings...")
                valid_mask = np.isfinite(self.embeddings).all(axis=1)
                self.embeddings = self.embeddings[valid_mask]
                if len(self.embeddings) == 0:
                    raise ValueError("No valid embeddings after filtering NaN/Inf")
            
            # Set original embeddings for search to work
            self.hierarchical_index.original_embeddings = self.embeddings
            self.hierarchical_index.original_size = len(self.embeddings)
            
            # Create single flat level - use batch processing to avoid segfault
            import faiss
            
            # Create index first
            index = faiss.IndexFlatL2(self.embeddings.shape[1])
            
            # Process embeddings in small batches to avoid segfault
            # Normalize and add in batches
            batch_size = 500  # Smaller batches for safety
            n_embeddings = len(self.embeddings)
            
            logger.info(f"  Processing {n_embeddings} embeddings in batches of {batch_size}...")
            
            for i in range(0, n_embeddings, batch_size):
                end_idx = min(i + batch_size, n_embeddings)
                # Get batch
                batch = self.embeddings[i:end_idx].astype('float32', copy=True)
                
                # Normalize batch
                faiss.normalize_L2(batch)
                
                # Add to index
                index.add(batch)
                
                # Progress logging
                if (i // batch_size + 1) % 20 == 0 or end_idx == n_embeddings:
                    logger.info(f"  Processed {end_idx}/{n_embeddings} embeddings ({100*end_idx//n_embeddings}%)...")
            
            from .hierarchical_index import PyramidLevel
            self.hierarchical_index.levels.append(
                PyramidLevel(
                    level=0,
                    embeddings=self.embeddings,
                    indices=list(range(len(self.embeddings))),
                    abstraction_ratio=1.0,
                    index=index
                )
            )
            logger.info("✅ Flat index created successfully")
            
            # Build LSH index (skip if it might cause issues)
            if self.lsh_index is not None:
                try:
                    self.lsh_index.add(self.embeddings)
                except Exception as e:
                    logger.warning(f"⚠️  Could not build LSH index: {e}")
            
            self.is_built = True
        except Exception as e:
            logger.error(f"❌ Failed to create flat index: {e}")
            import traceback
            logger.error(traceback.format_exc())
            raise
    
    def retrieve(
        self,
        query: Union[str, np.ndarray],
        k: int = 10,
        uncertainty_threshold: Optional[float] = None,
        use_uncertainty_adaptive: bool = True,
        retrieval_strategy: str = "hierarchical"
    ) -> List[Tuple[str, float, float]]:
        """
        Retrieve memories for a query.
        
        Args:
            query: Query text or embedding
            k: Number of results to return
            uncertainty_threshold: Filter results by uncertainty threshold
            use_uncertainty_adaptive: Use uncertainty to adapt retrieval
            retrieval_strategy: Strategy ('hierarchical', 'lsh', 'hybrid')
            
        Returns:
            List of (memory_id, similarity_score, uncertainty) tuples
        """
        if not self.is_built:
            raise ValueError("Index must be built before retrieval")
        
        # Encode query if needed
        if isinstance(query, str):
            query_emb = self.encoder.encode([query])[0]
        else:
            query_emb = query
        
        # Estimate query uncertainty
        if self.uncertainty_estimator.method == "distance":
            # For distance method, use all embeddings as reference
            query_uncertainty = self.uncertainty_estimator.estimate_uncertainty(
                query_emb.reshape(1, -1),
                reference_embeddings=self.embeddings
            )[0]
        else:
            query_uncertainty = self.uncertainty_estimator.estimate_uncertainty(
                query_emb.reshape(1, -1)
            )[0]
        
        # Adaptive k based on uncertainty
        if use_uncertainty_adaptive:
            # Higher uncertainty -> retrieve more candidates
            uncertainty_factor = 1.0 + query_uncertainty
            adaptive_k = int(k * uncertainty_factor)
        else:
            adaptive_k = k
        
        # Retrieve using selected strategy
        if retrieval_strategy == "hierarchical":
            distances, indices = self.hierarchical_index.search(
                query_emb,
                k=adaptive_k,
                strategy="coarse_to_fine"
            )
        elif retrieval_strategy == "lsh":
            if self.lsh_index is None:
                raise ValueError("LSH index not initialized")
            distances, indices = self.lsh_index.search(query_emb, k=adaptive_k)
        elif retrieval_strategy == "hybrid":
            # Use both and merge
            h_distances, h_indices = self.hierarchical_index.search(
                query_emb, k=adaptive_k, strategy="coarse_to_fine"
            )
            l_distances, l_indices = self.lsh_index.search(query_emb, k=adaptive_k)
            
            # Merge results
            all_indices = set(h_indices[0].tolist()) | set(l_indices.tolist())
            # Recompute distances for merged set
            candidate_embeddings = self.embeddings[list(all_indices)]
            normalized_candidates = candidate_embeddings / (
                np.linalg.norm(candidate_embeddings, axis=1, keepdims=True) + 1e-8
            )
            normalized_query = query_emb / (np.linalg.norm(query_emb) + 1e-8)
            similarities = np.dot(normalized_candidates, normalized_query)
            distances = 1 - similarities
            
            top_k_idx = np.argsort(distances)[:k]
            indices = np.array([list(all_indices)[i] for i in top_k_idx])
            distances = distances[top_k_idx]
        else:
            raise ValueError(f"Unknown strategy: {retrieval_strategy}")
        
        # Validate search results
        if indices is None or distances is None:
            raise ValueError("Search returned None - index may not be properly built")
        
        # Ensure indices and distances are arrays
        if not isinstance(indices, np.ndarray):
            indices = np.array(indices)
        if not isinstance(distances, np.ndarray):
            distances = np.array(distances)
        
        # Handle empty results
        if len(indices) == 0 or len(distances) == 0:
            return []
        
        # Get memory IDs
        memory_ids = list(self.memories.keys())
        results = []
        
        # Handle different shapes
        if len(indices.shape) > 1:
            indices_flat = indices[0]
        else:
            indices_flat = indices
        
        if len(distances.shape) > 1:
            distances_flat = distances[0]
        else:
            distances_flat = distances
        
        # Collect candidates for reranking
        candidate_ids = []
        candidate_texts = []
        candidate_embeddings_list = []
        candidate_uncertainties = []
        candidate_similarities = []
        
        for idx, dist in zip(indices_flat, distances_flat):
            idx_int = int(idx)
            if 0 <= idx_int < len(memory_ids):
                mem_id = memory_ids[idx_int]
                uncertainty = self.uncertainties[idx_int] if self.uncertainties is not None and idx_int < len(self.uncertainties) else 0.0
                
                # Filter by uncertainty threshold
                if uncertainty_threshold is not None and uncertainty > uncertainty_threshold:
                    continue
                
                candidate_ids.append(mem_id)
                candidate_texts.append(self.memories[mem_id].text)
                candidate_embeddings_list.append(self.embeddings[idx_int])
                candidate_uncertainties.append(uncertainty)
                candidate_similarities.append(float(1 - dist))  # Convert distance to similarity
        
        # Apply reranking if enabled and we have candidates
        if self.reranker.config.use_reranking and len(candidate_ids) > k:
            candidate_embeddings = np.array(candidate_embeddings_list)
            candidate_uncertainties_arr = np.array(candidate_uncertainties)
            
            reranked_ids, reranked_similarities, reranked_uncertainties = self.reranker.rerank(
                query_emb,
                candidate_embeddings,
                candidate_ids,
                candidate_texts,
                candidate_uncertainties_arr,
                k=k
            )
            results = list(zip(reranked_ids, reranked_similarities, reranked_uncertainties))
        else:
            # No reranking, use original order
            results = list(zip(candidate_ids, candidate_similarities, candidate_uncertainties))
            # Sort by similarity (descending)
            results.sort(key=lambda x: x[1], reverse=True)
        
        return results[:k]
    
    def get_memory(self, memory_id: str) -> Optional[MemoryItem]:
        """Get a memory item by ID."""
        return self.memories.get(memory_id)
    
    def has_memory(self, memory_id: str) -> bool:
        """Check if memory exists (using Bloom filter if available)."""
        if self.bloom_filter is not None:
            return self.bloom_filter.contains(memory_id)
        return memory_id in self.memories
    
    def get_statistics(self) -> Dict:
        """Get statistics about the memory system."""
        stats = {
            "n_memories": len(self.memories),
            "is_built": self.is_built,
            "embedding_dim": self.encoder.get_embedding_dim(),
            "n_pyramid_levels": len(self.hierarchical_index.levels) if self.is_built else 0,
            "has_lsh": self.lsh_index is not None,
            "has_bloom": self.bloom_filter is not None,
        }
        
        if self.uncertainties is not None:
            stats["uncertainty_mean"] = float(np.mean(self.uncertainties))
            stats["uncertainty_std"] = float(np.std(self.uncertainties))
        
        if self.bloom_filter is not None:
            stats["bloom_false_positive_rate"] = self.bloom_filter.get_false_positive_rate()
        
        return stats
    
    def save(self, save_dir: Union[str, Path]) -> None:
        """
        Save the model state to disk.
        
        Args:
            save_dir: Directory to save model files
        """
        import pickle
        import json
        from pathlib import Path
        
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Save memories (text and metadata only, embeddings saved separately)
        memories_data = {
            mem_id: {
                "text": mem.text,
                "uncertainty": mem.uncertainty,
                "metadata": mem.metadata
            }
            for mem_id, mem in self.memories.items()
        }
        
        with open(save_dir / "memories.json", "w") as f:
            json.dump(memories_data, f, indent=2, default=str)
        
        # Save embeddings and uncertainties as numpy arrays
        # If self.embeddings is None, collect from memory items
        if self.embeddings is not None:
            embeddings_to_save = self.embeddings
        else:
            # Collect embeddings from memory items
            memory_ids = list(self.memories.keys())
            embeddings_list = []
            for mem_id in memory_ids:
                emb = self.memories[mem_id].embedding
                if emb is not None:
                    embeddings_list.append(emb)
                else:
                    raise ValueError(f"Memory {mem_id} has no embedding - cannot save")
            
            if len(embeddings_list) > 0:
                embeddings_to_save = np.array(embeddings_list)
            else:
                raise ValueError("No embeddings found to save")
        
        np.save(save_dir / "embeddings.npy", embeddings_to_save)
        
        if self.uncertainties is not None:
            np.save(save_dir / "uncertainties.npy", self.uncertainties)
        
        # Save model configuration
        config = {
            "embedding_model": self.encoder.model_name,
            "n_pyramid_levels": len(self.hierarchical_index.levels) if self.is_built else 0,
            "use_lsh": self.lsh_index is not None,
            "use_bloom": self.bloom_filter is not None,
            "uncertainty_method": self.uncertainty_estimator.method,
            "is_built": self.is_built,
            "n_memories": len(self.memories)
        }
        
        with open(save_dir / "config.json", "w") as f:
            json.dump(config, f, indent=2, default=str)
        
        # Save hierarchical index (FAISS indices)
        if self.is_built and self.hierarchical_index.levels:
            import faiss
            index_dir = save_dir / "hierarchical_index"
            index_dir.mkdir(exist_ok=True)
            
            for i, level in enumerate(self.hierarchical_index.levels):
                faiss.write_index(level.index, str(index_dir / f"level_{i}.index"))
                np.save(index_dir / f"level_{i}_indices.npy", level.indices)
        
        # Save LSH index
        if self.lsh_index is not None:
            with open(save_dir / "lsh_index.pkl", "wb") as f:
                pickle.dump(self.lsh_index, f)
        
        # Save Bloom filter
        if self.bloom_filter is not None:
            with open(save_dir / "bloom_filter.pkl", "wb") as f:
                pickle.dump(self.bloom_filter, f)
        
        # Save uncertainty estimator state
        with open(save_dir / "uncertainty_estimator.pkl", "wb") as f:
            pickle.dump(self.uncertainty_estimator, f)
    
    @classmethod
    def load(cls, save_dir: Union[str, Path], config: Optional[Dict] = None) -> "HierarchicalUncertaintyMemoryModel":
        """
        Load a saved model from disk.
        
        Args:
            save_dir: Directory containing saved model files
            config: Optional config dict (if not provided, loaded from save_dir/config.json)
            
        Returns:
            Loaded model instance
        """
        import pickle
        import json
        from pathlib import Path
        
        save_dir = Path(save_dir)
        
        # Load configuration
        if config is None:
            with open(save_dir / "config.json", "r") as f:
                config_data = json.load(f)
        else:
            config_data = config
        
        # Initialize model
        model = cls(
            embedding_model=config_data.get("embedding_model", "BAAI/bge-large-en-v1.5"),
            n_pyramid_levels=config_data.get("n_pyramid_levels", 4),
            use_lsh=config_data.get("use_lsh", True),
            use_bloom=config_data.get("use_bloom", True),
            uncertainty_method=config_data.get("uncertainty_method", "ensemble"),
            config=config
        )
        
        # Load memories
        memories_file = save_dir / "memories.json"
        if not memories_file.exists():
            raise FileNotFoundError(f"Memories file not found: {memories_file}")
        
        with open(memories_file, "r") as f:
            memories_data = json.load(f)
        
        # Load embeddings and uncertainties
        embeddings_path = save_dir / "embeddings.npy"
        uncertainties_path = save_dir / "uncertainties.npy"
        
        if embeddings_path.exists():
            model.embeddings = np.load(embeddings_path)
        else:
            # Embeddings file missing - regenerate from saved memories
            from utils.logger import setup_logger
            logger = setup_logger("memory_model")
            print("⚠️  Embeddings file not found: {}".format(embeddings_path))
            print("⚠️  Regenerating embeddings from saved memories...")
            logger.warning(f"⚠️  Embeddings file not found: {embeddings_path}")
            logger.warning("⚠️  Regenerating embeddings from saved memories...")
            
            # Reconstruct memory items first (without embeddings)
            memory_ids = list(memories_data.keys())
            print(f"📊 Found {len(memory_ids)} saved memories to regenerate embeddings for...")
            logger.info(f"📊 Found {len(memory_ids)} saved memories to regenerate embeddings for...")
            
            for mem_id in memory_ids:
                mem_data = memories_data[mem_id]
                model.memories[mem_id] = MemoryItem(
                    id=mem_id,
                    text=mem_data["text"],
                    embedding=None,  # Will be generated
                    uncertainty=mem_data.get("uncertainty"),
                    metadata=mem_data.get("metadata")
                )
            
            # Generate embeddings for all memories
            texts = [model.memories[mid].text for mid in memory_ids]
            print(f"🔄 Encoding {len(texts)} texts to regenerate embeddings...")
            logger.info(f"🔄 Encoding {len(texts)} texts to regenerate embeddings...")
            
            embeddings_list = []
            batch_size = 32
            total_batches = (len(texts) + batch_size - 1) // batch_size
            
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i+batch_size]
                batch_embeddings = model.encoder.encode(batch_texts)
                embeddings_list.extend(batch_embeddings)
                
                batch_num = (i // batch_size + 1)
                if batch_num % 10 == 0 or batch_num == total_batches:
                    progress = min(i+batch_size, len(texts))
                    print(f"  Encoded {progress}/{len(texts)} texts ({batch_num}/{total_batches} batches)...")
                    logger.info(f"  Encoded {progress}/{len(texts)} texts ({batch_num}/{total_batches} batches)...")
            
            model.embeddings = np.array(embeddings_list)
            
            # Save regenerated embeddings for future use
            print(f"💾 Saving regenerated embeddings to {embeddings_path}...")
            logger.info(f"💾 Saving regenerated embeddings to {embeddings_path}...")
            np.save(embeddings_path, model.embeddings)
            print("✅ Embeddings regenerated and saved")
            logger.info("✅ Embeddings regenerated and saved")
        
        if uncertainties_path.exists():
            model.uncertainties = np.load(uncertainties_path)
        
        # Reconstruct memory items with embeddings (if not already done)
        if len(model.memories) == 0:
            memory_ids = list(memories_data.keys())
            if len(memory_ids) != len(model.embeddings):
                raise ValueError(f"Mismatch: {len(memory_ids)} memories but {len(model.embeddings)} embeddings")
            
            for i, mem_id in enumerate(memory_ids):
                mem_data = memories_data[mem_id]
                embedding = model.embeddings[i] if model.embeddings is not None and i < len(model.embeddings) else None
                uncertainty = model.uncertainties[i] if model.uncertainties is not None and i < len(model.uncertainties) else None
                
                model.memories[mem_id] = MemoryItem(
                    id=mem_id,
                    text=mem_data["text"],
                    embedding=embedding,
                    uncertainty=uncertainty or mem_data.get("uncertainty"),
                    metadata=mem_data.get("metadata")
                )
        else:
            # Update existing memories with embeddings
            memory_ids = list(model.memories.keys())
            if len(memory_ids) != len(model.embeddings):
                raise ValueError(f"Mismatch: {len(memory_ids)} memories but {len(model.embeddings)} embeddings")
            
            for i, mem_id in enumerate(memory_ids):
                if model.memories[mem_id].embedding is None:
                    model.memories[mem_id].embedding = model.embeddings[i]
        
        # Log successful load
        import logging
        logger = logging.getLogger("memory_model")
        logger.info(f"✅ Loaded {len(model.memories)} memories from {save_dir}")
        
        # Load hierarchical index
        if config_data.get("is_built", False):
            import faiss
            index_dir = save_dir / "hierarchical_index"
            if index_dir.exists():
                try:
                    model.hierarchical_index.levels = []
                    level_files = sorted(index_dir.glob("level_*.index"))
                    if len(level_files) > 0:
                        for level_file in level_files:
                            try:
                                level_idx = int(level_file.stem.split("_")[1])
                                index = faiss.read_index(str(level_file))
                                indices_file = index_dir / f"level_{level_idx}_indices.npy"
                                if indices_file.exists():
                                    indices = np.load(indices_file)
                                    from .hierarchical_index import PyramidLevel
                                    # Convert indices to list if needed
                                    if isinstance(indices, np.ndarray):
                                        indices_list = indices.tolist()
                                    elif isinstance(indices, list):
                                        indices_list = indices
                                    else:
                                        indices_list = list(indices)
                                    
                                    level = PyramidLevel(
                                        level=level_idx,
                                        embeddings=None,  # Not needed for search
                                        indices=indices_list,
                                        abstraction_ratio=1.0,
                                        index=index
                                    )
                                    model.hierarchical_index.levels.append(level)
                            except Exception as e:
                                logger.warning(f"⚠️  Failed to load level {level_file}: {e}")
                                # Continue loading other levels
                        
                        model.hierarchical_index.n_levels = len(model.hierarchical_index.levels)
                        if model.embeddings is not None:
                            model.hierarchical_index.original_embeddings = model.embeddings
                            model.hierarchical_index.original_size = len(model.embeddings)
                        
                        if len(model.hierarchical_index.levels) > 0:
                            logger.info(f"✅ Loaded {len(model.hierarchical_index.levels)} index levels")
                        else:
                            logger.warning("⚠️  No index levels loaded, will need to rebuild")
                            model.is_built = False
                    else:
                        logger.warning("⚠️  No index files found, will need to rebuild")
                        model.is_built = False
                except Exception as e:
                    logger.warning(f"⚠️  Failed to load hierarchical index: {e}")
                    import traceback
                    logger.warning(traceback.format_exc())
                    model.is_built = False
            else:
                logger.warning("⚠️  Index directory not found, will need to rebuild")
                model.is_built = False
        
        # Load LSH index
        lsh_path = save_dir / "lsh_index.pkl"
        if lsh_path.exists():
            with open(lsh_path, "rb") as f:
                model.lsh_index = pickle.load(f)
        
        # Load Bloom filter
        bloom_path = save_dir / "bloom_filter.pkl"
        if bloom_path.exists():
            with open(bloom_path, "rb") as f:
                model.bloom_filter = pickle.load(f)
        
        # Load uncertainty estimator
        estimator_path = save_dir / "uncertainty_estimator.pkl"
        if estimator_path.exists():
            with open(estimator_path, "rb") as f:
                model.uncertainty_estimator = pickle.load(f)
        
        model.is_built = config_data.get("is_built", False)
        
        return model
