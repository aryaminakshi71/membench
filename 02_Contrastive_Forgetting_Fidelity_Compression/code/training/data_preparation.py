"""
Step 1: Data Preparation
Creates labeled training data with importance annotations using:
- Access frequency patterns
- Recency information
- Semantic similarity clustering
- User feedback or relevance judgments
"""

import numpy as np
import torch
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path
import json
from collections import defaultdict
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
import time


@dataclass
class TrainingSample:
    """Training sample with importance label."""
    memory_id: str
    embedding: np.ndarray
    text: str
    importance_label: float  # 0.0 (forgettable) to 1.0 (important)
    features: Dict  # Access frequency, recency, etc.


class ImportanceDataPreparator:
    """Prepares training data with importance labels."""
    
    def __init__(
        self,
        access_frequency_weight: float = 0.4,
        recency_weight: float = 0.3,
        uniqueness_weight: float = 0.3,
        min_importance: float = 0.0,
        max_importance: float = 1.0
    ):
        self.access_frequency_weight = access_frequency_weight
        self.recency_weight = recency_weight
        self.uniqueness_weight = uniqueness_weight
        self.min_importance = min_importance
        self.max_importance = max_importance
    
    def compute_access_frequency_score(
        self,
        access_counts: Dict[str, int],
        memory_id: str
    ) -> float:
        """Compute importance based on access frequency."""
        if not access_counts:
            return 0.5  # Neutral if no access data
        
        count = access_counts.get(memory_id, 0)
        max_count = max(access_counts.values()) if access_counts.values() else 1
        
        # Normalize to [0, 1]
        return min(count / max_count, 1.0) if max_count > 0 else 0.0
    
    def compute_recency_score(
        self,
        last_accessed: Dict[str, float],
        memory_id: str,
        current_time: Optional[float] = None
    ) -> float:
        """Compute importance based on recency (more recent = more important)."""
        if not last_accessed or memory_id not in last_accessed:
            return 0.5  # Neutral if no recency data
        
        if current_time is None:
            current_time = time.time()
        
        last_time = last_accessed[memory_id]
        time_diff = current_time - last_time
        
        # Decay function: more recent = higher score
        # Using exponential decay with half-life of 7 days
        half_life_seconds = 7 * 24 * 3600
        decay_factor = np.exp(-time_diff / half_life_seconds)
        
        return float(decay_factor)
    
    def compute_uniqueness_score(
        self,
        embeddings: np.ndarray,
        memory_id: str,
        memory_to_index: Dict[str, int],
        similarity_threshold: float = 0.8
    ) -> float:
        """Compute importance based on semantic uniqueness (less similar = more important)."""
        if memory_id not in memory_to_index:
            return 0.5
        
        idx = memory_to_index[memory_id]
        memory_emb = embeddings[idx:idx+1]
        
        # Compute similarity to all other memories
        similarities = cosine_similarity(memory_emb, embeddings)[0]
        
        # Count how many memories are very similar (redundant)
        similar_count = np.sum(similarities > similarity_threshold) - 1  # -1 to exclude self
        
        # More unique (fewer similar memories) = higher importance
        # Normalize: 0 similar = 1.0, many similar = 0.0
        max_similar = len(embeddings) - 1
        uniqueness = 1.0 - (similar_count / max_similar) if max_similar > 0 else 1.0
        
        return float(max(0.0, min(1.0, uniqueness)))
    
    def create_importance_labels(
        self,
        memories: Dict[str, Dict],
        embeddings: np.ndarray,
        memory_to_index: Dict[str, int],
        access_counts: Optional[Dict[str, int]] = None,
        last_accessed: Optional[Dict[str, float]] = None,
        current_time: Optional[float] = None
    ) -> Dict[str, float]:
        """Create importance labels for all memories."""
        if access_counts is None:
            access_counts = {}
        if last_accessed is None:
            last_accessed = {}
        if current_time is None:
            current_time = time.time()
        
        importance_scores = {}
        
        for memory_id in memories.keys():
            # Compute individual scores
            freq_score = self.compute_access_frequency_score(access_counts, memory_id)
            recency_score = self.compute_recency_score(last_accessed, memory_id, current_time)
            uniqueness_score = self.compute_uniqueness_score(
                embeddings, memory_id, memory_to_index
            )
            
            # Weighted combination
            importance = (
                self.access_frequency_weight * freq_score +
                self.recency_weight * recency_score +
                self.uniqueness_weight * uniqueness_score
            )
            
            # Normalize to [min_importance, max_importance]
            importance = self.min_importance + importance * (self.max_importance - self.min_importance)
            
            importance_scores[memory_id] = importance
        
        return importance_scores
    
    def prepare_training_data(
        self,
        memories: Dict[str, Dict],
        embeddings: np.ndarray,
        memory_to_index: Dict[str, int],
        access_counts: Optional[Dict[str, int]] = None,
        last_accessed: Optional[Dict[str, float]] = None,
        important_threshold: float = 0.7,
        forgettable_threshold: float = 0.3
    ) -> Tuple[List[TrainingSample], Dict]:
        """Prepare training samples with labels."""
        # Create importance labels
        importance_scores = self.create_importance_labels(
            memories, embeddings, memory_to_index, access_counts, last_accessed
        )
        
        # Create training samples
        training_samples = []
        stats = {
            "total": 0,
            "important": 0,
            "forgettable": 0,
            "neutral": 0
        }
        
        for memory_id, mem_data in memories.items():
            if memory_id not in memory_to_index:
                continue
            
            idx = memory_to_index[memory_id]
            embedding = embeddings[idx]
            importance_label = importance_scores[memory_id]
            
            # Categorize
            if importance_label >= important_threshold:
                category = "important"
                stats["important"] += 1
            elif importance_label <= forgettable_threshold:
                category = "forgettable"
                stats["forgettable"] += 1
            else:
                category = "neutral"
                stats["neutral"] += 1
            
            stats["total"] += 1
            
            # Create features
            features = {
                "access_frequency": access_counts.get(memory_id, 0),
                "recency": last_accessed.get(memory_id, 0),
                "uniqueness": self.compute_uniqueness_score(
                    embeddings, memory_id, memory_to_index
                )
            }
            
            sample = TrainingSample(
                memory_id=memory_id,
                embedding=embedding,
                text=mem_data.get("text", ""),
                importance_label=importance_label,
                features=features
            )
            training_samples.append(sample)
        
        return training_samples, stats
    
    def save_training_data(
        self,
        training_samples: List[TrainingSample],
        output_path: Path,
        stats: Optional[Dict] = None
    ):
        """Save training data to disk."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        data = {
            "samples": [
                {
                    "memory_id": sample.memory_id,
                    "embedding": sample.embedding.tolist(),
                    "text": sample.text,
                    "importance_label": sample.importance_label,
                    "features": sample.features
                }
                for sample in training_samples
            ],
            "stats": stats or {}
        }
        
        with open(output_path, "w") as f:
            json.dump(data, f, indent=2)
        
        print(f"✅ Saved {len(training_samples)} training samples to {output_path}")
        if stats:
            print(f"   Important: {stats['important']}, Forgettable: {stats['forgettable']}, Neutral: {stats['neutral']}")


def simulate_access_patterns(
    memories: Dict[str, Dict],
    num_accesses: int = 1000,
    popular_memory_ratio: float = 0.2
) -> Tuple[Dict[str, int], Dict[str, float]]:
    """Simulate access patterns for training data preparation."""
    memory_ids = list(memories.keys())
    num_popular = int(len(memory_ids) * popular_memory_ratio)
    
    # Select popular memories (will be accessed more frequently)
    popular_memories = np.random.choice(memory_ids, size=num_popular, replace=False)
    
    access_counts = defaultdict(int)
    last_accessed = {}
    current_time = time.time()
    
    # Simulate accesses
    for _ in range(num_accesses):
        # Popular memories are accessed 3x more often
        if np.random.random() < 0.6 and len(popular_memories) > 0:
            memory_id = np.random.choice(popular_memories)
        else:
            memory_id = np.random.choice(memory_ids)
        
        access_counts[memory_id] += 1
        # Update last accessed time (with some randomness)
        last_accessed[memory_id] = current_time - np.random.exponential(scale=86400)  # Exponential decay
    
    return dict(access_counts), last_accessed
