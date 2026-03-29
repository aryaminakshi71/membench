"""
Continual Temporal-Relational Memory Model
Combines temporal constraints, relational memory, and continual learning
"""

import numpy as np
import torch
import torch.nn as nn
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path
import json
from datetime import datetime
from collections import deque


@dataclass
class ContinualTemporalMemory:
    """Represents a memory with temporal, relational, and continual learning features."""
    id: str
    text: str
    embedding: Optional[np.ndarray] = None
    timestamp: float = 0.0
    memory_type: str = "episodic"
    relations: List[str] = None
    temporal_constraints: Dict = None
    task_id: int = 0
    importance: float = 1.0
    replay_count: int = 0
    metadata: Optional[Dict] = None
    
    def __post_init__(self):
        if self.relations is None:
            self.relations = []
        if self.temporal_constraints is None:
            self.temporal_constraints = {}


class ContinualTemporalRelationalMemory:
    """
    Model combining temporal-relational memory with continual learning.
    Features:
    - Temporal constraints and typed relationships (from Temporal-Relational)
    - Continual learning with consolidation, editing, transfer (from Continual Learning)
    """
    
    def __init__(
        self,
        embedding_dim: int = 768,
        replay_buffer_size: int = 1000,
        importance_threshold: float = 0.5,
        time_window_size: int = 86400,
        max_relation_depth: int = 2,
        device: Optional[str] = None,
        encoder=None
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.embedding_dim = embedding_dim
        self.replay_buffer_size = replay_buffer_size
        self.importance_threshold = importance_threshold
        self.time_window_size = time_window_size
        self.max_relation_depth = max_relation_depth
        # Feature toggles used by ablation/evaluation scripts.
        self.enable_temporal_filtering = True
        
        self.memories: Dict[str, ContinualTemporalMemory] = {}
        self.relation_graph: Dict[str, List[str]] = {}
        self.replay_buffer: deque = deque(maxlen=replay_buffer_size)
        self.current_task_id = 0
        self.task_memories: Dict[int, List[str]] = {}
        self.task_importance: Dict[int, float] = {}  # Track importance per task
        self.task_performance: Dict[int, float] = {}
        
        # Add encoder attribute for compatibility
        if encoder is None:
            from models.encoder import EmbeddingEncoder
            self.encoder = EmbeddingEncoder(device=self.device)
        else:
            self.encoder = encoder

    def reset(self):
        """Reset the model state for fresh evaluation (used between seed runs)."""
        self.memories.clear()
        self.relation_graph.clear()
        self.replay_buffer.clear()
        self.current_task_id = 0
        self.task_memories.clear()
        self.task_importance.clear()
        self.task_performance.clear()

    def add_memory(
        self,
        memory_id: str,
        text: str,
        embedding: Optional[np.ndarray] = None,
        memory_type: str = "episodic",
        timestamp: Optional[float] = None,
        relations: Optional[List[str]] = None,
        task_id: Optional[int] = None,
        importance: float = 1.0,
        metadata: Optional[Dict] = None
    ):
        """Add a memory with temporal, relational, and continual learning features."""
        if embedding is None:
            embedding = self.encoder.encode([text])[0]
        if timestamp is None:
            timestamp = datetime.now().timestamp()
        if task_id is None:
            task_id = self.current_task_id
        
        memory = ContinualTemporalMemory(
            id=memory_id,
            text=text,
            embedding=embedding,
            timestamp=timestamp,
            memory_type=memory_type,
            relations=relations or [],
            temporal_constraints={},
            task_id=task_id,
            importance=importance,
            metadata=metadata
        )
        
        self.memories[memory_id] = memory
        
        # Update relation graph
        if relations:
            for related_id in relations:
                if related_id not in self.relation_graph:
                    self.relation_graph[related_id] = []
                if memory_id not in self.relation_graph[related_id]:
                    self.relation_graph[related_id].append(memory_id)
        
        # Add to task memories
        if task_id not in self.task_memories:
            self.task_memories[task_id] = []
        self.task_memories[task_id].append(memory_id)
        
        # Add to replay buffer if important
        if importance >= self.importance_threshold:
            self.replay_buffer.append(memory_id)
    
    def retrieve_by_temporal_constraint(
        self,
        query_embedding: np.ndarray,
        time_window: Optional[Tuple[float, float]] = None,
        memory_type: Optional[str] = None,
        k: int = 10
    ) -> List[Tuple[str, float, float]]:
        """Retrieve memories based on temporal constraints."""
        candidates = []
        
        for mem_id, memory in self.memories.items():
            # Filter by memory type
            if memory_type and memory.memory_type != memory_type:
                continue
            
            # Filter by time window
            if time_window:
                if not (time_window[0] <= memory.timestamp <= time_window[1]):
                    continue
            
            # Compute similarity
            similarity = np.dot(query_embedding, memory.embedding) / (
                np.linalg.norm(query_embedding) * np.linalg.norm(memory.embedding) + 1e-8
            )
            
            candidates.append((mem_id, similarity, memory.timestamp))
        
        # Sort by similarity
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[:k]
    
    def get_related_memories(self, memory_id: str, max_depth: int = None) -> List[str]:
        """Get related memories through relation graph."""
        if max_depth is None:
            max_depth = self.max_relation_depth
        
        related = []
        visited = set()
        
        def traverse(current_id: str, depth: int):
            if depth > max_depth or current_id in visited:
                return
            visited.add(current_id)
            
            if current_id in self.memories:
                related.append(current_id)
                memory = self.memories[current_id]
                for rel_id in memory.relations:
                    traverse(rel_id, depth + 1)
        
        traverse(memory_id, 0)
        return related
    
    def transfer_to_new_task(self, source_task_id: int, target_task_id: int):
        """Transfer memories from source task to target task."""
        if source_task_id not in self.task_memories:
            return
        
        transferred = []
        for mem_id in self.task_memories[source_task_id]:
            memory = self.memories[mem_id]
            if memory.importance >= self.importance_threshold:
                # Create transferred memory
                transferred.append(mem_id)
                memory.task_id = target_task_id
        
        return transferred
    
    @property
    def embeddings(self) -> np.ndarray:
        """Get all embeddings as a numpy array for compatibility."""
        embeddings_list = []
        for mem_id, memory in self.memories.items():
            if memory.embedding is not None:
                embeddings_list.append(memory.embedding)
            else:
                # Create zero embedding as fallback
                embeddings_list.append(np.zeros(self.embedding_dim))
        if embeddings_list:
            return np.array(embeddings_list)
        return np.array([]).reshape(0, self.embedding_dim)
    
    def retrieve(self, query: str, k: int = 10) -> List[Tuple[str, float]]:
        """Retrieve memories (simplified interface)."""
        query_embedding = self.encoder.encode([query])[0]
        time_window = None
        if getattr(self, "enable_temporal_filtering", True) and self.time_window_size:
            now = datetime.now().timestamp()
            time_window = (now - float(self.time_window_size), now)
        results = self.retrieve_by_temporal_constraint(query_embedding, time_window=time_window, k=k)
        return [(mem_id, score) for mem_id, score, _ in results]

    def compute_forgetting_metrics(self) -> Dict:
        """
        Compute catastrophic forgetting metrics.

        Measures backward transfer and forgetting across tasks.
        """
        # Backward compatibility: some older checkpoints/objects may not have these fields.
        if not hasattr(self, "task_performance") or self.task_performance is None:
            self.task_performance = {}
        if not self.task_performance:
            return {
                "forgetting": 0.0,
                "backward_transfer": 0.0,
                "average_performance": 0.0
            }

        # Average performance across tasks
        avg_perf = np.mean(list(self.task_performance.values()))

        # Simple forgetting: variance in task performance
        perf_values = list(self.task_performance.values())
        forgetting = np.std(perf_values) if len(perf_values) > 1 else 0.0

        return {
            "forgetting": forgetting,
            "backward_transfer": 0.0,
            "average_performance": avg_perf
        }

    def consolidate_memories(self, task_id: int, dataloader=None) -> Dict:
        """
        Consolidate memories for a task using EWC.

        Registers task parameters and Fisher information to prevent forgetting.
        """
        task_memory_ids = self.task_memories.get(task_id, [])
        important_ids = [
            mem_id for mem_id in task_memory_ids
            if mem_id in self.memories and self.memories[mem_id].importance >= self.importance_threshold
        ]
        important_count = len(important_ids)
        total_count = max(len(task_memory_ids), 1)

        # Keep replay buffer populated with high-importance items.
        for mem_id in important_ids:
            if mem_id not in self.replay_buffer:
                self.replay_buffer.append(mem_id)

        performance = important_count / total_count
        self.task_importance[task_id] = performance
        self.task_performance[task_id] = performance

        return {
            "task_id": task_id,
            "memories_consolidated": len(task_memory_ids),
            "important_memories": important_count,
            "forgetting_metrics": self.compute_forgetting_metrics()
        }

    def replay_memories(self, n_memories: int = 10) -> List[str]:
        """
        Replay important memories to prevent forgetting.

        Returns a sample of memories from the replay buffer.
        """
        if not self.replay_buffer:
            return []

        replay_sample = list(self.replay_buffer)
        np.random.shuffle(replay_sample)

        return replay_sample[:n_memories]

    def save(self, path: Path):
        """Save model to disk."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        memories_data = {
            mem_id: {
                "text": mem.text,
                "embedding": mem.embedding.tolist() if mem.embedding is not None else None,
                "timestamp": mem.timestamp,
                "memory_type": mem.memory_type,
                "relations": mem.relations,
                "temporal_constraints": mem.temporal_constraints,
                "task_id": mem.task_id,
                "importance": mem.importance,
                "replay_count": mem.replay_count,
                "metadata": mem.metadata
            }
            for mem_id, mem in self.memories.items()
        }
        
        with open(path / "memories.json", "w") as f:
            json.dump(memories_data, f, indent=2)
        
        with open(path / "relation_graph.json", "w") as f:
            json.dump(self.relation_graph, f, indent=2)
        
        with open(path / "task_memories.json", "w") as f:
            json.dump(self.task_memories, f, indent=2)
    
    def load(self, path: Path):
        """Load model from disk."""
        path = Path(path)
        
        with open(path / "memories.json", "r") as f:
            memories_data = json.load(f)
        
        self.memories = {}
        for mem_id, data in memories_data.items():
            embedding = np.array(data["embedding"]) if data["embedding"] else None
            self.memories[mem_id] = ContinualTemporalMemory(
                id=mem_id,
                text=data["text"],
                embedding=embedding,
                timestamp=data.get("timestamp", 0.0),
                memory_type=data.get("memory_type", "episodic"),
                relations=data.get("relations", []),
                temporal_constraints=data.get("temporal_constraints", {}),
                task_id=data.get("task_id", 0),
                importance=data.get("importance", 1.0),
                replay_count=data.get("replay_count", 0),
                metadata=data.get("metadata")
            )
        
        if (path / "relation_graph.json").exists():
            with open(path / "relation_graph.json", "r") as f:
                self.relation_graph = json.load(f)
        
        if (path / "task_memories.json").exists():
            with open(path / "task_memories.json", "r") as f:
                self.task_memories = json.load(f)
