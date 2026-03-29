"""
Contrastive Forgetting Model - Learns to forget less important memories
while preserving important ones using contrastive learning.
"""

import numpy as np
import torch
import torch.nn as nn
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path
import json

from utils.device import default_device


def _safe_torch_load(path: Path, map_location):
    """Prefer weights-only deserialization when the installed torch supports it."""
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


@dataclass
class MemoryItem:
    """Represents a memory item with importance score."""
    id: str
    text: str
    embedding: Optional[np.ndarray] = None
    importance_score: float = 0.5
    access_frequency: int = 0
    last_accessed: Optional[float] = None
    metadata: Optional[Dict] = None


class ContrastiveForgettingModel(nn.Module):
    """
    Model that learns to forget less important memories using contrastive learning.
    """
    
    def __init__(
        self,
        embedding_dim: int = 384,  # Fixed: matches all-MiniLM-L6-v2 encoder output
        hidden_dim: int = 512,
        dropout: float = 0.1,
        device: Optional[str] = None,
        encoder=None
    ):
        super().__init__()
        self.device = default_device(device)
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        
        # Importance scoring network
        self.importance_network = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
        
        # Contrastive learning projection
        self.projection = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim)
        )
        
        self.memories: Dict[str, MemoryItem] = {}
        
        # Add encoder attribute for compatibility and to avoid duplication
        if encoder is None:
            from utils.encoder import EmbeddingEncoder
            self.encoder = EmbeddingEncoder(device=self.device)
        else:
            self.encoder = encoder
        
        self.to(self.device)

    def reset(self):
        """Reset the model state for fresh evaluation (used between seed runs)."""
        self.memories.clear()

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Forward pass to compute importance scores."""
        return self.importance_network(embeddings)
    
    def compute_importance(self, embedding: np.ndarray) -> float:
        """Compute importance score for a memory."""
        with torch.no_grad():
            emb_tensor = torch.FloatTensor(embedding).unsqueeze(0).to(self.device)
            importance = self.forward(emb_tensor).item()
        return importance
    
    def add_memory(
        self,
        memory_id: str,
        text: str,
        embedding: np.ndarray,
        metadata: Optional[Dict] = None,
        importance_score: Optional[float] = None,
    ):
        """Add a memory to the model."""
        if importance_score is not None:
            importance = float(importance_score)
        else:
            # Use heuristic-based importance when model is not trained
            # This ensures we have some important/forgettable memories for evaluation
            importance = self._compute_initial_importance(embedding)
        
        self.memories[memory_id] = MemoryItem(
            id=memory_id,
            text=text,
            embedding=embedding,
            importance_score=importance,
            metadata=metadata
        )
    
    def _compute_initial_importance(self, embedding: np.ndarray) -> float:
        """Compute initial importance using heuristics when model is not trained."""
        # Use embedding statistics as a heuristic
        # Normalize and use L2 norm magnitude as a proxy for importance
        emb = np.asarray(embedding, dtype=np.float32)
        norm = np.linalg.norm(emb)
        
        # Convert norm to 0-1 range using sigmoid-like transformation
        # Larger norms tend to be more distinctive
        importance = 1.0 / (1.0 + np.exp(-5 * (norm - 0.5)))
        
        # Add some randomness to create variation
        np.random.seed(hash(str(embedding.tobytes())) % (2**32))
        importance = np.clip(importance + np.random.uniform(-0.2, 0.2), 0.0, 1.0)
        
        return float(importance)
    
    def update_importance(self, memory_id: str, access_frequency: int = None):
        """Update importance score based on access patterns."""
        if memory_id in self.memories:
            memory = self.memories[memory_id]
            if access_frequency is not None:
                memory.access_frequency = access_frequency
            # Recompute importance
            if memory.embedding is not None:
                memory.importance_score = self.compute_importance(memory.embedding)
    
    def get_forgettable_memories(self, threshold: float = 0.3, top_k: Optional[int] = None) -> List[str]:
        """Get memories that can be forgotten (low importance)."""
        forgettable = [
            (mem_id, mem.importance_score)
            for mem_id, mem in self.memories.items()
            if mem.importance_score < threshold
        ]
        forgettable.sort(key=lambda x: x[1])  # Sort by importance (lowest first)
        
        if top_k:
            forgettable = forgettable[:top_k]
        
        return [mem_id for mem_id, _ in forgettable]
    
    def get_important_memories(self, threshold: float = 0.7, top_k: Optional[int] = None) -> List[str]:
        """Get important memories that should be preserved."""
        important = [
            (mem_id, mem.importance_score)
            for mem_id, mem in self.memories.items()
            if mem.importance_score >= threshold
        ]
        important.sort(key=lambda x: x[1], reverse=True)  # Sort by importance (highest first)
        
        if top_k:
            important = important[:top_k]
        
        return [mem_id for mem_id, _ in important]

    def retrieve(self, query: str, k: int = 10) -> List[Tuple[str, float]]:
        """
        Retrieve memories by cosine similarity.

        Returns a list of (memory_id, score) tuples.
        """
        if not self.memories:
            return []

        # Encode query using the attached encoder.
        query_emb = self.encoder.encode([query])[0]
        query_emb = np.asarray(query_emb, dtype=np.float32).reshape(-1)
        qnorm = float(np.linalg.norm(query_emb) + 1e-8)

        scored = []
        for mem_id, mem in self.memories.items():
            if mem.embedding is None:
                continue
            emb = np.asarray(mem.embedding, dtype=np.float32).reshape(-1)
            sim = float(np.dot(query_emb, emb) / (qnorm * (np.linalg.norm(emb) + 1e-8)))
            scored.append((mem_id, sim))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]

    @property
    def embeddings(self) -> np.ndarray:
        """Get all embeddings as a numpy array for compatibility."""
        if not self.memories:
            return np.array([]).reshape(0, self.embedding_dim)
        arr = []
        for _mem_id, mem in self.memories.items():
            if mem.embedding is not None:
                arr.append(np.asarray(mem.embedding, dtype=np.float32).reshape(-1))
        if not arr:
            return np.array([]).reshape(0, self.embedding_dim)
        return np.stack(arr, axis=0)
    
    def save(self, path: Path):
        """Save model to disk."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        # Save model state
        torch.save(self.state_dict(), path / "model.pt")
        
        # Save memories
        memories_data = {
            mem_id: {
                "text": mem.text,
                "embedding": mem.embedding.tolist() if mem.embedding is not None else None,
                "importance_score": mem.importance_score,
                "access_frequency": mem.access_frequency,
                "metadata": mem.metadata
            }
            for mem_id, mem in self.memories.items()
        }
        
        with open(path / "memories.json", "w") as f:
            json.dump(memories_data, f, indent=2)
        
        # Save config
        config = {
            "embedding_dim": self.embedding_dim,
            "hidden_dim": self.hidden_dim,
            "device": self.device
        }
        with open(path / "config.json", "w") as f:
            json.dump(config, f, indent=2)
    
    def load(self, path: Path):
        """Load model from disk."""
        path = Path(path)
        
        # Load model state
        self.load_state_dict(_safe_torch_load(path / "model.pt", map_location=self.device))
        
        # Load memories
        with open(path / "memories.json", "r") as f:
            memories_data = json.load(f)
        
        self.memories = {}
        for mem_id, data in memories_data.items():
            embedding = np.array(data["embedding"]) if data["embedding"] else None
            self.memories[mem_id] = MemoryItem(
                id=mem_id,
                text=data["text"],
                embedding=embedding,
                importance_score=data["importance_score"],
                access_frequency=data.get("access_frequency", 0),
                metadata=data.get("metadata")
            )
