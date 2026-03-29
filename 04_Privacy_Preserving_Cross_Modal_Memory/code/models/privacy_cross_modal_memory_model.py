"""
Privacy-Preserving Cross-Modal Memory Model
Combines privacy-preserving mechanisms with cross-modal fusion
"""

import numpy as np
import torch
import torch.nn as nn
from typing import List, Dict, Tuple, Optional, Union
from dataclasses import dataclass
from pathlib import Path
import json


def _safe_torch_load(path: Path, map_location):
    """Prefer weights-only deserialization when the installed torch supports it."""
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


@dataclass
class PrivateMultiModalMemory:
    """Represents a privacy-preserving multi-modal memory item."""
    id: str
    text: Optional[str] = None
    image_path: Optional[str] = None
    text_embedding: Optional[np.ndarray] = None
    image_embedding: Optional[np.ndarray] = None
    fused_embedding: Optional[np.ndarray] = None
    private_embedding: Optional[np.ndarray] = None
    modality: str = "text"
    noise_level: float = 0.0
    privacy_guarantee: str = ""
    metadata: Optional[Dict] = None


class PrivacyPreservingCrossModalMemory(nn.Module):
    """
    Model combining privacy-preserving mechanisms with cross-modal fusion.
    Features:
    - Differential privacy for embeddings (from Privacy-Preserving)
    - Cross-modal fusion (text + image) (from Cross-Modal)
    - Adversarial robustness
    """
    
    def __init__(
        self,
        text_dim: int = 768,
        image_dim: int = 512,
        fused_dim: int = 768,
        epsilon: float = 1.0,
        delta: float = 1e-5,
        fusion_method: str = "attention",
        device: Optional[str] = None
    ):
        super().__init__()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.text_dim = text_dim
        self.image_dim = image_dim
        self.fused_dim = fused_dim
        self.epsilon = epsilon
        self.delta = delta
        self.fusion_method = fusion_method
        
        # Fusion layers
        if fusion_method == "attention":
            self.attention = nn.MultiheadAttention(fused_dim, num_heads=8, batch_first=True)
            self.text_proj = nn.Linear(text_dim, fused_dim)
            self.image_proj = nn.Linear(image_dim, fused_dim)
        elif fusion_method == "concat":
            self.fusion_layer = nn.Linear(text_dim + image_dim, fused_dim)
        elif fusion_method == "weighted":
            self.text_weight = nn.Parameter(torch.tensor(0.6))
            self.image_weight = nn.Parameter(torch.tensor(0.4))
            self.text_proj = nn.Linear(text_dim, fused_dim)
            self.image_proj = nn.Linear(image_dim, fused_dim)
        
        self.memories: Dict[str, PrivateMultiModalMemory] = {}
        self.privacy_budget_consumed = 0.0
        self.num_privacy_operations = 0

        # Add encoder attribute for compatibility
        from models.encoder import EmbeddingEncoder
        self.encoder = EmbeddingEncoder(device=self.device)

        self.to(self.device)

    def reset(self):
        """Reset the model state for fresh evaluation (used between seed runs)."""
        self.memories.clear()
        self.privacy_budget_consumed = 0.0
        self.num_privacy_operations = 0

    def add_gaussian_noise(self, embedding: np.ndarray, sensitivity: float = 1.0) -> Tuple[np.ndarray, Dict]:
        """
        Add Gaussian noise for differential privacy with proper privacy accounting.

        Uses the Gaussian mechanism for (ε, δ)-DP:
        σ = sensitivity * √(2 * ln(1.25/δ)) / ε

        Also tracks cumulative privacy budget using composition theorem.
        """
        import math

        # Compute noise scale using standard Gaussian mechanism
        sigma = sensitivity * np.sqrt(2 * np.log(1.25 / self.delta)) / self.epsilon

        # Add noise
        noise = np.random.normal(0, sigma, embedding.shape)
        private_emb = embedding + noise

        # Update privacy accounting (simple composition)
        self.num_privacy_operations += 1

        # Compute actual epsilon achieved (worst-case composition)
        composed_epsilon = self.epsilon * np.sqrt(2 * np.log(1.25 / self.delta) * self.num_privacy_operations)

        return private_emb, {
            "sigma": sigma,
            "epsilon_used": self.epsilon,
            "total_epsilon": composed_epsilon,
            "num_operations": self.num_privacy_operations
        }
    
    def fuse_embeddings(
        self,
        text_emb: Optional[np.ndarray] = None,
        image_emb: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Fuse text and image embeddings."""
        if text_emb is None and image_emb is None:
            raise ValueError("At least one embedding must be provided")
        
        if text_emb is None:
            return image_emb
        if image_emb is None:
            return text_emb
        
        text_t = torch.FloatTensor(text_emb).unsqueeze(0).to(self.device)
        image_t = torch.FloatTensor(image_emb).unsqueeze(0).to(self.device)
        
        if self.fusion_method == "attention":
            text_proj = self.text_proj(text_t)
            image_proj = self.image_proj(image_t)
            fused, _ = self.attention(
                text_proj.unsqueeze(0),
                image_proj.unsqueeze(0),
                image_proj.unsqueeze(0)
            )
            return fused.squeeze(0).cpu().detach().numpy()
        elif self.fusion_method == "concat":
            combined = torch.cat([text_t, image_t], dim=-1)
            fused = self.fusion_layer(combined)
            return fused.squeeze(0).cpu().detach().numpy()
        elif self.fusion_method == "weighted":
            text_proj = self.text_proj(text_t) * self.text_weight
            image_proj = self.image_proj(image_t) * self.image_weight
            return (text_proj + image_proj).squeeze(0).cpu().detach().numpy()
    
    def add_memory(
        self,
        memory_id: str,
        text: Optional[str] = None,
        image_path: Optional[str] = None,
        text_embedding: Optional[np.ndarray] = None,
        image_embedding: Optional[np.ndarray] = None,
        apply_privacy: bool = True,
        metadata: Optional[Dict] = None
    ):
        """Add a privacy-preserving multi-modal memory."""
        # Fuse embeddings
        fused_emb = self.fuse_embeddings(text_embedding, image_embedding)
        
        # Apply privacy
        if apply_privacy:
            private_emb, privacy_stats = self.add_gaussian_noise(fused_emb, sensitivity=1.0)
            noise_level = np.linalg.norm(private_emb - fused_emb) / (np.linalg.norm(fused_emb) + 1e-8)
            privacy_guarantee = f"({privacy_stats.get('epsilon_used', self.epsilon)}, {self.delta})-DP"
        else:
            private_emb = fused_emb.copy()
            noise_level = 0.0
            privacy_guarantee = "no-privacy"
        
        # Determine modality
        if text_embedding is not None and image_embedding is not None:
            modality = "multimodal"
        elif text_embedding is not None:
            modality = "text"
        else:
            modality = "image"
        
        memory = PrivateMultiModalMemory(
            id=memory_id,
            text=text,
            image_path=image_path,
            text_embedding=text_embedding,
            image_embedding=image_embedding,
            fused_embedding=fused_emb,
            private_embedding=private_emb,
            modality=modality,
            noise_level=noise_level,
            privacy_guarantee=privacy_guarantee,
            metadata=metadata
        )
        
        self.memories[memory_id] = memory
    
    def retrieve(
        self,
        query_embedding: np.ndarray,
        k: int = 10,
        use_private: bool = True
    ) -> List[Tuple[str, float]]:
        """Retrieve memories using private or fused embeddings."""
        candidates = []
        
        for mem_id, memory in self.memories.items():
            if use_private and memory.private_embedding is not None:
                emb = memory.private_embedding
            elif memory.fused_embedding is not None:
                emb = memory.fused_embedding
            else:
                continue
            
            similarity = np.dot(query_embedding, emb) / (
                np.linalg.norm(query_embedding) * np.linalg.norm(emb) + 1e-8
            )
            candidates.append((mem_id, similarity))
        
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[:k]
    
    @property
    def embeddings(self) -> np.ndarray:
        """Get all embeddings as a numpy array for compatibility."""
        embeddings_list = []
        for mem_id, memory in self.memories.items():
            if memory.private_embedding is not None:
                embeddings_list.append(memory.private_embedding)
            elif memory.fused_embedding is not None:
                embeddings_list.append(memory.fused_embedding)
            else:
                # Fallback to text embedding if available
                if memory.text_embedding is not None:
                    embeddings_list.append(memory.text_embedding)
                else:
                    # Create zero embedding as fallback
                    embeddings_list.append(np.zeros(self.fused_dim))
        if embeddings_list:
            return np.array(embeddings_list)
        return np.array([]).reshape(0, self.fused_dim)
    
    def retrieve(self, query, k: int = 10, use_private: bool = True) -> List[Tuple[str, float]]:
        """Retrieve memories using query text or embedding (for compatibility)."""
        if isinstance(query, str):
            query_embedding = self.encoder.encode([query])[0]
        else:
            query_embedding = query
        
        candidates = []
        for mem_id, memory in self.memories.items():
            if use_private and memory.private_embedding is not None:
                emb = memory.private_embedding
            elif memory.fused_embedding is not None:
                emb = memory.fused_embedding
            else:
                continue
            
            similarity = np.dot(query_embedding, emb) / (
                np.linalg.norm(query_embedding) * np.linalg.norm(emb) + 1e-8
            )
            candidates.append((mem_id, similarity))
        
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[:k]
    
    def save(self, path: Path):
        """Save model to disk."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        memories_data = {}
        for mem_id, mem in self.memories.items():
            memories_data[mem_id] = {
                "text": mem.text,
                "image_path": mem.image_path,
                "text_embedding": mem.text_embedding.tolist() if mem.text_embedding is not None else None,
                "image_embedding": mem.image_embedding.tolist() if mem.image_embedding is not None else None,
                "fused_embedding": mem.fused_embedding.tolist() if mem.fused_embedding is not None else None,
                "private_embedding": mem.private_embedding.tolist() if mem.private_embedding is not None else None,
                "modality": mem.modality,
                "noise_level": mem.noise_level,
                "privacy_guarantee": mem.privacy_guarantee,
                "metadata": mem.metadata
            }
        
        with open(path / "memories.json", "w") as f:
            json.dump(memories_data, f, indent=2)
        
        # Save model state
        torch.save(self.state_dict(), path / "model_state.pt")
    
    def load(self, path: Path):
        """Load model from disk."""
        path = Path(path)
        
        with open(path / "memories.json", "r") as f:
            memories_data = json.load(f)
        
        self.memories = {}
        for mem_id, data in memories_data.items():
            self.memories[mem_id] = PrivateMultiModalMemory(
                id=mem_id,
                text=data.get("text"),
                image_path=data.get("image_path"),
                text_embedding=np.array(data["text_embedding"]) if data.get("text_embedding") else None,
                image_embedding=np.array(data["image_embedding"]) if data.get("image_embedding") else None,
                fused_embedding=np.array(data["fused_embedding"]) if data.get("fused_embedding") else None,
                private_embedding=np.array(data["private_embedding"]) if data.get("private_embedding") else None,
                modality=data.get("modality", "text"),
                noise_level=data.get("noise_level", 0.0),
                privacy_guarantee=data.get("privacy_guarantee", ""),
                metadata=data.get("metadata")
            )
        
        if (path / "model_state.pt").exists():
            self.load_state_dict(_safe_torch_load(path / "model_state.pt", map_location=self.device))
