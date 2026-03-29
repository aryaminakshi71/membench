"""
Multi-Agent Collaborative Memory Model
"""

import numpy as np
from typing import List, Dict, Tuple, Optional, Set
from dataclasses import dataclass
from pathlib import Path
import json
from collections import defaultdict


@dataclass
class AgentMemory:
    """Represents memory from a specific agent."""
    agent_id: str
    memory_id: str
    text: str
    embedding: Optional[np.ndarray] = None
    confidence: float = 1.0
    shared: bool = False
    metadata: Optional[Dict] = None


@dataclass
class SharedMemory:
    """Represents shared memory across agents."""
    memory_id: str
    text: str
    embedding: Optional[np.ndarray] = None
    contributing_agents: List[str] = None
    consensus_score: float = 1.0
    metadata: Optional[Dict] = None
    
    def __post_init__(self):
        if self.contributing_agents is None:
            self.contributing_agents = []


class MultiAgentMemory:
    """
    Model for multi-agent collaborative memory.
    """
    
    def __init__(
        self,
        embedding_dim: int = 768,
        consensus_threshold: float = 0.7,
        encoder=None,
    ):
        self.embedding_dim = embedding_dim
        self.consensus_threshold = consensus_threshold
        self.agent_memories: Dict[str, Dict[str, AgentMemory]] = defaultdict(dict)  # agent_id -> {memory_id -> memory}
        self.shared_memories: Dict[str, SharedMemory] = {}
        self.agent_collaborations: Dict[str, Set[str]] = defaultdict(set)  # agent_id -> {other_agent_ids}
        # Flat view used by shared evaluation code.
        self.memories: Dict[str, SharedMemory] = {}

        # Optional encoder (utils.encoder.EmbeddingEncoder). If not provided, callers can set `model.encoder`.
        self.encoder = encoder
        # Seed for reproducible agent assignment / tie-breaking
        self._agent_seed: int = 42
    
    def set_seed(self, seed: int):
        """Set the random seed for reproducible agent assignment and tie-breaking."""
        self._agent_seed = seed
        np.random.seed(seed)

    def reset(self):
        """Reset the model state for fresh evaluation (used between seed runs)."""
        self.agent_memories.clear()
        self.shared_memories.clear()
        self.agent_collaborations.clear()
        self.memories.clear()

    def add_agent_memory(
        self,
        agent_id: str,
        memory_id: str,
        text: str,
        embedding: np.ndarray,
        confidence: float = 1.0,
        shared: bool = False,
        metadata: Optional[Dict] = None
    ):
        """Add a memory from a specific agent."""
        memory = AgentMemory(
            agent_id=agent_id,
            memory_id=memory_id,
            text=text,
            embedding=embedding,
            confidence=confidence,
            shared=shared,
            metadata=metadata
        )
        
        self.agent_memories[agent_id][memory_id] = memory
        # Keep flat mapping for evaluation utilities.
        self.memories[memory_id] = SharedMemory(
            memory_id=memory_id,
            text=text,
            embedding=embedding,
            contributing_agents=[agent_id],
            consensus_score=confidence,
            metadata=metadata,
        )

        # If shared, add to shared memories
        if shared:
            total_agents = len(self.agent_memories)
            self._update_shared_memory(memory_id, text, embedding, agent_id, total_agents)

    def add_memory(
        self,
        memory_id: str,
        text: str,
        embedding: np.ndarray,
        metadata: Optional[Dict] = None,
        agent_id: str = "agent_0",
        confidence: float = 1.0,
        shared: bool = False,
    ):
        """Compatibility wrapper used by other projects/evaluators."""
        return self.add_agent_memory(
            agent_id=agent_id,
            memory_id=memory_id,
            text=text,
            embedding=embedding,
            confidence=confidence,
            shared=shared,
            metadata=metadata,
        )
    
    def _update_shared_memory(
        self,
        memory_id: str,
        text: str,
        embedding: np.ndarray,
        contributing_agent: str,
        total_agents: int = None
    ):
        """
        Update shared memory with contribution from an agent.

        Computes consensus score using agreement rate:
        - consensus = min(1.0, n_contributors / max(n_contributors, 3))
        - This normalizes for small numbers of contributors

        For proper agreement measures, we could use Fleiss' Kappa or
        vote aggregation when we have explicit voting.
        """
        if memory_id not in self.shared_memories:
            self.shared_memories[memory_id] = SharedMemory(
                memory_id=memory_id,
                text=text,
                embedding=embedding,
                contributing_agents=[contributing_agent],
                consensus_score=1.0
            )
            self.memories[memory_id] = self.shared_memories[memory_id]
        else:
            # Update consensus if multiple agents contribute
            shared = self.shared_memories[memory_id]
            if contributing_agent not in shared.contributing_agents:
                shared.contributing_agents.append(contributing_agent)

                # Compute consensus using agreement rate
                # Avoid division by zero and normalize for small numbers
                n_contributors = len(shared.contributing_agents)
                max_agents = max(total_agents or 3, n_contributors, 3)

                # Agreement rate: higher when more agents agree
                # Using sqrt for diminishing returns on consensus
                agreement_rate = n_contributors / max_agents
                shared.consensus_score = min(1.0, agreement_rate ** 0.5)
                self.memories[memory_id] = shared
    
    def share_memory(self, agent_id: str, memory_id: str, target_agents: List[str]):
        """Share a memory from one agent to others."""
        if agent_id not in self.agent_memories or memory_id not in self.agent_memories[agent_id]:
            return False
        
        memory = self.agent_memories[agent_id][memory_id]
        
        # Mark as shared
        memory.shared = True
        
        # Add to shared memories
        total_agents = len(self.agent_memories)
        self._update_shared_memory(memory_id, memory.text, memory.embedding, agent_id, total_agents)
        
        # Update collaboration graph
        for target_agent in target_agents:
            self.agent_collaborations[agent_id].add(target_agent)
            self.agent_collaborations[target_agent].add(agent_id)
        
        return True
    
    def retrieve_agent_memory(
        self,
        agent_id: str,
        query_embedding: np.ndarray,
        k: int = 10,
        include_shared: bool = True
    ) -> List[Tuple[str, float]]:
        """Retrieve memories for a specific agent."""
        candidates = []
        
        # Agent's own memories
        if agent_id in self.agent_memories:
            for mem_id, memory in self.agent_memories[agent_id].items():
                similarity = np.dot(query_embedding, memory.embedding) / (
                    np.linalg.norm(query_embedding) * np.linalg.norm(memory.embedding) + 1e-8
                )
                # Weight by confidence
                weighted_sim = similarity * memory.confidence
                candidates.append((mem_id, weighted_sim))
        
        # Shared memories
        if include_shared:
            for mem_id, shared_memory in self.shared_memories.items():
                similarity = np.dot(query_embedding, shared_memory.embedding) / (
                    np.linalg.norm(query_embedding) * np.linalg.norm(shared_memory.embedding) + 1e-8
                )
                # Weight by consensus
                weighted_sim = similarity * shared_memory.consensus_score
                candidates.append((f"shared_{mem_id}", weighted_sim))
        
        # Sort by weighted similarity
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[:k]
    
    def retrieve_collaborative(
        self,
        query_embedding: np.ndarray,
        agent_ids: Optional[List[str]] = None,
        k: int = 10
    ) -> List[Tuple[str, float, List[str]]]:
        """Retrieve memories collaboratively across agents."""
        if agent_ids is None:
            agent_ids = list(self.agent_memories.keys())
        
        # Collect memories from all specified agents
        all_candidates = []
        
        for agent_id in agent_ids:
            agent_results = self.retrieve_agent_memory(agent_id, query_embedding, k=k*2, include_shared=True)
            for mem_id, sim in agent_results:
                all_candidates.append((mem_id, sim, agent_id))
        
        # Aggregate by memory (if same memory from multiple agents)
        memory_scores: Dict[str, Tuple[float, List[str]]] = {}
        for mem_id, sim, agent_id in all_candidates:
            base_id = mem_id.replace("shared_", "")
            if base_id not in memory_scores:
                memory_scores[base_id] = (sim, [agent_id])
            else:
                current_sim, agents = memory_scores[base_id]
                # Average similarity, track contributing agents
                memory_scores[base_id] = ((current_sim + sim) / 2, agents + [agent_id] if agent_id not in agents else agents)
        
        # Sort by aggregated similarity (use seed-dependent tie-breaking)
        rng = np.random.RandomState(getattr(self, '_agent_seed', 42))
        # Attach a small random jitter for deterministic but seed-dependent tie-breaking
        jitter = {mem_id: rng.uniform(0, 1e-9) for mem_id in memory_scores}
        results = [(mem_id, sim + jitter[mem_id], agents)
                   for mem_id, (sim, agents) in memory_scores.items()]
        results.sort(key=lambda x: x[1], reverse=True)
        # Strip jitter from scores before returning
        results = [(mem_id, float(sim - jitter[mem_id]), agents) for mem_id, sim, agents in results]

        return results[:k]

    def retrieve(self, query, k: int = 10):
        """
        Retrieve top-k memories collaboratively.

        Accepts either a query embedding (np.ndarray) or a query string. If a string is
        provided, an encoder must be available as `self.encoder` (or set by the caller).
        Returns a list of (memory_id, score) tuples.
        """
        query_emb = None
        if isinstance(query, str):
            if self.encoder is None:
                # Lazy import to avoid hard dependency at import-time.
                from utils.encoder import EmbeddingEncoder
                self.encoder = EmbeddingEncoder()
            query_emb = self.encoder.encode([query])[0]
        else:
            query_emb = np.asarray(query, dtype=np.float32)
            if query_emb.ndim > 1:
                query_emb = query_emb.reshape(-1)

        results = self.retrieve_collaborative(query_emb, k=k)
        return [(mem_id, float(score)) for mem_id, score, _agents in results]
    
    def get_collaboration_stats(self) -> Dict:
        """Get statistics about agent collaborations."""
        return {
            "num_agents": len(self.agent_memories),
            "num_shared_memories": len(self.shared_memories),
            "total_agent_memories": sum(len(memories) for memories in self.agent_memories.values()),
            "collaboration_pairs": sum(len(collabs) for collabs in self.agent_collaborations.values()) // 2
        }
    
    def save(self, path: Path):
        """Save model to disk."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        # Save agent memories
        agent_memories_data = {
            agent_id: {
                mem_id: {
                    "memory_id": mem.memory_id,
                    "text": mem.text,
                    "embedding": mem.embedding.tolist() if mem.embedding is not None else None,
                    "confidence": mem.confidence,
                    "shared": mem.shared,
                    "metadata": mem.metadata
                }
                for mem_id, mem in memories.items()
            }
            for agent_id, memories in self.agent_memories.items()
        }
        
        with open(path / "agent_memories.json", "w") as f:
            json.dump(agent_memories_data, f, indent=2)
        
        # Save shared memories
        shared_memories_data = {
            mem_id: {
                "text": mem.text,
                "embedding": mem.embedding.tolist() if mem.embedding is not None else None,
                "contributing_agents": mem.contributing_agents,
                "consensus_score": mem.consensus_score,
                "metadata": mem.metadata
            }
            for mem_id, mem in self.shared_memories.items()
        }
        
        with open(path / "shared_memories.json", "w") as f:
            json.dump(shared_memories_data, f, indent=2)
    
    def load(self, path: Path):
        """Load model from disk."""
        path = Path(path)
        
        # Load agent memories
        with open(path / "agent_memories.json", "r") as f:
            agent_memories_data = json.load(f)
        
        self.agent_memories = defaultdict(dict)
        for agent_id, memories in agent_memories_data.items():
            for mem_id, data in memories.items():
                embedding = np.array(data["embedding"]) if data["embedding"] else None
                self.agent_memories[agent_id][mem_id] = AgentMemory(
                    agent_id=agent_id,
                    memory_id=data["memory_id"],
                    text=data["text"],
                    embedding=embedding,
                    confidence=data.get("confidence", 1.0),
                    shared=data.get("shared", False),
                    metadata=data.get("metadata")
                )
        
        # Load shared memories
        with open(path / "shared_memories.json", "r") as f:
            shared_memories_data = json.load(f)
        
        self.shared_memories = {}
        for mem_id, data in shared_memories_data.items():
            embedding = np.array(data["embedding"]) if data["embedding"] else None
            self.shared_memories[mem_id] = SharedMemory(
                memory_id=mem_id,
                text=data["text"],
                embedding=embedding,
                contributing_agents=data.get("contributing_agents", []),
                consensus_score=data.get("consensus_score", 1.0),
                metadata=data.get("metadata")
            )
