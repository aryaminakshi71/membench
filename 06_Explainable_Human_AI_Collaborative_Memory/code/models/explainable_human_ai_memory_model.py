"""
Explainable Human-AI Collaborative Memory Model
Combines explanation-aware reasoning with human-AI collaboration
"""

import numpy as np
import torch
import torch.nn as nn
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
from pathlib import Path
import json
from enum import Enum
from datetime import datetime
from collections import defaultdict


class MemorySource(Enum):
    """Source of memory."""
    HUMAN = "human"
    AI = "ai"
    COLLABORATIVE = "collaborative"


@dataclass
class CoTStep:
    """Represents a step in chain of thought reasoning."""
    step_id: int
    reasoning: str
    memory_ids: List[str]
    explanation: str
    confidence: float
    attention_weights: Dict[str, float] = field(default_factory=dict)


@dataclass
class ExplainableCollaborativeMemory:
    """Represents an explainable collaboratively constructed memory."""
    id: str
    text: str
    embedding: Optional[np.ndarray] = None
    source: MemorySource = MemorySource.COLLABORATIVE
    explanation: Optional[str] = None
    relevance_score: float = 0.0
    human_contributions: List[str] = None
    ai_suggestions: List[str] = None
    feedback_score: float = 0.0
    iteration_count: int = 0
    cot_steps: List[CoTStep] = None
    metadata: Optional[Dict] = None

    def __post_init__(self):
        if self.human_contributions is None:
            self.human_contributions = []
        if self.ai_suggestions is None:
            self.ai_suggestions = []
        if self.cot_steps is None:
            self.cot_steps = []


class AttentionExplainer:
    """
    Attention-based explanation extractor for generating interpretable CoT steps.

    Uses attention weights to identify which memory tokens contribute to each reasoning step.
    """

    def __init__(self, embedding_dim: int = 768, num_heads: int = 8):
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads

        # Simple attention projection for explanation generation
        self.query_proj = nn.Linear(embedding_dim, embedding_dim)
        self.key_proj = nn.Linear(embedding_dim, embedding_dim)

    def compute_attention(self, query: np.ndarray, keys: List[np.ndarray]) -> Tuple[List[float], np.ndarray]:
        """
        Compute attention weights between query and memory keys.

        Returns:
            attention_weights: List of attention scores for each key
            context: Weighted sum of values
        """
        query_t = torch.FloatTensor(query).unsqueeze(0)
        query_t = self.query_proj(query_t)

        keys_t = torch.FloatTensor(np.array(keys)).unsqueeze(0)
        keys_t = self.key_proj(keys_t)

        # Scaled dot-product attention
        scores = torch.matmul(query_t, keys_t.transpose(-2, -1)) / np.sqrt(self.embedding_dim)
        attention = torch.softmax(scores, dim=-1)

        weights = attention.squeeze().tolist()
        context = attention @ keys_t

        return weights, context.squeeze().numpy()

    def generate_step_explanation(
        self,
        step_num: int,
        query: str,
        retrieved_memories: List[Tuple[str, str, float]],
        attention_weights: List[float]
    ) -> Tuple[str, Dict[str, float]]:
        """
        Generate an explanation for a reasoning step.

        Args:
            step_num: Current step in CoT
            query: Original query
            retrieved_memories: List of (id, text, similarity)
            attention_weights: Attention scores for each memory

        Returns:
            explanation: Natural language explanation
            memory_importance: Dict mapping memory_id to importance score
        """
        # Sort memories by attention weight
        sorted_memories = sorted(
            zip(retrieved_memories, attention_weights),
            key=lambda x: x[1],
            reverse=True
        )

        # Generate explanation based on attention patterns
        top_memories = sorted_memories[:3]  # Top 3 most attended

        memory_importance = {
            mem[0]: weight
            for mem, weight in sorted_memories
        }

        # Build explanation
        explanations = []
        for i, ((mem_id, mem_text, sim), attn) in enumerate(top_memories):
            if attn > 0.1:  # Only include significant memories
                explanations.append(
                    f"Step {step_num}.{i+1}: Memory '{mem_id}' has "
                    f"similarity {sim:.3f} and attention {attn:.3f}"
                )

        explanation = (
            f"For query '{query}', I attended to {len([w for w in attention_weights if w > 0.1])} "
            f"relevant memories. "
            + " ".join(explanations)
            + f" The reasoning builds on these memories to construct an answer."
        )

        return explanation, memory_importance


class ExplainableHumanAICollaborativeMemory(nn.Module):
    """
    Model combining explanation-aware reasoning with human-AI collaboration.
    Features:
    - Explanation-aware memory retrieval with CoT (from Explanation-CoT)
    - Human feedback integration (from Human-AI)
    - Collaborative memory construction
    - Optional LLM integration for natural language CoT explanations
    """

    def __init__(
        self,
        embedding_dim: int = 768,
        max_steps: int = 5,
        feedback_threshold: float = 0.7,
        encoder=None,
        use_llm: bool = False,
        llm_model: str = "llama3",
        llm_base_url: str = "http://localhost:11434"
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.max_steps = max_steps
        self.feedback_threshold = feedback_threshold
        self.use_llm = use_llm
        self.memories: Dict[str, ExplainableCollaborativeMemory] = {}
        self.cot_chains: List[List[CoTStep]] = []
        self.feedback_history: List[Dict] = []

        # Attention-based explainer for CoT reasoning
        self.explainer = AttentionExplainer(embedding_dim)

        # Encoder
        if encoder is None:
            from models.encoder import EmbeddingEncoder
            self.encoder = EmbeddingEncoder()
        else:
            self.encoder = encoder

        # Initialize LLM client if enabled
        self.llm_client = None
        self.llm_explanation_generator = None
        self.llm_available = False
        if use_llm:
            try:
                import sys
                from pathlib import Path

                # Try different import paths
                shared_utils_paths = [
                    str(Path(__file__).parent.parent.parent.parent / "shared_utils"),
                    str(Path(__file__).parent.parent.parent.parent.parent / "shared_utils"),
                ]

                for spath in shared_utils_paths:
                    if Path(spath).exists():
                        sys.path.insert(0, spath)
                        try:
                            from ollama_llm import OllamaExplanationGenerator
                            self.llm_explanation_generator = OllamaExplanationGenerator(
                                model=llm_model,
                                base_url=llm_base_url
                            )
                            self.llm_available = self.llm_explanation_generator.is_ready()
                            if self.llm_available:
                                print(f"[INFO] Ollama LLM enabled: {llm_model} at {llm_base_url}")
                            else:
                                print(f"[WARNING] Ollama server not available at {llm_base_url}")
                                print(f"[WARNING] Falling back to template-based CoT explanations")
                            break
                        except ImportError:
                            continue
                else:
                    print(f"[WARNING] shared_utils/ollama_llm.py not found")
                    print(f"[WARNING] Falling back to template-based CoT explanations")
            except Exception as e:
                print(f"[WARNING] LLM integration error: {e}")
                print(f"[WARNING] Falling back to template-based CoT explanations")

    def reset(self):
        """Reset the model state for fresh evaluation (used between seed runs)."""
        self.memories.clear()
        self.cot_chains.clear()
        self.feedback_history.clear()

    def _generate_llm_explanation(
        self,
        query: str,
        candidates: List[Tuple[str, str, float]],
        step_num: int,
        step_type: str
    ) -> str:
        """
        Generate explanation using LLM.

        Args:
            query: Original query
            candidates: List of (id, text, similarity)
            step_num: Current step number
            step_type: Type of reasoning step

        Returns:
            Natural language explanation from LLM
        """
        if self.llm_explanation_generator is None:
            return None

        memories_for_llm = [
            {"id": mid, "text": text, "similarity": sim}
            for mid, text, sim in candidates[:5]
        ]

        try:
            result = self.llm_explanation_generator.explain_memory_selection(
                memory_id=memories_for_llm[0]["id"] if memories_for_llm else "none",
                memory_text=memories_for_llm[0]["text"] if memories_for_llm else "",
                query=query,
                attention=memories_for_llm[0]["similarity"] if memories_for_llm else 0.0
            )
            return result
        except Exception:
            return None

    def generate_cot_reasoning(
        self,
        query: str,
        query_embedding: np.ndarray,
        k: int = 10
    ) -> Tuple[List[CoTStep], str]:
        """
        Generate Chain-of-Thought reasoning steps for a query.

        Implements iterative reasoning where each step:
        1. Retrieves relevant memories
        2. Computes attention weights
        3. Generates natural language explanation (template or LLM)
        4. Builds reasoning chain

        Args:
            query: Original query string
            query_embedding: Embedding of query
            k: Number of memories to retrieve per step

        Returns:
            cot_steps: List of CoT reasoning steps
            reasoning_summary: Concatenated reasoning for final answer
        """
        # Get candidate memories
        candidates = []
        memory_embeddings = []

        for mem_id, memory in self.memories.items():
            if memory.embedding is not None:
                similarity = np.dot(query_embedding, memory.embedding) / (
                    np.linalg.norm(query_embedding) * np.linalg.norm(memory.embedding) + 1e-8
                )
                candidates.append((mem_id, memory.text, similarity, memory.embedding))
                memory_embeddings.append(memory.embedding)

        if not memory_embeddings:
            # No memories - return empty chain
            return [], query

        # Sort by similarity and take top-k
        candidates.sort(key=lambda x: x[2], reverse=True)
        candidates = candidates[:k]

        memory_ids = [c[0] for c in candidates]
        memory_embeddings = [c[3] for c in candidates]
        candidate_summaries = [(c[0], c[1], c[2]) for c in candidates]

        # Generate CoT steps
        cot_steps = []
        reasoning_parts = []

        # Try LLM-generated explanation first if available
        llm_explanation = None
        if self.llm_available and self.llm_explanation_generator:
            try:
                llm_explanation = self._generate_llm_explanation(
                    query, candidate_summaries, 1, "retrieval"
                )
            except Exception:
                llm_explanation = None

        # Step 1: Memory retrieval and attention
        attn_weights, context = self.explainer.compute_attention(
            query_embedding,
            memory_embeddings
        )

        step1_importance = {
            mem_id: float(attn)
            for mem_id, attn in zip(memory_ids, attn_weights)
        }

        # Use LLM explanation or fallback to template
        if llm_explanation:
            step1_explanation = llm_explanation
        else:
            step1_explanation, _ = self.explainer.generate_step_explanation(
                step_num=1,
                query=query,
                retrieved_memories=candidate_summaries,
                attention_weights=attn_weights
            )

        step1 = CoTStep(
            step_id=1,
            reasoning=f"First, I retrieve and attend to relevant memories about '{query}'.",
            memory_ids=memory_ids[:5],
            explanation=step1_explanation,
            confidence=float(np.mean(attn_weights)),
            attention_weights=step1_importance
        )
        cot_steps.append(step1)
        reasoning_parts.append(step1_explanation)

        # Step 2: Relationship extraction (template-based, LLM not ideal for pairwise)
        if len(candidates) >= 2:
            # Find relationships between top memories
            top2_emb = memory_embeddings[:2]
            relationship = np.dot(top2_emb[0], top2_emb[1]) / (
                np.linalg.norm(top2_emb[0]) * np.linalg.norm(top2_emb[1]) + 1e-8
            )

            # Use LLM for relationship explanation
            rel_explanation = None
            if self.llm_available:
                try:
                    combined_text = f"Query: {query}\nMemories: {candidate_summaries[0][1]}, {candidate_summaries[1][1]}"
                    result = self.llm_explanation_generator.explain_retrieval(
                        query=query,
                        memories=[
                            {"id": m[0], "text": m[1], "similarity": m[2]}
                            for m in candidate_summaries[:3]
                        ],
                        top_k=2
                    )
                    if result.get("available"):
                        rel_explanation = result["explanation"][:200] if result["explanation"] else None
                except Exception:
                    pass

            if rel_explanation:
                step2_explanation = rel_explanation
            else:
                step2_explanation = f"I found that the top memories have a relationship strength of {relationship:.3f}, indicating {'high' if relationship > 0.7 else 'moderate' if relationship > 0.4 else 'low'} similarity."

            step2 = CoTStep(
                step_id=2,
                reasoning="Then, I analyze relationships between retrieved memories.",
                memory_ids=memory_ids[:2],
                explanation=step2_explanation,
                confidence=relationship,
                attention_weights={memory_ids[0]: attn_weights[0], memory_ids[1]: attn_weights[1]}
            )
            cot_steps.append(step2)
            reasoning_parts.append(step2_explanation)

        # Step 3: Synthesis
        avg_similarity = np.mean([c[2] for c in candidates])

        # Use LLM for synthesis if available
        synthesis_explanation = None
        if self.llm_available and self.llm_explanation_generator:
            try:
                result = self.llm_explanation_generator.explain_retrieval(
                    query=query,
                    memories=[
                        {"id": m[0], "text": m[1], "similarity": m[2]}
                        for m in candidate_summaries
                    ],
                    top_k=min(5, len(candidate_summaries))
                )
                if result.get("available"):
                    synthesis_explanation = result["explanation"]
            except Exception:
                pass

        if not synthesis_explanation:
            synthesis_explanation = f"Based on {len(candidates)} relevant memories with average similarity {avg_similarity:.3f}, I can answer the query."

        step3 = CoTStep(
            step_id=3,
            reasoning="Finally, I synthesize information from all retrieved memories.",
            memory_ids=memory_ids,
            explanation=synthesis_explanation,
            confidence=avg_similarity,
            attention_weights={mid: float(aw) for mid, aw in zip(memory_ids, attn_weights)}
        )
        cot_steps.append(step3)
        reasoning_parts.append(synthesis_explanation)

        # Store chain
        self.cot_chains.append(cot_steps)

        return cot_steps, " ".join(reasoning_parts)

    def update_with_feedback(
        self,
        memory_id: str,
        feedback_score: float,
        feedback_type: str = "correction"
    ) -> bool:
        """
        Update memory importance based on human feedback.

        Uses feedback to adjust retrieval weights and memory importance scores.

        Args:
            memory_id: ID of memory to update
            feedback_score: Human feedback score (0-1)
            feedback_type: Type of feedback (correction, confirmation, rejection)

        Returns:
            True if memory was updated
        """
        if memory_id not in self.memories:
            return False

        memory = self.memories[memory_id]

        # Store feedback
        self.feedback_history.append({
            "memory_id": memory_id,
            "feedback_score": feedback_score,
            "feedback_type": feedback_type,
            "timestamp": datetime.now().isoformat()
        })

        # Update memory importance based on feedback
        current_importance = memory.feedback_score

        if feedback_type == "correction":
            # Decrease importance for corrections
            memory.feedback_score = max(0.0, current_importance * feedback_score)
        elif feedback_type == "confirmation":
            # Increase importance for confirmations
            memory.feedback_score = min(1.0, current_importance + (1 - current_importance) * feedback_score * 0.5)
        elif feedback_type == "rejection":
            # Significantly decrease for rejections
            memory.feedback_score = 0.0

        memory.iteration_count += 1
        return True

    def get_trust_metrics(self) -> Dict:
        """
        Compute trust metrics for the explainable memory system.

        Returns:
            Dict with trust-related metrics
        """
        if not self.feedback_history:
            return {"status": "No feedback data available"}

        scores = [f["feedback_score"] for f in self.feedback_history]

        return {
            "total_feedback": len(scores),
            "avg_score": np.mean(scores),
            "std_score": np.std(scores),
            "confidence": np.mean(scores) if scores else 0.0,
            "status": "Trustworthy" if np.mean(scores) > 0.7 else "Needs Improvement"
        }

    def add_human_memory(
        self,
        memory_id: str,
        text: str,
        embedding: np.ndarray,
        explanation: Optional[str] = None,
        metadata: Optional[Dict] = None
    ):
        """Add a memory provided by human."""
        memory = ExplainableCollaborativeMemory(
            id=memory_id,
            text=text,
            embedding=embedding,
            source=MemorySource.HUMAN,
            explanation=explanation,
            human_contributions=[text],
            metadata=metadata
        )
        self.memories[memory_id] = memory

    def add_ai_memory(
        self,
        memory_id: str,
        text: str,
        embedding: np.ndarray,
        explanation: Optional[str] = None,
        cot_steps: Optional[List[CoTStep]] = None,
        metadata: Optional[Dict] = None
    ):
        """Add a memory generated by AI with explanation."""
        memory = ExplainableCollaborativeMemory(
            id=memory_id,
            text=text,
            embedding=embedding,
            source=MemorySource.AI,
            explanation=explanation,
            ai_suggestions=[text],
            cot_steps=cot_steps or [],
            metadata=metadata
        )
        self.memories[memory_id] = memory
        if cot_steps:
            self.cot_chains.append(cot_steps)

    def retrieve_with_explanation(
        self,
        query_embedding: np.ndarray,
        k: int = 10
    ) -> List[Tuple[str, float, str, List[CoTStep]]]:
        """Retrieve memories with explanations and CoT reasoning."""
        candidates = []

        for mem_id, memory in self.memories.items():
            # Compute similarity
            similarity = np.dot(query_embedding, memory.embedding) / (
                np.linalg.norm(query_embedding) * np.linalg.norm(memory.embedding) + 1e-8
            )

            # Generate explanation if not present
            if memory.explanation is None:
                explanation = f"Retrieved because similarity={similarity:.3f}"
            else:
                explanation = memory.explanation

            candidates.append((
                mem_id,
                similarity,
                explanation,
                memory.cot_steps
            ))

        # Sort by similarity
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[:k]

    def retrieve(self, query: str, k: int = 10) -> List[Tuple[str, float]]:
        """Retrieve memories (simplified interface)."""
        query_embedding = self.encoder.encode([query])[0]
        results = self.retrieve_with_explanation(query_embedding, k)
        return [(mem_id, score) for mem_id, score, _, _ in results]

    @property
    def embeddings(self) -> np.ndarray:
        """Get all embeddings as a numpy array for compatibility."""
        embeddings_list = []
        for mem_id, memory in self.memories.items():
            if memory.embedding is not None:
                embeddings_list.append(memory.embedding)
            else:
                embeddings_list.append(np.zeros(self.embedding_dim))
        if embeddings_list:
            return np.array(embeddings_list)
        return np.array([]).reshape(0, self.embedding_dim)

    def save(self, path: Path):
        """Save model to disk."""
        import os
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        memories_data = {}
        for mem_id, mem in self.memories.items():
            memories_data[mem_id] = {
                "text": mem.text,
                "embedding": mem.embedding.tolist() if mem.embedding is not None else None,
                "source": mem.source.value,
                "explanation": mem.explanation,
                "relevance_score": mem.relevance_score,
                "human_contributions": mem.human_contributions,
                "ai_suggestions": mem.ai_suggestions,
                "feedback_score": mem.feedback_score,
                "iteration_count": mem.iteration_count,
                "cot_steps": [
                    {
                        "step_id": step.step_id,
                        "reasoning": step.reasoning,
                        "memory_ids": step.memory_ids,
                        "explanation": step.explanation,
                        "confidence": step.confidence,
                        "attention_weights": step.attention_weights
                    }
                    for step in mem.cot_steps
                ],
                "metadata": mem.metadata
            }

        with open(path / "memories.json", "w") as f:
            json.dump(memories_data, f, indent=2)

        with open(path / "feedback_history.json", "w") as f:
            json.dump(self.feedback_history, f, indent=2)

    def load(self, path: Path):
        """Load model from disk."""
        path = Path(path)

        with open(path / "memories.json", "r") as f:
            memories_data = json.load(f)

        self.memories = {}
        for mem_id, data in memories_data.items():
            cot_steps = [
                CoTStep(
                    step_id=step["step_id"],
                    reasoning=step["reasoning"],
                    memory_ids=step["memory_ids"],
                    explanation=step["explanation"],
                    confidence=step["confidence"],
                    attention_weights=step.get("attention_weights", {})
                )
                for step in data.get("cot_steps", [])
            ]

            self.memories[mem_id] = ExplainableCollaborativeMemory(
                id=mem_id,
                text=data["text"],
                embedding=np.array(data["embedding"]) if data.get("embedding") else None,
                source=MemorySource(data.get("source", "collaborative")),
                explanation=data.get("explanation"),
                relevance_score=data.get("relevance_score", 0.0),
                human_contributions=data.get("human_contributions", []),
                ai_suggestions=data.get("ai_suggestions", []),
                feedback_score=data.get("feedback_score", 0.0),
                iteration_count=data.get("iteration_count", 0),
                cot_steps=cot_steps,
                metadata=data.get("metadata")
            )

        if (path / "feedback_history.json").exists():
            with open(path / "feedback_history.json", "r") as f:
                self.feedback_history = json.load(f)
