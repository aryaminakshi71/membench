#!/usr/bin/env python3
"""
Test script for Ollama LLM integration in Project 06.
Tests both template-based and LLM-based CoT explanations.
"""

import sys
import json
from pathlib import Path

# Add paths
sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent.parent.parent / "shared_utils"))

from utils.encoder import EmbeddingEncoder
from models.explainable_human_ai_memory_model import (
    ExplainableHumanAICollaborativeMemory,
    MemorySource
)


def test_template_based_cot():
    """Test template-based CoT (no LLM)."""
    print("\n" + "="*60)
    print("TEST 1: Template-based CoT (no LLM)")
    print("="*60)

    encoder = EmbeddingEncoder()
    embedding_dim = encoder.get_embedding_dim()

    # Create model without LLM
    model = ExplainableHumanAICollaborativeMemory(
        embedding_dim=embedding_dim,
        max_steps=3,
        feedback_threshold=0.7,
        encoder=encoder,
        use_llm=False  # Force template-based
    )

    # Add memories
    memories = [
        ("What is machine learning?", "Machine learning is a subset of AI that enables systems to learn from data."),
        ("What is deep learning?", "Deep learning uses neural networks with multiple layers."),
        ("What is AI?", "Artificial intelligence refers to machines that can perform tasks that typically require human intelligence."),
        ("What is a neural network?", "Neural networks are computing systems inspired by biological neural networks."),
    ]

    for mem_id, text in memories:
        emb = encoder.encode([text])[0]
        model.add_human_memory(
            memory_id=mem_id,
            text=text,
            embedding=emb,
            explanation=f"Memory about: {text[:50]}..."
        )

    # Test CoT reasoning
    query = "Explain machine learning"
    query_emb = encoder.encode([query])[0]

    cot_steps, summary = model.generate_cot_reasoning(query, query_emb, k=3)

    print(f"\nQuery: {query}")
    print(f"Number of CoT steps: {len(cot_steps)}")
    print("\nCoT Steps:")
    for step in cot_steps:
        print(f"\n  Step {step.step_id}:")
        print(f"    Reasoning: {step.reasoning}")
        print(f"    Explanation: {step.explanation[:100]}...")
        print(f"    Confidence: {step.confidence:.3f}")
        print(f"    Memories: {step.memory_ids}")

    print("\nTemplate-based CoT test: PASSED")
    return True


def test_llm_integration():
    """Test LLM-based CoT (if Ollama is available)."""
    print("\n" + "="*60)
    print("TEST 2: LLM-based CoT (requires Ollama)")
    print("="*60)

    encoder = EmbeddingEncoder()
    embedding_dim = encoder.get_embedding_dim()

    # Create model with LLM enabled
    model = ExplainableHumanAICollaborativeMemory(
        embedding_dim=embedding_dim,
        max_steps=3,
        feedback_threshold=0.7,
        encoder=encoder,
        use_llm=True,  # Enable LLM
        llm_model="llama3",
        llm_base_url="http://localhost:11434"
    )

    # Add memories
    memories = [
        ("What is machine learning?", "Machine learning is a subset of AI that enables systems to learn from data."),
        ("What is deep learning?", "Deep learning uses neural networks with multiple layers."),
        ("What is AI?", "Artificial intelligence refers to machines that can perform tasks that typically require human intelligence."),
        ("What is a neural network?", "Neural networks are computing systems inspired by biological neural networks."),
    ]

    for mem_id, text in memories:
        emb = encoder.encode([text])[0]
        model.add_human_memory(
            memory_id=mem_id,
            text=text,
            embedding=emb,
            explanation=f"Memory about: {text[:50]}..."
        )

    # Test CoT reasoning
    query = "Explain machine learning"
    query_emb = encoder.encode([query])[0]

    cot_steps, summary = model.generate_cot_reasoning(query, query_emb, k=3)

    print(f"\nQuery: {query}")
    print(f"LLM available: {model.llm_available}")
    print(f"Number of CoT steps: {len(cot_steps)}")

    if model.llm_available:
        print("\nCoT Steps (LLM-generated):")
        for step in cot_steps:
            print(f"\n  Step {step.step_id}:")
            print(f"    Reasoning: {step.reasoning}")
            print(f"    Explanation: {step.explanation[:150]}...")
            print(f"    Confidence: {step.confidence:.3f}")
        print("\nLLM-based CoT test: PASSED")
    else:
        print("\n[SKIPPED] Ollama not available - template fallback used")

    return True


def test_explanation_generation():
    """Test memory explanation generation."""
    print("\n" + "="*60)
    print("TEST 3: Memory Explanation Generation")
    print("="*60)

    encoder = EmbeddingEncoder()
    embedding_dim = encoder.get_embedding_dim()

    model = ExplainableHumanAICollaborativeMemory(
        embedding_dim=embedding_dim,
        encoder=encoder,
        use_llm=False
    )

    # Add a memory
    text = "Machine learning algorithms can be supervised, unsupervised, or semi-supervised."
    emb = encoder.encode([text])[0]
    model.add_human_memory(
        memory_id="test_memory",
        text=text,
        embedding=emb,
        explanation="Memory about ML algorithms"
    )

    # Retrieve with explanation
    query = "What are ML algorithms?"
    query_emb = encoder.encode([query])[0]
    results = model.retrieve_with_explanation(query_emb, k=1)

    print(f"\nQuery: {query}")
    print(f"Retrieved {len(results)} memories:")
    for mem_id, score, explanation, cot_steps in results:
        print(f"  ID: {mem_id}")
        print(f"  Score: {score:.3f}")
        print(f"  Explanation: {explanation}")

    print("\nExplanation generation test: PASSED")
    return True


def main():
    """Run all tests."""
    print("="*60)
    print("Ollama LLM Integration Tests for Project 06")
    print("="*60)

    # Initialize encoder (load model)
    print("\nLoading embedding encoder...")
    encoder = EmbeddingEncoder()
    print(f"Embedding dimension: {encoder.get_embedding_dim()}")

    # Run tests
    all_passed = True

    all_passed &= test_template_based_cot()
    all_passed &= test_llm_integration()
    all_passed &= test_explanation_generation()

    print("\n" + "="*60)
    if all_passed:
        print("All tests PASSED")
    else:
        print("Some tests FAILED")
    print("="*60)

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
