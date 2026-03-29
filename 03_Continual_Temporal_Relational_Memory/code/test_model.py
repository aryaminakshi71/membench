#!/usr/bin/env python3
"""
Simple test script to verify the model works.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from models.memory_model import HierarchicalUncertaintyMemoryModel
from utils.config_loader import load_config
from utils.logger import setup_logger


def test_basic_functionality():
    """Test basic model functionality."""
    logger = setup_logger("test")
    logger.info("Testing basic model functionality...")
    
    # Load config
    try:
        config = load_config("code/config.yaml")
    except FileNotFoundError:
        logger.warning("Config file not found, using defaults")
        config = {}
    
    # Initialize model
    logger.info("Initializing model...")
    model = HierarchicalUncertaintyMemoryModel(
        embedding_model=config.get("models", {}).get("embedding", "BAAI/bge-large-en-v1.5"),
        n_pyramid_levels=3,  # Smaller for testing
        use_lsh=True,
        use_bloom=True,
        config=config
    )
    
    # Add some test memories
    logger.info("Adding test memories...")
    memories = [
        ("mem_1", "The capital of France is Paris."),
        ("mem_2", "Python is a programming language."),
        ("mem_3", "Machine learning uses algorithms to learn from data."),
        ("mem_4", "The Earth orbits around the Sun."),
        ("mem_5", "Water boils at 100 degrees Celsius at sea level."),
    ]
    
    model.add_memories_batch(memories, compute_uncertainty=True)
    
    # Build index
    logger.info("Building index...")
    model.build_index(abstraction_method="clustering", fit_uncertainty=True)
    
    # Test retrieval
    logger.info("Testing retrieval...")
    query = "What is the capital of France?"
    results = model.retrieve(query, k=3)
    
    logger.info(f"\nQuery: {query}")
    logger.info("Results:")
    for i, (mem_id, similarity, uncertainty) in enumerate(results, 1):
        memory = model.get_memory(mem_id)
        logger.info(f"  {i}. {mem_id}: similarity={similarity:.4f}, uncertainty={uncertainty:.4f}")
        logger.info(f"     Text: {memory.text}")
    
    # Get statistics
    stats = model.get_statistics()
    logger.info(f"\nModel statistics:")
    for key, value in stats.items():
        logger.info(f"  {key}: {value}")
    
    logger.info("\n✓ Basic functionality test passed!")
    return True


if __name__ == "__main__":
    # Check for required dependencies first
    try:
        import torch
    except ImportError:
        print("\n❌ ERROR: PyTorch is not installed!")
        print("Please run: pip install -r requirements.txt")
        sys.exit(1)
    
    try:
        import sentence_transformers
    except ImportError:
        print("\n❌ ERROR: sentence-transformers is not installed!")
        print("Please run: pip install -r requirements.txt")
        sys.exit(1)
    
    try:
        import faiss
    except ImportError:
        print("\n❌ ERROR: FAISS is not installed!")
        print("Please run: pip install -r requirements.txt")
        sys.exit(1)
    
    print("✓ All required dependencies found!")
    print("Starting test...\n")
    
    try:
        test_basic_functionality()
        print("\n✅ All tests passed!")
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
