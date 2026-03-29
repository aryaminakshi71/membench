"""
Utility functions for MemBench: Comprehensive Memory Evaluation
"""

from .data_loader import load_dataset_from_path, prepare_memories, load_hf_dataset, prepare_qa_dataset, prepare_retrieval_dataset
from .logger import setup_logger
from .config_loader import load_config, get_config_value
from .encoder import EmbeddingEncoder

# Compatibility aliases
load_dataset = load_dataset_from_path

__all__ = [
    'load_dataset', 'load_dataset_from_path', 'prepare_memories',
    'load_hf_dataset', 'prepare_qa_dataset', 'prepare_retrieval_dataset',
    'setup_logger', 'load_config', 'get_config_value', 'EmbeddingEncoder'
]
