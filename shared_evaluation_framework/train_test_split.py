"""
Train/Test Split for Memory Retrieval Evaluation.
This module provides proper train/test split functionality to avoid data leakage.
"""

import numpy as np
from typing import List, Tuple, Dict, Any, Optional
from collections import defaultdict


def train_test_split_memories(
    memories: List[Tuple[str, Any]],
    test_split_ratio: float = 0.1,
    test_query_count: Optional[int] = None,
    random_seed: int = 42,
    stratify_by_dataset: Optional[Dict[str, List]] = None
) -> Tuple[List[Tuple[str, Any]], List[Tuple[str, Any]]]:
    """
    Split memories into train (for database) and test (for queries).
    
    This ensures test queries are NOT in the database, avoiding data leakage.
    
    Args:
        memories: List of (memory_id, text) tuples
        test_split_ratio: Fraction of memories to use as test queries
        test_query_count: Maximum number of test queries (if None, use ratio)
        random_seed: Random seed for reproducibility
        stratify_by_dataset: Optional dict mapping dataset names to memories
        
    Returns:
        Tuple of (train_memories, test_memories)
    """
    np.random.seed(random_seed)
    
    if stratify_by_dataset is not None:
        train_memories = []
        test_memories = []
        
        for dataset_name, dataset_memories in stratify_by_dataset.items():
            n_total = len(dataset_memories)
            n_test = max(1, int(n_total * test_split_ratio))
            if test_query_count is not None:
                n_test = min(n_test, test_query_count)
            n_test = min(n_test, n_total - 1)
            
            indices = np.random.permutation(n_total)
            test_indices = indices[:n_test]
            train_indices = indices[n_test:]
            
            for idx in test_indices:
                test_memories.append(dataset_memories[idx])
            for idx in train_indices:
                train_memories.append(dataset_memories[idx])
        
        return train_memories, test_memories
    else:
        n_total = len(memories)
        n_test = max(1, int(n_total * test_split_ratio))
        if test_query_count is not None:
            n_test = min(n_test, test_query_count)
        n_test = min(n_test, n_total - 1)
        
        indices = np.random.permutation(n_total)
        test_indices = indices[:n_test]
        train_indices = indices[n_test:]
        
        train_memories = [memories[i] for i in train_indices]
        test_memories = [memories[i] for i in test_indices]
        
        return train_memories, test_memories


def prepare_evaluation_split(
    all_memories: List[Tuple[str, Any]],
    memory_to_dataset: Dict[str, str],
    test_split_ratio: float = 0.1,
    test_queries_per_dataset: int = 10,
    random_seed: int = 42
) -> Tuple[
    List[Tuple[str, Any]],  # train_memories (for database)
    List[Tuple[str, Any]],  # test_memories (for queries)
    Dict[str, str]         # updated memory_to_dataset
]:
    """
    Prepare proper train/test split for evaluation.
    
    This ensures:
    1. Test queries come from held-out memories NOT in the database
    2. Each dataset has proportional representation in test set
    
    Args:
        all_memories: List of (memory_id, text) tuples
        memory_to_dataset: Mapping of memory_id to dataset name
        test_split_ratio: Fraction of each dataset to use as test
        test_queries_per_dataset: Max test queries per dataset
        random_seed: Random seed
        
    Returns:
        Tuple of (train_memories, test_memories, updated_memory_to_dataset)
    """
    memories_by_dataset = defaultdict(list)
    for mem_id, text in all_memories:
        dataset_name = memory_to_dataset.get(mem_id, "unknown")
        memories_by_dataset[dataset_name].append((mem_id, text))
    
    train_memories = []
    test_memories = []
    new_memory_to_dataset = {}
    
    for dataset_name, dataset_memories in memories_by_dataset.items():
        n_total = len(dataset_memories)
        n_test = max(1, int(n_total * test_split_ratio))
        n_test = min(n_test, test_queries_per_dataset, n_total - 1)
        
        indices = np.random.permutation(n_total)
        test_idx = indices[:n_test]
        train_idx = indices[n_test:]
        
        for idx in test_idx:
            mem_id, text = dataset_memories[idx]
            test_memories.append((mem_id, text))
            new_memory_to_dataset[mem_id] = dataset_name
        
        for idx in train_idx:
            mem_id, text = dataset_memories[idx]
            train_memories.append((mem_id, text))
            new_memory_to_dataset[mem_id] = dataset_name
    
    return train_memories, test_memories, new_memory_to_dataset


def generate_ground_truth_without_leakage(
    train_memories: List[Tuple[str, Any]],
    test_memories: List[Tuple[str, Any]],
    encoder: Any,
    k: int = 10
) -> Tuple[List[List[str]], List[str]]:
    """
    Generate ground truth for test queries using ONLY train memories.
    
    This is the CORRECT way to generate ground truth - the test queries
    should find relevant memories from the train set (database), NOT themselves.
    
    Args:
        train_memories: Memories in the database (train set)
        test_memories: Held-out memories used as test queries
        encoder: Embedding encoder
        k: Number of top results to retrieve
        
    Returns:
        Tuple of (ground_truth_list, test_queries)
    """
    import faiss
    
    train_texts = [text for _, text in train_memories]
    train_ids = [mem_id for mem_id, _ in train_memories]
    
    train_embeddings = encoder.encode(train_texts)
    train_embeddings = train_embeddings.astype('float32')
    faiss.normalize_L2(train_embeddings)
    
    index = faiss.IndexFlatIP(train_embeddings.shape[1])
    index.add(train_embeddings)
    
    test_texts = [text for _, text in test_memories]
    test_queries = [text[:200] if len(text) > 200 else text for text in test_texts]
    
    test_embeddings = encoder.encode(test_queries)
    test_embeddings = test_embeddings.astype('float32')
    faiss.normalize_L2(test_embeddings)
    
    ground_truth = []
    for test_emb in test_embeddings:
        query_emb = test_emb.reshape(1, -1)
        distances, indices = index.search(query_emb, k)
        gt = [train_ids[idx] for idx in indices[0] if idx < len(train_ids)]
        ground_truth.append(gt)
    
    return ground_truth, test_queries
