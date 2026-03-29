"""
Bloom filter for fast membership testing in memory retrieval.
Provides O(1) membership checks with configurable false positive rate.
"""

import numpy as np
import mmh3  # MurmurHash3
from typing import List, Set, Optional
from bitarray import bitarray


class BloomFilter:
    """
    Bloom filter for fast membership testing.
    Used for checking if a memory item exists before retrieval.
    """
    
    def __init__(
        self,
        capacity: int,
        error_rate: float = 0.01,
        random_seed: int = 42
    ):
        """
        Initialize Bloom filter.
        
        Args:
            capacity: Expected number of items
            error_rate: Desired false positive rate
            random_seed: Random seed for hash functions
        """
        self.capacity = capacity
        self.error_rate = error_rate
        
        # Calculate optimal parameters
        # m = -n * ln(p) / (ln(2)^2)
        # k = (m/n) * ln(2)
        import math
        m = -capacity * math.log(error_rate) / (math.log(2) ** 2)
        k = (m / capacity) * math.log(2)
        
        self.size = int(m)
        self.n_hashes = int(k)
        self.random_seed = random_seed
        
        # Initialize bit array
        self.bit_array = bitarray(self.size)
        self.bit_array.setall(0)
        
        self.count = 0  # Number of items added
    
    def add(self, item: str):
        """
        Add an item to the Bloom filter.
        
        Args:
            item: Item to add (string representation)
        """
        for i in range(self.n_hashes):
            hash_value = self._hash(item, i)
            self.bit_array[hash_value] = 1
        
        self.count += 1
    
    def add_batch(self, items: List[str]):
        """Add multiple items."""
        for item in items:
            self.add(item)
    
    def contains(self, item: str) -> bool:
        """
        Check if item might be in the filter.
        
        Args:
            item: Item to check
            
        Returns:
            True if item might be present (may be false positive),
            False if item is definitely not present
        """
        for i in range(self.n_hashes):
            hash_value = self._hash(item, i)
            if not self.bit_array[hash_value]:
                return False
        return True
    
    def _hash(self, item: str, seed_offset: int) -> int:
        """
        Hash function for Bloom filter.
        
        Args:
            item: Item to hash
            seed_offset: Offset for different hash functions
            
        Returns:
            Hash value in [0, size)
        """
        seed = self.random_seed + seed_offset
        hash_value = mmh3.hash(item, seed=seed, signed=False)
        return hash_value % self.size
    
    def get_false_positive_rate(self) -> float:
        """
        Get current false positive rate.
        
        Returns:
            Current false positive rate
        """
        if self.count == 0:
            return 0.0
        
        import math
        # (1 - e^(-k*n/m))^k
        ratio = self.n_hashes * self.count / self.size
        fpr = (1 - math.exp(-ratio)) ** self.n_hashes
        return fpr
    
    def clear(self):
        """Clear the Bloom filter."""
        self.bit_array.setall(0)
        self.count = 0
