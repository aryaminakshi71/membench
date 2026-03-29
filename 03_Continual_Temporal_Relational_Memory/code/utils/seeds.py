"""
Random seed utilities for reproducible experiments.
"""

import numpy as np
import random
import torch
import faiss


def set_seed(seed: int = 42):
    """
    Set random seeds for reproducibility across all libraries.

    Args:
        seed: Random seed to set
    """
    # Python random
    random.seed(seed)

    # NumPy
    np.random.seed(seed)

    # PyTorch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    # FAISS uses numpy random state, already set above
    # Note: faiss.set_seed() doesn't exist in most FAISS versions
    try:
        faiss.set_seed(seed)
    except AttributeError:
        pass  # Expected - FAISS doesn't have set_seed() in current versions

    # Hashlib for deterministic behavior
    import os
    os.environ['PYTHONHASHSEED'] = str(seed)


def get_seed() -> int:
    """Get current random seed."""
    return int(np.random.randint(0, 2**32 - 1))


class SeedContext:
    """
    Context manager for temporarily setting a random seed.
    """

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.old_state = None

    def __enter__(self):
        self.old_state = {
            'random': random.getstate(),
            'np_random': np.random.get_state(),
            'torch_random': torch.random.get_rng_state() if hasattr(torch.random, 'get_rng_state') else None,
        }
        set_seed(self.seed)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        # Restore old state
        random.setstate(self.old_state['random'])
        np.random.set_state(self.old_state['np_random'])
        if self.old_state['torch_random'] is not None:
            torch.random.set_rng_state(self.old_state['torch_random'])
