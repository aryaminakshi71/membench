"""
Device selection helpers that avoid noisy CUDA initialization warnings on misconfigured nodes.
"""

from __future__ import annotations

import warnings
from typing import Optional

import torch


def cuda_available_safely() -> bool:
    """Return True only when CUDA can be queried without surfacing cluster noise."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="CUDA initialization: CUDA unknown error.*",
            category=UserWarning,
        )
        try:
            return bool(torch.cuda.is_available())
        except Exception:
            return False


def default_device(requested: Optional[str] = None) -> str:
    """Resolve a stable torch device string."""
    if requested:
        return requested
    return "cuda" if cuda_available_safely() else "cpu"
