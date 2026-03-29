"""Re-exported from shared/bloom_filter.py — single source of truth."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from shared.bloom_filter import BloomFilter  # noqa: F401
__all__ = ["BloomFilter"]

