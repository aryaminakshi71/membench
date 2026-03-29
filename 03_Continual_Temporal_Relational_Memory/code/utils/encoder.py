"""
Embedding encoder utilities with robust fallback when sentence-transformers is unavailable.
"""

from __future__ import annotations

import hashlib
import os
import re
import warnings
from typing import List, Optional

import numpy as np

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
warnings.filterwarnings(
    "ignore",
    message=r"`resume_download` is deprecated.*",
    category=FutureWarning,
)

try:
    from sentence_transformers import SentenceTransformer  # type: ignore
except Exception:  # pragma: no cover
    SentenceTransformer = None  # type: ignore


class EmbeddingEncoder:
    """Encodes text to embeddings."""

    def __init__(self, model_name: str = "BAAI/bge-large-en-v1.5", device: Optional[str] = None):
        self.model_name = model_name
        self.device = device or self._choose_device()
        self._fallback = False

        self.model = None
        self.embedding_dim = 1024

        if SentenceTransformer is not None:
            try:
                self.model = SentenceTransformer(model_name, device=self.device)
                self.embedding_dim = int(self.model.get_sentence_embedding_dimension())
            except Exception as e:
                print(f"Warning: failed to load {model_name}: {e}")
                # Try fallback model
                fallback_model = "BAAI/bge-large-en-v1.5"
                try:
                    self.model = SentenceTransformer(fallback_model, device=self.device)
                    self.embedding_dim = int(self.model.get_sentence_embedding_dimension())
                    print(f"Successfully loaded fallback model: {fallback_model}")
                except Exception as e2:
                    print(f"Warning: failed to load fallback model {fallback_model}: {e2}")
                    self.model = None
                    self._fallback = True
        else:
            self._fallback = True

    def _choose_device(self) -> str:
        env = os.getenv("LLMRESEARCH_DEVICE")
        if env:
            return env
        use_cuda = os.getenv("LLMRESEARCH_USE_CUDA", "0").lower() in ("1", "true", "yes")
        if use_cuda:
            try:
                import torch  # type: ignore

                if torch.cuda.is_available():
                    return "cuda"
            except Exception:
                pass
        return "cpu"

    def _hash_embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.embedding_dim, dtype=np.float32)
        tokens = re.findall(r"\w+", str(text).lower())
        if not tokens:
            return vec

        for tok in tokens:
            h = hashlib.sha256(tok.encode("utf-8", errors="ignore")).digest()
            idx = int.from_bytes(h[:4], "little", signed=False) % self.embedding_dim
            sign = 1.0 if (h[4] & 1) else -1.0
            vec[idx] += sign

        norm = np.linalg.norm(vec) + 1e-8
        return vec / norm

    def encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Encode texts to embeddings."""
        if self.model is not None:
            try:
                embeddings = self.model.encode(texts, batch_size=batch_size, show_progress_bar=False)
                return np.asarray(embeddings, dtype=np.float32)
            except RuntimeError as e:
                msg = str(e).lower()
                if "out of memory" in msg and str(self.device).startswith("cuda"):
                    self.device = "cpu"
                    self.model = SentenceTransformer(self.model_name, device=self.device) if SentenceTransformer else None
                    if self.model is not None:
                        embs = self.model.encode(texts, batch_size=max(1, min(batch_size, 8)), show_progress_bar=False)
                        return np.asarray(embs, dtype=np.float32)
                # fallback to hashing below
            except Exception:
                # fallback to hashing below
                pass

        self._fallback = True
        return np.vstack([self._hash_embed(t) for t in texts]).astype(np.float32)

    def encode_single(self, text: str) -> np.ndarray:
        """Encode single text."""
        return self.encode([text])[0]

    def get_embedding_dim(self) -> int:
        """Get embedding dimension."""
        return int(self.embedding_dim)
