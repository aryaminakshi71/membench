"""
Embedding encoder for memory retrieval.
Uses sentence-transformers when available and falls back to deterministic hash embeddings.
"""

import hashlib
import os
import re
import warnings
from typing import List, Optional, Union

import numpy as np
import torch
import torch.nn as nn

from utils.device import default_device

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


class EmbeddingEncoder(nn.Module):
    """Encoder for converting text to embeddings."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-large-en-v1.5",
        device: Optional[str] = None,
        normalize: bool = True,
    ):
        super().__init__()

        self.model_name = model_name
        self.normalize = normalize

        if not hasattr(torch, "compiler"):
            class _CompilerShim:
                @staticmethod
                def is_compiling() -> bool:
                    return False
            torch.compiler = _CompilerShim()  # type: ignore[attr-defined]

        self.device = device or self._choose_device()
        self.model = None
        self._fallback = False
        self.embedding_dim = 1024

        self._load_model()

    def _choose_device(self) -> str:
        env = os.getenv("LLMRESEARCH_DEVICE")
        if env:
            return env
        use_cuda = os.getenv("LLMRESEARCH_USE_CUDA", "0").lower() in ("1", "true", "yes")
        if use_cuda:
            return default_device()
        return "cpu"

    def _load_model(self) -> None:
        if SentenceTransformer is None:
            self._fallback = True
            return
        try:
            print(f"Loading embedding model: {self.model_name} on {self.device}")
            self.model = SentenceTransformer(self.model_name, device=self.device)
            self.embedding_dim = int(self.model.get_sentence_embedding_dimension())
            self._fallback = False
        except Exception as e:
            print(f"Warning: failed to load {self.model_name} on {self.device}: {e}")
            # Try fallback model
            fallback_model = "BAAI/bge-large-en-v1.5"
            try:
                self.model = SentenceTransformer(fallback_model, device=self.device)
                self.embedding_dim = int(self.model.get_sentence_embedding_dimension())
                print(f"Successfully loaded fallback model: {fallback_model}")
                self._fallback = False
            except Exception as e2:
                print(f"Warning: failed to load fallback model {fallback_model}: {e2}")
                self.model = None
                self._fallback = True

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

    def _encode_hash(self, texts: List[str]) -> np.ndarray:
        self._fallback = True
        return np.vstack([self._hash_embed(t) for t in texts]).astype(np.float32)

    def encode(
        self,
        texts: Union[str, List[str]],
        batch_size: int = 32,
        show_progress: bool = False,
    ) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]

        if self.model is not None:
            try:
                embeddings = self.model.encode(
                    texts,
                    batch_size=batch_size,
                    show_progress_bar=show_progress,
                    normalize_embeddings=self.normalize,
                    convert_to_numpy=True,
                )
                return np.asarray(embeddings, dtype=np.float32)
            except RuntimeError as e:
                if "out of memory" in str(e).lower() and str(self.device).startswith("cuda"):
                    self.device = "cpu"
                    self._load_model()
                    if self.model is not None:
                        embeddings = self.model.encode(
                            texts,
                            batch_size=max(1, min(batch_size, 8)),
                            show_progress_bar=show_progress,
                            normalize_embeddings=self.normalize,
                            convert_to_numpy=True,
                        )
                        return np.asarray(embeddings, dtype=np.float32)
            except Exception:
                pass

        return self._encode_hash(texts)

    def forward(self, texts: Union[str, List[str]]) -> torch.Tensor:
        embeddings = self.encode(texts)
        return torch.from_numpy(embeddings).to(self.device)

    def get_embedding_dim(self) -> int:
        return int(self.embedding_dim)
