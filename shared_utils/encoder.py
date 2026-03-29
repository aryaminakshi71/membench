"""
Embedding encoder utilities
"""

import os
import warnings
import numpy as np

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
warnings.filterwarnings(
    "ignore",
    message=r"`resume_download` is deprecated.*",
    category=FutureWarning,
)

from sentence_transformers import SentenceTransformer
from typing import List, Optional


class EmbeddingEncoder:
    """Encodes text to embeddings."""
    
    def __init__(self, model_name: str = "BAAI/bge-large-en-v1.5", device: Optional[str] = None):
        self.model_name = model_name
        self.device = device or self._choose_device()

        # Compatibility shim: some upstream libs expect torch.compiler to exist.
        try:
            import torch  # type: ignore
            if not hasattr(torch, "compiler"):
                class _CompilerShim:
                    @staticmethod
                    def is_compiling() -> bool:
                        return False
                torch.compiler = _CompilerShim()  # type: ignore[attr-defined]
        except Exception:
            pass

        # Try to load model with fallback
        try:
            self.model = SentenceTransformer(model_name, device=self.device)
            self.embedding_dim = self.model.get_sentence_embedding_dimension()
        except Exception as e:
            print(f"Warning: failed to load {model_name}: {e}")
            # Try fallback model
            fallback_model = "BAAI/bge-large-en-v1.5"
            try:
                self.model = SentenceTransformer(fallback_model, device=self.device)
                self.embedding_dim = self.model.get_sentence_embedding_dimension()
                print(f"Successfully loaded fallback model: {fallback_model}")
            except Exception as e2:
                print(f"Warning: failed to load fallback model {fallback_model}: {e2}")
                raise RuntimeError(f"Could not load any embedding model")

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
    
    def encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Encode texts to embeddings."""
        try:
            embeddings = self.model.encode(texts, batch_size=batch_size, show_progress_bar=False)
            return embeddings
        except RuntimeError as e:
            # Graceful fallback for oversubscribed GPUs on clusters.
            msg = str(e).lower()
            if "out of memory" in msg and str(self.device).startswith("cuda"):
                self.device = "cpu"
                self.model = SentenceTransformer(self.model_name, device=self.device)
                return self.model.encode(texts, batch_size=max(1, min(batch_size, 8)), show_progress_bar=False)
            raise
    
    def encode_single(self, text: str) -> np.ndarray:
        """Encode single text."""
        return self.encode([text])[0]
    
    def get_embedding_dim(self) -> int:
        """Get embedding dimension."""
        return self.embedding_dim
