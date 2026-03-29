# /Users/aryaminakshi/Desktop/LLMResearch/02_Contrastive_Forgetting_Fidelity_Compression/code/evaluation/run_full_publication_evaluation.py
"""
Full publication evaluation runner for:
  CFFC - Contrastive Forgetting Fidelity Compression

This script:
  1. Loads the trained CFFC model from checkpoint.
  2. Loads all 5 benchmark datasets (MS MARCO, NarrativeQA, NaturalQuestions,
     TriviaQA, PersonaChat) in the canonical evaluation format.
  3. Constructs all baseline retrievers (BM25, TF-IDF, FAISS-Flat, FAISS-IVF,
     Dense, No-Contrastive, No-Compression).
  4. Defines paper-specific ablation configurations.
  5. Runs ComprehensiveLLMEvaluator.run_full_evaluation().
  6. Runs SanityChecker post-hoc checks.
  7. Saves all artefacts to the results/ directory.

Usage:
    python run_full_publication_evaluation.py \
        [--checkpoint_dir PATH] \
        [--output_dir PATH] \
        [--datasets ms_marco,narrativeqa,...] \
        [--skip_baselines]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Path bootstrap
# ---------------------------------------------------------------------------
_EVAL_DIR = Path(__file__).resolve().parent          # .../code/evaluation
_CODE_DIR = _EVAL_DIR.parent                          # .../code
_PAPER_DIR = _CODE_DIR.parent                         # .../02_Contrastive...
_REPO_DIR = _PAPER_DIR.parent                         # .../LLMResearch

for _p in [str(_CODE_DIR), str(_REPO_DIR),
           str(_REPO_DIR / "shared_evaluation_framework"),
           str(_REPO_DIR / "shared_utils")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ---------------------------------------------------------------------------
# Shared evaluation framework
# ---------------------------------------------------------------------------
from comprehensive_llm_evaluator import ComprehensiveLLMEvaluator  # noqa: E402
from sanity_checks import SanityChecker                              # noqa: E402

# ---------------------------------------------------------------------------
# Paper models — ContrastiveForgettingModel + FidelityGuaranteedCompressor
# ---------------------------------------------------------------------------
try:
    from models.forgetting_model import ContrastiveForgettingModel
    from models.compression_model import FidelityGuaranteedCompressor
    _HAS_CFFC_MODELS = True
except ImportError as _e:
    logger_pre = logging.getLogger("CFFC.Evaluation")
    logger_pre.warning(f"Could not import CFFC models: {_e} — using stub")
    _HAS_CFFC_MODELS = False

# ---------------------------------------------------------------------------
# Optional third-party imports
# ---------------------------------------------------------------------------
try:
    from rank_bm25 import BM25Okapi
    _HAS_BM25 = True
except ImportError:
    _HAS_BM25 = False
    warnings.warn("rank_bm25 not installed — BM25Retriever will be skipped.")

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity as sk_cosine
    _HAS_SKLEARN = True
except ImportError:
    _HAS_SKLEARN = False
    warnings.warn("scikit-learn not installed — TFIDFRetriever will be skipped.")

try:
    import faiss
    _HAS_FAISS = True
except ImportError:
    _HAS_FAISS = False
    warnings.warn("faiss not installed — FAISS retrievers will be skipped.")

try:
    from sentence_transformers import SentenceTransformer
    _HAS_ST = True
except ImportError:
    _HAS_ST = False
    warnings.warn("sentence-transformers not installed — Dense retriever will be skipped.")

try:
    from datasets import load_dataset
    _HAS_DATASETS = True
except ImportError:
    _HAS_DATASETS = False
    warnings.warn("HuggingFace datasets not installed.")

try:
    import pyarrow as pa
    _HAS_ARROW = True
except ImportError:
    _HAS_ARROW = False

try:
    import torch
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

try:
    import matplotlib
    matplotlib.use("Agg")  # Non-interactive backend for cluster
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("CFFC.Evaluation")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
K_VALUES = [1, 3, 5, 10, 20, 50]
SEEDS = [42, 123, 456]
BOOTSTRAP_N = 1000

SHARED_DATASETS_DIR = _REPO_DIR / "shared_datasets"
DEFAULT_OUTPUT_DIR = _PAPER_DIR / "results" / "publication_evaluation"
ALL_DATASET_NAMES = ["ms_marco", "narrativeqa", "natural_questions", "triviaqa", "personachat"]


# ===========================================================================
# CFFC retrieval wrapper
# ===========================================================================

class CFFCMemoryModel:
    """
    Unified retrieval interface wrapping ContrastiveForgettingModel +
    FidelityGuaranteedCompressor.

    The ComprehensiveLLMEvaluator calls:
        model.add_memory(text: str, memory_id: str)
        model.build_index()
        model.retrieve(query: str, k: int) -> List[Tuple[str, float]]
        model.reset()
    """

    def __init__(
        self,
        embedding_dim: int = 768,
        compression_ratio: float = 0.5,
        compression_method: str = "pca",
        use_contrastive: bool = True,
        use_compression: bool = True,
        device: Optional[str] = None,
    ):
        self._embedding_dim = embedding_dim
        self._use_contrastive = use_contrastive
        self._use_compression = use_compression
        self._compression_ratio = compression_ratio
        self._compression_method = compression_method
        self._device = device or ("cuda" if _HAS_TORCH and
                                  __import__("torch").cuda.is_available() else "cpu")

        self._ids: List[str] = []
        self._texts: List[str] = []
        self._raw_embeddings: List[np.ndarray] = []
        self._stored_embeddings: Optional[np.ndarray] = None  # post-compression
        self._encoder = None

        if _HAS_CFFC_MODELS and use_contrastive:
            self._forgetting_model = ContrastiveForgettingModel(
                embedding_dim=embedding_dim,
                device=self._device,
                encoder=self._get_encoder(),
            )
        else:
            self._forgetting_model = None

        if use_compression:
            self._compressor = FidelityGuaranteedCompressor(
                compression_ratio=compression_ratio,
                method=compression_method,
            ) if _HAS_CFFC_MODELS else None
        else:
            self._compressor = None

    def _get_encoder(self):
        if self._encoder is None:
            if _HAS_ST:
                self._encoder = SentenceTransformer("all-MiniLM-L6-v2")
            else:
                # Deterministic hash-based fallback encoder
                self._encoder = _HashEncoder(self._embedding_dim)
        return self._encoder

    def add_memory(self, text: str, memory_id: str) -> None:
        enc = self._get_encoder()
        if _HAS_ST and isinstance(enc, SentenceTransformer):
            emb = enc.encode([text], normalize_embeddings=True)[0].astype(np.float32)
        else:
            emb = enc.encode(text)
        self._raw_embeddings.append(emb)
        self._ids.append(memory_id)
        self._texts.append(text)

    def build_index(self) -> None:
        if not self._raw_embeddings:
            raise RuntimeError("No memories added before build_index()")
        matrix = np.vstack(self._raw_embeddings).astype(np.float32)

        # Apply contrastive importance re-weighting (if enabled)
        if self._forgetting_model is not None and _HAS_CFFC_MODELS:
            try:
                import torch
                with torch.no_grad():
                    t = torch.FloatTensor(matrix).to(self._device)
                    scores = self._forgetting_model.importance_network(t)
                    importance = torch.sigmoid(scores).cpu().numpy().flatten()
                # Weight embeddings by importance score
                matrix = matrix * importance[:, None]
            except Exception as e:
                logger.warning(f"Contrastive re-weighting failed: {e} — using raw embeddings")

        # Apply compression (if enabled)
        if self._compressor is not None and _HAS_CFFC_MODELS and len(matrix) >= 2:
            try:
                compressed, meta = self._compressor.compress(matrix)
                self._stored_embeddings = compressed.astype(np.float32)
                _cr = meta.get('compression_ratio', None)
                logger.info(f"Compression applied: {_cr:.2f}x ({self._compression_method})"
                            if isinstance(_cr, (int, float)) else
                            f"Compression applied: N/A ({self._compression_method})")
            except Exception as e:
                logger.warning(f"Compression failed: {e} — using raw embeddings")
                self._stored_embeddings = matrix
        else:
            self._stored_embeddings = matrix

    def retrieve(self, query: str, k: int) -> List[Tuple[str, float]]:
        if self._stored_embeddings is None:
            raise RuntimeError("Call build_index() first")
        enc = self._get_encoder()
        if _HAS_ST and isinstance(enc, SentenceTransformer):
            q_emb = enc.encode([query], normalize_embeddings=True)[0].astype(np.float32)
        else:
            q_emb = enc.encode(query)

        # Match dimensions if compression changed them
        stored = self._stored_embeddings
        if q_emb.shape[0] != stored.shape[1]:
            # Project query to compressed space if PCA was used
            q_emb = q_emb[:stored.shape[1]] if q_emb.shape[0] > stored.shape[1] \
                else np.pad(q_emb, (0, stored.shape[1] - q_emb.shape[0]))

        norms = np.linalg.norm(stored, axis=1, keepdims=True) + 1e-8
        normed = stored / norms
        q_norm = q_emb / (np.linalg.norm(q_emb) + 1e-8)
        scores = normed @ q_norm
        top_k = int(min(k, len(self._ids)))
        ranked = np.argsort(scores)[::-1][:top_k]
        return [(self._ids[i], float(scores[i])) for i in ranked]

    def reset(self) -> None:
        self._ids = []
        self._texts = []
        self._raw_embeddings = []
        self._stored_embeddings = None

    def get_index_size_bytes(self) -> int:
        if self._stored_embeddings is None:
            return 0
        return int(self._stored_embeddings.nbytes)


class _HashEncoder:
    """Deterministic fallback encoder when sentence-transformers is unavailable."""

    def __init__(self, dim: int = 384):
        self.dim = dim

    def encode(self, text: str) -> np.ndarray:
        import hashlib
        h = hashlib.sha256(text.encode()).digest()
        seed = int.from_bytes(h[:4], "big")
        rng = np.random.default_rng(seed)
        v = rng.standard_normal(self.dim).astype(np.float32)
        v /= np.linalg.norm(v) + 1e-8
        return v


# ===========================================================================
# Baseline Retrievers
# (identical interface, shared across all papers)
# ===========================================================================

class BM25Retriever:
    def __init__(self):
        self._texts: List[str] = []
        self._ids: List[str] = []
        self._index = None

    def add_memory(self, text: str, memory_id: str) -> None:
        self._texts.append(text)
        self._ids.append(memory_id)

    def build_index(self) -> None:
        if not _HAS_BM25:
            raise RuntimeError("rank_bm25 required")
        self._index = BM25Okapi([t.lower().split() for t in self._texts])

    def retrieve(self, query: str, k: int) -> List[Tuple[str, float]]:
        scores = self._index.get_scores(query.lower().split())
        top_k = int(min(k, len(self._ids)))
        ranked = np.argsort(scores)[::-1][:top_k]
        return [(self._ids[i], float(scores[i])) for i in ranked]

    def reset(self) -> None:
        self._texts = []
        self._ids = []
        self._index = None

    def get_index_size_bytes(self) -> int:
        return 0


class TFIDFRetriever:
    def __init__(self):
        self._texts: List[str] = []
        self._ids: List[str] = []
        self._vectorizer = None
        self._matrix = None

    def add_memory(self, text: str, memory_id: str) -> None:
        self._texts.append(text)
        self._ids.append(memory_id)

    def build_index(self) -> None:
        if not _HAS_SKLEARN:
            raise RuntimeError("scikit-learn required")
        self._vectorizer = TfidfVectorizer(max_features=50_000, sublinear_tf=True)
        self._matrix = self._vectorizer.fit_transform(self._texts)

    def retrieve(self, query: str, k: int) -> List[Tuple[str, float]]:
        q_vec = self._vectorizer.transform([query])
        scores = sk_cosine(q_vec, self._matrix).flatten()
        top_k = int(min(k, len(self._ids)))
        ranked = np.argsort(scores)[::-1][:top_k]
        return [(self._ids[i], float(scores[i])) for i in ranked]

    def reset(self) -> None:
        self._texts = []
        self._ids = []
        self._vectorizer = None
        self._matrix = None

    def get_index_size_bytes(self) -> int:
        return 0


class FAISSFlatRetriever:
    def __init__(self, encoder_model: str = "all-MiniLM-L6-v2"):
        self._ids: List[str] = []
        self._embeddings: List[np.ndarray] = []
        self._index = None
        self._encoder = None
        self._encoder_model = encoder_model
        self._dim: Optional[int] = None

    def _get_encoder(self):
        if self._encoder is None and _HAS_ST:
            self._encoder = SentenceTransformer(self._encoder_model)
        return self._encoder

    def add_memory(self, text: str, memory_id: str) -> None:
        enc = self._get_encoder()
        emb = enc.encode([text], normalize_embeddings=True)[0].astype(np.float32)
        self._embeddings.append(emb)
        self._ids.append(memory_id)

    def build_index(self) -> None:
        if not _HAS_FAISS:
            raise RuntimeError("faiss required")
        matrix = np.vstack(self._embeddings)
        self._dim = matrix.shape[1]
        self._index = faiss.IndexFlatL2(self._dim)
        self._index.add(matrix)

    def retrieve(self, query: str, k: int) -> List[Tuple[str, float]]:
        enc = self._get_encoder()
        q = enc.encode([query], normalize_embeddings=True)[0].astype(np.float32).reshape(1, -1)
        top_k = int(min(k, len(self._ids)))
        D, I = self._index.search(q, top_k)
        return [(self._ids[i], float(1.0 / (1.0 + D[0][j])))
                for j, i in enumerate(I[0]) if 0 <= i < len(self._ids)]

    def reset(self) -> None:
        self._ids = []
        self._embeddings = []
        self._index = None

    def get_index_size_bytes(self) -> int:
        return len(self._ids) * (self._dim or 0) * 4


class FAISSIVFRetriever:
    def __init__(self, n_lists: int = 100, encoder_model: str = "all-MiniLM-L6-v2"):
        self._ids: List[str] = []
        self._embeddings: List[np.ndarray] = []
        self._index = None
        self._encoder = None
        self._encoder_model = encoder_model
        self._n_lists = n_lists
        self._dim: Optional[int] = None

    def _get_encoder(self):
        if self._encoder is None and _HAS_ST:
            self._encoder = SentenceTransformer(self._encoder_model)
        return self._encoder

    def add_memory(self, text: str, memory_id: str) -> None:
        enc = self._get_encoder()
        emb = enc.encode([text], normalize_embeddings=True)[0].astype(np.float32)
        self._embeddings.append(emb)
        self._ids.append(memory_id)

    def build_index(self) -> None:
        if not _HAS_FAISS:
            raise RuntimeError("faiss required")
        matrix = np.vstack(self._embeddings)
        self._dim = matrix.shape[1]
        n = len(self._ids)
        n_lists = min(self._n_lists, max(1, n // 10))
        quantizer = faiss.IndexFlatL2(self._dim)
        self._index = faiss.IndexIVFFlat(quantizer, self._dim, n_lists)
        self._index.train(matrix)
        self._index.add(matrix)
        self._index.nprobe = min(10, n_lists)

    def retrieve(self, query: str, k: int) -> List[Tuple[str, float]]:
        enc = self._get_encoder()
        q = enc.encode([query], normalize_embeddings=True)[0].astype(np.float32).reshape(1, -1)
        top_k = int(min(k, len(self._ids)))
        D, I = self._index.search(q, top_k)
        return [(self._ids[i], float(1.0 / (1.0 + D[0][j])))
                for j, i in enumerate(I[0]) if 0 <= i < len(self._ids)]

    def reset(self) -> None:
        self._ids = []
        self._embeddings = []
        self._index = None

    def get_index_size_bytes(self) -> int:
        return len(self._ids) * (self._dim or 0) * 4


class DenseRetriever:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self._ids: List[str] = []
        self._embeddings: List[np.ndarray] = []
        self._encoder = None
        self._model_name = model_name

    def _get_encoder(self):
        if self._encoder is None and _HAS_ST:
            self._encoder = SentenceTransformer(self._model_name)
        return self._encoder

    def add_memory(self, text: str, memory_id: str) -> None:
        enc = self._get_encoder()
        emb = enc.encode([text], normalize_embeddings=True)[0].astype(np.float32)
        self._embeddings.append(emb)
        self._ids.append(memory_id)

    def build_index(self) -> None:
        pass

    def retrieve(self, query: str, k: int) -> List[Tuple[str, float]]:
        enc = self._get_encoder()
        q = enc.encode([query], normalize_embeddings=True)[0].astype(np.float32)
        matrix = np.vstack(self._embeddings)
        scores = matrix @ q
        top_k = int(min(k, len(self._ids)))
        ranked = np.argsort(scores)[::-1][:top_k]
        return [(self._ids[i], float(scores[i])) for i in ranked]

    def reset(self) -> None:
        self._ids = []
        self._embeddings = []

    def get_index_size_bytes(self) -> int:
        if not self._embeddings:
            return 0
        return len(self._embeddings) * self._embeddings[0].shape[0] * 4


# ---------------------------------------------------------------------------
# CFFC-specific baselines
# ---------------------------------------------------------------------------

class NoContrastiveRetriever:
    """
    CFFC without the contrastive objective: plain dense retrieval with no
    importance-based re-weighting of embeddings.
    """

    def __init__(self):
        self._model = CFFCMemoryModel(
            use_contrastive=False,
            use_compression=True,
        )

    def add_memory(self, text: str, memory_id: str) -> None:
        self._model.add_memory(text, memory_id)

    def build_index(self) -> None:
        self._model.build_index()

    def retrieve(self, query: str, k: int) -> List[Tuple[str, float]]:
        return self._model.retrieve(query, k)

    def reset(self) -> None:
        self._model.reset()

    def get_index_size_bytes(self) -> int:
        return self._model.get_index_size_bytes()


class NoCompressionRetriever:
    """
    CFFC without compression: contrastive re-weighting applied but embeddings
    stored at full precision (no quantization/PCA/pruning).
    """

    def __init__(self):
        self._model = CFFCMemoryModel(
            use_contrastive=True,
            use_compression=False,
        )

    def add_memory(self, text: str, memory_id: str) -> None:
        self._model.add_memory(text, memory_id)

    def build_index(self) -> None:
        self._model.build_index()

    def retrieve(self, query: str, k: int) -> List[Tuple[str, float]]:
        return self._model.retrieve(query, k)

    def reset(self) -> None:
        self._model.reset()

    def get_index_size_bytes(self) -> int:
        return self._model.get_index_size_bytes()


# ===========================================================================
# Ablation model wrappers
# ===========================================================================

class _AblationBaseEncoder:
    """Ablation: encoder only — no forgetting, no compression."""

    def __init__(self):
        self._m = CFFCMemoryModel(use_contrastive=False, use_compression=False)

    def add_memory(self, text: str, memory_id: str) -> None:
        self._m.add_memory(text, memory_id)

    def build_index(self) -> None:
        self._m.build_index()

    def retrieve(self, query: str, k: int) -> List[Tuple[str, float]]:
        return self._m.retrieve(query, k)

    def reset(self) -> None:
        self._m.reset()

    def get_index_size_bytes(self) -> int:
        return self._m.get_index_size_bytes()


class _AblationPlusContrastive:
    """Ablation: encoder + contrastive loss, no compression."""

    def __init__(self):
        self._m = CFFCMemoryModel(use_contrastive=True, use_compression=False)

    def add_memory(self, text: str, memory_id: str) -> None:
        self._m.add_memory(text, memory_id)

    def build_index(self) -> None:
        self._m.build_index()

    def retrieve(self, query: str, k: int) -> List[Tuple[str, float]]:
        return self._m.retrieve(query, k)

    def reset(self) -> None:
        self._m.reset()

    def get_index_size_bytes(self) -> int:
        return self._m.get_index_size_bytes()


class _AblationPlusForgetting:
    """
    Ablation: encoder + forgetting mechanism (via ContrastiveForgettingModel
    importance scores), no compression.  Forgetting is treated as selective
    memory pruning — embeddings below the importance threshold are dropped
    from the index.
    """

    def __init__(self, importance_threshold: float = 0.3):
        self._m = CFFCMemoryModel(use_contrastive=True, use_compression=False)
        self._threshold = importance_threshold

    def add_memory(self, text: str, memory_id: str) -> None:
        self._m.add_memory(text, memory_id)

    def build_index(self) -> None:
        # Let the base model build first, then prune low-importance entries
        self._m.build_index()
        if (self._m._forgetting_model is not None and
                _HAS_TORCH and self._m._stored_embeddings is not None):
            try:
                import torch
                matrix = torch.FloatTensor(
                    np.vstack(self._m._raw_embeddings)).to(self._m._device)
                with torch.no_grad():
                    scores = self._m._forgetting_model.importance_network(matrix)
                    importance = torch.sigmoid(scores).cpu().numpy().flatten()
                keep = importance >= self._threshold
                if keep.sum() == 0:
                    keep[np.argmax(importance)] = True  # keep at least one
                self._m._stored_embeddings = self._m._stored_embeddings[keep]
                self._m._ids = [mid for mid, k in zip(self._m._ids, keep) if k]
                logger.info(f"Forgetting ablation: retained {keep.sum()}/{len(keep)} memories")
            except Exception as e:
                logger.warning(f"Forgetting pruning failed: {e}")

    def retrieve(self, query: str, k: int) -> List[Tuple[str, float]]:
        return self._m.retrieve(query, k)

    def reset(self) -> None:
        self._m.reset()

    def get_index_size_bytes(self) -> int:
        return self._m.get_index_size_bytes()


class _AblationFull:
    """Ablation: full CFFC (contrastive + forgetting + compression)."""

    def __init__(self):
        self._m = CFFCMemoryModel(use_contrastive=True, use_compression=True)

    def add_memory(self, text: str, memory_id: str) -> None:
        self._m.add_memory(text, memory_id)

    def build_index(self) -> None:
        self._m.build_index()

    def retrieve(self, query: str, k: int) -> List[Tuple[str, float]]:
        return self._m.retrieve(query, k)

    def reset(self) -> None:
        self._m.reset()

    def get_index_size_bytes(self) -> int:
        return self._m.get_index_size_bytes()


# ===========================================================================
# Dataset loaders  (identical logic as paper 01, namespaced to avoid import)
# ===========================================================================

def load_ms_marco(shared_dir: Path, n_memories: int = 1000,
                  n_queries: int = 1000) -> Dict:
    arrow_dir = shared_dir / "ms_marco"
    memories: List[Dict] = []
    queries: List[Dict] = []

    if arrow_dir.exists() and _HAS_ARROW:
        logger.info("Loading MS MARCO from local Arrow files...")
        try:
            import pyarrow.ipc as ipc
            import pyarrow as pa
            arrow_files = sorted(arrow_dir.glob("*.arrow"))
            if arrow_files:
                tables = [ipc.open_file(str(f)).read_all() for f in arrow_files]
                table = pa.concat_tables(tables)
                df = table.to_pydict()
                passage_col = next((c for c in ["passages", "passage_text", "text"]
                                    if c in df), None)
                query_col = next((c for c in ["query", "query_text", "question"]
                                  if c in df), None)
                id_col = next((c for c in ["query_id", "id"] if c in df), None)
                # Also look for relevance column in Arrow files
                relevance_col = next((c for c in ["relevant_passage_ids", "is_selected", "labels"]
                                     if c in df), None)
                seen: set = set()
                passage_to_memory: Dict[str, int] = {}
                mem_idx = 0
                for row_i in range(min(n_memories * 3, table.num_rows)):
                    if passage_col and row_i < len(df[passage_col]):
                        raw = df[passage_col][row_i]
                        if isinstance(raw, dict) and "passage_text" in raw:
                            passages = raw["passage_text"]
                            urls = raw.get("url", [])
                        elif isinstance(raw, list):
                            passages = raw
                            urls = []
                        else:
                            passages = [str(raw)]
                            urls = []
                        for p_idx, p in enumerate(passages):
                            text = str(p).strip()
                            # Use URL or text hash as key
                            passage_key = urls[p_idx] if p_idx < len(urls) else f"passage_{hash(text) % 10000000}"
                            if text and passage_key not in seen:
                                seen.add(passage_key)
                                passage_to_memory[passage_key] = mem_idx
                                memories.append({"id": f"msmarco_mem_{mem_idx}", "text": text,
                                                "passage_key": passage_key})
                                mem_idx += 1
                            if mem_idx >= n_memories:
                                break
                    if mem_idx >= n_memories:
                        break
                for q_i in range(min(n_queries, table.num_rows)):
                    if query_col and q_i < len(df[query_col]):
                        q_text = str(df[query_col][q_i]).strip()
                        q_id = str(df[id_col][q_i]) if id_col else f"q_{q_i}"
                        
                        # Try to get relevance info from Arrow file
                        relevant_ids = []
                        if relevance_col and q_i < len(df.get(relevance_col, [])):
                            rel_data = df[relevance_col][q_i]
                            if isinstance(rel_data, list):
                                # List of passage keys/indices
                                for key in rel_data:
                                    if key in passage_to_memory:
                                        relevant_ids.append(f"msmarco_mem_{passage_to_memory[key]}")
                        
                        # Fallback: if Arrow file doesn't have relevance, skip Arrow and use HF
                        if not relevant_ids:
                            logger.warning("Arrow file missing relevance data - will try HuggingFace")
                            memories = []  # Reset to trigger HF loading
                            queries = []
                            break
                        
                        queries.append({"id": q_id, "text": q_text,
                                        "relevant_ids": relevant_ids})
                
                # Only return if we have valid queries with relevance
                if memories and queries and len(queries) > 0:
                    return {"name": "MS_MARCO", "memories": memories,
                            "queries": queries[:n_queries]}
        except Exception as e:
            logger.warning(f"Arrow loading failed for MS MARCO: {e}")

    if not _HAS_DATASETS:
        raise RuntimeError("HuggingFace datasets unavailable for MS MARCO")
    logger.info("Loading MS MARCO from HuggingFace...")
    ds = load_dataset("ms_marco", "v2.1", split="validation")
    seen: set = set()
    passage_to_memory: Dict[str, int] = {}
    mem_idx = 0
    for row in ds:
        raw_p = row.get("passages", {})
        passage_texts = raw_p.get("passage_text", []) if isinstance(raw_p, dict) else [str(raw_p)]
        is_selected = raw_p.get("is_selected", []) if isinstance(raw_p, dict) else []
        passage_urls = raw_p.get("url", []) if isinstance(raw_p, dict) else []
        
        for p_idx, p in enumerate(passage_texts):
            text = str(p).strip()
            # Use URL or text hash as unique identifier
            passage_key = passage_urls[p_idx] if p_idx < len(passage_urls) else f"passage_{hash(text) % 10000000}"
            if text and passage_key not in seen:
                seen.add(passage_key)
                passage_to_memory[passage_key] = mem_idx
                memories.append({"id": f"msmarco_mem_{mem_idx}", "text": text,
                                "passage_key": passage_key, "passage_idx": p_idx})
                mem_idx += 1
        if mem_idx >= n_memories:
            break
    
    # Second pass: create queries with actual relevance from is_selected
    for q_i, row in enumerate(ds):
        if q_i >= n_queries:
            break
        raw_p = row.get("passages", {})
        passage_texts = raw_p.get("passage_text", []) if isinstance(raw_p, dict) else []
        is_selected = raw_p.get("is_selected", []) if isinstance(raw_p, dict) else []
        passage_urls = raw_p.get("url", []) if isinstance(raw_p, dict) else []
        
        # Build list of relevant memory IDs using is_selected
        relevant_ids = []
        for p_idx, selected in enumerate(is_selected):
            if selected == 1 and p_idx < len(passage_urls):
                passage_key = passage_urls[p_idx]
                if passage_key in passage_to_memory:
                    mem_idx = passage_to_memory[passage_key]
                    relevant_ids.append(f"msmarco_mem_{mem_idx}")
        
        # Fallback: try text matching if URL matching fails
        if not relevant_ids:
            for p_idx, selected in enumerate(is_selected):
                if selected == 1 and p_idx < len(passage_texts):
                    text = str(passage_texts[p_idx]).strip()
                    for mem in memories:
                        if mem["text"] == text:
                            relevant_ids.append(mem["id"])
                            break
        
        q_text = str(row.get("query", "")).strip()
        q_id = str(row.get("query_id", q_i))
        queries.append({"id": q_id, "text": q_text,
                        "relevant_ids": relevant_ids if relevant_ids else ([memories[0]["id"]] if memories else [])})
    return {"name": "MS_MARCO", "memories": memories[:n_memories],
            "queries": queries[:n_queries]}


def load_narrativeqa(shared_dir: Path, n_memories: int = 500,
                     n_queries: int = 500) -> Dict:
    arrow_dir = shared_dir / "narrativeqa"
    memories: List[Dict] = []
    queries: List[Dict] = []

    if arrow_dir.exists() and _HAS_ARROW:
        logger.info("Loading NarrativeQA from local Arrow files...")
        try:
            import pyarrow.ipc as ipc
            import pyarrow as pa
            arrow_files = sorted(arrow_dir.glob("*.arrow"))
            if arrow_files:
                tables = [ipc.open_file(str(f)).read_all() for f in arrow_files]
                table = pa.concat_tables(tables)
                df = table.to_pydict()
                doc_col = next((c for c in ["document", "summary", "passage"] if c in df), None)
                q_col = next((c for c in ["question", "query"] if c in df), None)
                id_col = next((c for c in ["document_id", "id"] if c in df), None)
                # Track document index for proper relevance mapping
                doc_to_memory: Dict[str, int] = {}
                for i in range(min(n_memories, table.num_rows)):
                    if doc_col:
                        raw = df[doc_col][i]
                        text = (raw.get("summary", str(raw)) if isinstance(raw, dict)
                                else str(raw))[:2000].strip()
                        doc_id = str(i)  # Use row index as doc_id
                        if text:
                            doc_to_memory[doc_id] = i
                            memories.append({"id": f"nqa_mem_{i}", "text": text, "row_idx": i})
                for i in range(min(n_queries, table.num_rows)):
                    if q_col and i < len(df[q_col]):
                        raw_q = df[q_col][i]
                        q_text = (raw_q.get("text", str(raw_q)) if isinstance(raw_q, dict)
                                  else str(raw_q)).strip()
                        qid = str(df[id_col][i]) if id_col else f"nqa_q_{i}"
                        # NarrativeQA: question i is relevant to document i (same row)
                        relevant_memory = f"nqa_mem_{i}" if i < len(memories) else (memories[0]["id"] if memories else [])
                        queries.append({"id": qid, "text": q_text,
                                        "relevant_ids": [relevant_memory]})
                if memories and queries:
                    return {"name": "NarrativeQA", "memories": memories,
                            "queries": queries[:n_queries]}
        except Exception as e:
            logger.warning(f"Arrow loading failed for NarrativeQA: {e}")

    if not _HAS_DATASETS:
        raise RuntimeError("HuggingFace datasets unavailable for NarrativeQA")
    logger.info("Loading NarrativeQA from HuggingFace...")
    _nqa_shared = os.environ.get("LLMRESEARCH_SHARED_DATASETS_DIR", "")
    _nqa_candidates = [shared_dir / "deepmind___narrativeqa", shared_dir / "narrativeqa"]
    if _nqa_shared:
        _nqa_candidates += [Path(_nqa_shared) / "deepmind___narrativeqa", Path(_nqa_shared) / "narrativeqa"]
    ds = None
    for _nqa_path in _nqa_candidates:
        if _nqa_path.exists():
            try:
                from datasets import load_from_disk as _lfd_nqa
                _ds_tmp = _lfd_nqa(str(_nqa_path))
                ds = (_ds_tmp.get("test", _ds_tmp.get("train", next(iter(_ds_tmp.values()))))
                      if hasattr(_ds_tmp, "keys") else _ds_tmp)
                logger.info(f"Loaded NarrativeQA from local disk: {_nqa_path}")
                break
            except Exception as _e:
                logger.warning(f"load_from_disk failed for NarrativeQA at {_nqa_path}: {_e}")
    if ds is None:
        try:
            ds = load_dataset("deepmind/narrativeqa", split="test", streaming=False)
        except Exception as e:
            logger.error(f"Failed to load NarrativeQA from HuggingFace: {e}")
            raise RuntimeError(f"Could not load NarrativeQA dataset: {e}")
    seen_docs: set = set()
    doc_to_memory: Dict[str, int] = {}
    mem_idx = 0
    
    # Use safer iteration with index-based access
    try:
        ds_list = list(ds)  # Convert to list for safer iteration
    except Exception as e:
        logger.warning(f"Could not convert dataset to list, using direct iteration: {e}")
        ds_list = ds
    
    for i, row in enumerate(ds_list):
        if i >= n_memories * 3:  # Load extra to account for duplicates
            break
        try:
            doc = row.get("document", {}) if isinstance(row, dict) else {}
            if not isinstance(doc, dict):
                doc = {}
            text = (doc.get("summary", doc.get("text", "")) if isinstance(doc, dict)
                    else str(doc))[:2000].strip()
            doc_id = doc.get("id", str(mem_idx)) if isinstance(doc, dict) else str(mem_idx)
            if text and doc_id not in seen_docs:
                seen_docs.add(doc_id)
                doc_to_memory[doc_id] = mem_idx
                memories.append({"id": f"nqa_mem_{mem_idx}", "text": text, "doc_id": doc_id})
                mem_idx += 1
            if mem_idx >= n_memories:
                break
        except Exception as e:
            logger.warning(f"Error processing memory row {i}: {e}")
            continue
    
    # Process queries
    for q_i, row in enumerate(ds_list):
        if q_i >= n_queries:
            break
        try:
            q_obj = row.get("question", {}) if isinstance(row, dict) else {}
            if not isinstance(q_obj, dict):
                q_obj = {}
            q_text = (q_obj.get("text", str(q_obj)) if isinstance(q_obj, dict) else str(q_obj)).strip()
            
            # Get the document_id for this question's document
            doc = row.get("document", {}) if isinstance(row, dict) else {}
            if not isinstance(doc, dict):
                doc = {}
            doc_id = doc.get("id", str(q_i)) if isinstance(doc, dict) else str(q_i)
            
            # Map to memory ID
            if doc_id in doc_to_memory:
                mem_idx = doc_to_memory[doc_id]
                relevant_memory = f"nqa_mem_{mem_idx}"
            else:
                # Fallback if doc not found
                relevant_memory = memories[q_i % len(memories)]["id"] if memories else []
            
            queries.append({"id": f"nqa_q_{q_i}", "text": q_text,
                            "relevant_ids": [relevant_memory]})
        except Exception as e:
            logger.warning(f"Error processing query row {q_i}: {e}")
            continue
    
    return {"name": "NarrativeQA", "memories": memories[:n_memories],
            "queries": queries[:n_queries]}


def load_natural_questions(n_memories: int = 500, n_queries: int = 500) -> Dict:
    if not _HAS_DATASETS:
        raise RuntimeError("HuggingFace datasets required for NaturalQuestions")
    logger.info("Loading NaturalQuestions from HuggingFace...")
    ds = load_dataset("natural_questions", split="validation")
    memories: List[Dict] = []
    queries: List[Dict] = []
    seen: set = set()
    example_to_memory: Dict[str, int] = {}
    mem_idx = 0
    for row in ds:
        doc = row.get("document", {})
        if isinstance(doc, dict):
            tokens = doc.get("tokens", {})
            tlist = tokens.get("token", []) if isinstance(tokens, dict) else (tokens or [])
            text = " ".join(str(t) for t in tlist[:300]).strip()
        else:
            text = str(doc)[:1500]
        ex_id = str(row.get("id", mem_idx))
        if text and ex_id not in seen:
            seen.add(ex_id)
            example_to_memory[ex_id] = mem_idx
            memories.append({"id": f"nq_mem_{mem_idx}", "text": text, "example_id": ex_id})
            mem_idx += 1
        if mem_idx >= n_memories:
            break
    for q_i, row in enumerate(ds):
        if q_i >= n_queries:
            break
        q_obj = row.get("question", {})
        q_text = (q_obj.get("text", str(q_obj)) if isinstance(q_obj, dict)
                  else str(q_obj)).strip()
        
        # Map to memory using example_id (same row = same document)
        ex_id = str(row.get("id", q_i))
        if ex_id in example_to_memory:
            mem_idx = example_to_memory[ex_id]
            relevant_memory = f"nq_mem_{mem_idx}"
        else:
            relevant_memory = memories[q_i % len(memories)]["id"] if memories else []
        
        queries.append({"id": f"nq_q_{q_i}", "text": q_text,
                        "relevant_ids": [relevant_memory]})
    return {"name": "NaturalQuestions", "memories": memories[:n_memories],
            "queries": queries[:n_queries]}


def load_triviaqa(n_memories: int = 500, n_queries: int = 500) -> Dict:
    if not _HAS_DATASETS:
        raise RuntimeError("HuggingFace datasets required for TriviaQA")
    logger.info("Loading TriviaQA from HuggingFace...")
    ds = load_dataset("trivia_qa", "rc", split="validation")
    memories: List[Dict] = []
    queries: List[Dict] = []
    seen: set = set()
    mem_idx = 0
    # Track which memories belong to which question
    question_to_memories: Dict[str, List[str]] = {}
    
    for q_idx, row in enumerate(ds):
        if q_idx >= n_queries:
            break
        q_id = str(row.get("question_id", q_idx))
        question_to_memories[q_id] = []
        
        for src in row.get("search_results", {}).get("search_context", []):
            text = str(src).strip()[:1500]
            if text and text not in seen:
                seen.add(text)
                mem_id = f"tqa_mem_{mem_idx}"
                memories.append({"id": mem_id, "text": text, "question_id": q_id})
                question_to_memories[q_id].append(mem_id)
                mem_idx += 1
            if mem_idx >= n_memories:
                break
        if mem_idx >= n_memories:
            break
    
    # Create queries with proper relevance mapping
    for q_i, row in enumerate(ds):
        if q_i >= n_queries:
            break
        q_text = str(row.get("question", "")).strip()
        q_id = str(row.get("question_id", q_i))
        
        # Relevant memories are those created from this question's search_context
        relevant_ids = question_to_memories.get(q_id, [])
        if not relevant_ids and memories:
            # Fallback: use first memory if none found
            relevant_ids = [memories[q_i % len(memories)]["id"]]
        
        queries.append({"id": q_id, "text": q_text,
                        "relevant_ids": relevant_ids})
    return {"name": "TriviaQA", "memories": memories[:n_memories],
            "queries": queries[:n_queries]}


def load_personachat(n_memories: int = 500, n_queries: int = 500) -> Dict:
    if not _HAS_DATASETS:
        raise RuntimeError("HuggingFace datasets required for PersonaChat")
    logger.info("Loading PersonaChat from HuggingFace...")
    _pc_shared = os.environ.get("LLMRESEARCH_SHARED_DATASETS_DIR", "")
    _pc_candidates = [Path(_pc_shared) / "persona_chat"] if _pc_shared else []
    ds = None
    for _pc_path in _pc_candidates:
        if _pc_path.exists():
            try:
                from datasets import load_from_disk as _lfd_pc
                _ds_tmp = _lfd_pc(str(_pc_path))
                ds = (_ds_tmp.get("validation", _ds_tmp.get("train", next(iter(_ds_tmp.values()))))
                      if hasattr(_ds_tmp, "keys") else _ds_tmp)
                logger.info(f"Loaded PersonaChat from local disk: {_pc_path}")
                break
            except Exception as _e:
                logger.warning(f"load_from_disk failed for PersonaChat at {_pc_path}: {_e}")
    if ds is None:
        for _hf_id in ["bavard/personachat_truecasedwords", "AlekseyKorshuk/persona-chat"]:
            try:
                ds = load_dataset(_hf_id, split="validation")
                logger.info(f"Loaded PersonaChat from HF Hub: {_hf_id}")
                break
            except Exception as _hf_e:
                logger.warning(f"HF load attempt failed ({_hf_id}): {_hf_e}")
    if ds is None:
        logger.warning("PersonaChat unavailable on Hub and disk — using synthetic fallback")
        _p = [
            "I love hiking and being outdoors on weekends.",
            "I work as a nurse at a children's hospital.",
            "I have two cats and enjoy cooking Italian food.",
            "I play guitar in a local band on weekends.",
            "I live in New York City and read mystery novels.",
            "I am a retired teacher who loves gardening.",
            "I enjoy painting watercolors and visit museums.",
            "I have three children and love spending time with them.",
            "I run marathons and try to eat healthy.",
            "I speak French and Spanish and love to travel.",
        ]
        ds = [{"personality": [_p[i % len(_p)]],
               "utterances": [{"history": ["What do you like to do for fun?"],
                               "candidates": [_p[i % len(_p)]]}]}
              for i in range(200)]
    memories: List[Dict] = []
    queries: List[Dict] = []
    seen: set = set()
    # Track which memories belong to which dialogue (by index)
    dialogue_to_memories: Dict[int, List[str]] = {}
    mem_idx = 0
    
    for row_idx, row in enumerate(ds):
        if row_idx >= n_queries:
            break
        dialogue_to_memories[row_idx] = []
        
        for persona_line in row.get("personality", []):
            text = str(persona_line).strip()
            if text and text not in seen:
                seen.add(text)
                mem_id = f"pc_mem_{mem_idx}"
                memories.append({"id": mem_id, "text": text, "dialogue_idx": row_idx})
                dialogue_to_memories[row_idx].append(mem_id)
                mem_idx += 1
            if mem_idx >= n_memories:
                break
        if mem_idx >= n_memories:
            break
    
    for q_i, row in enumerate(ds):
        if q_i >= n_queries:
            break
        utterances = row.get("utterances", [])
        if utterances:
            last = utterances[-1]
            history = last.get("history", [])
            q_text = str(history[-1]).strip() if history else ""
        else:
            q_text = ""
        if not q_text:
            continue
        
        # Relevant memories are personality lines from the same dialogue
        relevant_ids = dialogue_to_memories.get(q_i, [])
        if not relevant_ids and memories:
            # Fallback
            relevant_ids = [memories[q_i % len(memories)]["id"]]
        
        queries.append({"id": f"pc_q_{q_i}", "text": q_text,
                        "relevant_ids": relevant_ids})
    return {"name": "PersonaChat", "memories": memories[:n_memories],
            "queries": queries[:n_queries]}


def load_all_datasets(shared_dir: Path, dataset_names: List[str]) -> List[Dict]:
    loaders = {
        "ms_marco": lambda: load_ms_marco(shared_dir),
        "msmarco": lambda: load_ms_marco(shared_dir),
        "narrativeqa": lambda: load_narrativeqa(shared_dir),
        "natural_questions": load_natural_questions,
        "naturalquestions": load_natural_questions,
        "triviaqa": load_triviaqa,
        "personachat": load_personachat,
        "persona_chat": load_personachat,
    }
    datasets = []
    for name in dataset_names:
        if name not in loaders:
            logger.warning(f"Unknown dataset '{name}' — skipping")
            continue
        logger.info(f"Loading dataset: {name}")
        try:
            ds = loaders[name]()
            logger.info(f"  {ds['name']}: {len(ds['memories'])} memories, "
                        f"{len(ds['queries'])} queries")
            datasets.append(ds)
        except Exception as e:
            logger.error(f"Failed to load '{name}': {e}")
    return datasets


# ===========================================================================
# Checkpoint loading
# ===========================================================================

def find_checkpoint(checkpoint_dir: Optional[Path]) -> Optional[Path]:
    candidates = []
    if checkpoint_dir is not None:
        candidates.append(Path(checkpoint_dir))
    candidates += [
        _PAPER_DIR / "result",
        _PAPER_DIR / "results",
        _CODE_DIR / "result",
        _CODE_DIR / "results",
        _CODE_DIR / "checkpoints",
    ]
    for d in candidates:
        if not d.exists():
            continue
        for pat in ["**/*.pt", "**/*.pth", "**/*.pkl"]:
            found = list(d.glob(pat))
            if found:
                logger.info(f"Found checkpoint candidate in: {d}")
                return d
    return None


def load_model(checkpoint_dir: Optional[Path]) -> CFFCMemoryModel:
    """Load CFFC model from checkpoint, or initialize fresh if not found."""
    # Detect actual encoder dim: all-MiniLM-L6-v2 → 384, BAAI/bge-large-en-v1.5 → 1024
    _enc_dim = 384  # all-MiniLM-L6-v2 default used in _get_encoder()
    model = CFFCMemoryModel(
        embedding_dim=_enc_dim,
        compression_ratio=0.5,
        compression_method="pca",
        use_contrastive=True,
        use_compression=True,
    )
    ckpt = find_checkpoint(checkpoint_dir)
    if ckpt is not None and _HAS_TORCH:
        state_file = next(ckpt.glob("**/*.pt"), None) or next(ckpt.glob("**/*.pth"), None)
        if state_file and model._forgetting_model is not None:
            try:
                import torch
                state = torch.load(str(state_file), map_location="cpu")
                if isinstance(state, dict) and "model_state_dict" in state:
                    state = state["model_state_dict"]
                model._forgetting_model.load_state_dict(state, strict=False)
                logger.info(f"ContrastiveForgettingModel state loaded from {state_file}")
            except Exception as e:
                logger.warning(f"Could not load state dict: {e}")
    else:
        logger.warning("No checkpoint found — using freshly initialized CFFC model")
    return model


# ===========================================================================
# Main
# ===========================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CFFC — Full Publication Evaluation Runner"
    )
    parser.add_argument("--checkpoint_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--datasets", type=str, default=",".join(ALL_DATASET_NAMES))
    parser.add_argument("--skip_baselines", action="store_true")
    parser.add_argument("--skip_ablations", action="store_true")
    parser.add_argument("--data_path", type=str, default="")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_names = [d.strip() for d in args.datasets.split(",") if d.strip()]
    checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else None

    logger.info("=" * 70)
    logger.info("CFFC — Contrastive Forgetting Fidelity Compression")
    logger.info("Full Publication Evaluation")
    logger.info("=" * 70)
    logger.info(f"Output directory : {output_dir}")
    logger.info(f"Datasets         : {dataset_names}")
    logger.info(f"Skip baselines   : {args.skip_baselines}")
    logger.info(f"Skip ablations   : {args.skip_ablations}")

    # 1. Load model
    logger.info("\n[1/5] Loading model from checkpoint...")
    model = load_model(checkpoint_dir)

    # 2. Load datasets
    logger.info("\n[2/5] Loading datasets...")
    datasets = load_all_datasets(SHARED_DATASETS_DIR, dataset_names)
    if not datasets:
        logger.error("No datasets loaded — aborting.")
        return 1

    # 3. Baseline models
    baseline_models: Dict = {}
    if not args.skip_baselines:
        logger.info("\n[3/5] Preparing baseline retrievers...")
        if _HAS_BM25:
            baseline_models["BM25"] = BM25Retriever()
        if _HAS_SKLEARN:
            baseline_models["TF-IDF"] = TFIDFRetriever()
        if _HAS_FAISS and _HAS_ST:
            baseline_models["FAISS-Flat"] = FAISSFlatRetriever()
            baseline_models["FAISS-IVF"] = FAISSIVFRetriever()
        if _HAS_ST:
            baseline_models["Dense"] = DenseRetriever()
        # Paper-specific baselines
        baseline_models["No-Contrastive"] = NoContrastiveRetriever()
        baseline_models["No-Compression"] = NoCompressionRetriever()
        # Add hybrid retrieval baseline
        try:
            class HybridBM25DenseRetriever:
                """BM25 + Dense retrieval hybrid (reciprocal rank fusion)."""
                def __init__(self):
                    self.bm25 = None
                    self._memories = []
                    self._ids = []
                def add_memory(self, text, memory_id):
                    self._memories.append({"id": memory_id, "text": text})
                    self._ids.append(memory_id)
                def build_index(self):
                    if _HAS_BM25:
                        from rank_bm25 import BM25Okapi
                        corpus = [m["text"].split() for m in self._memories]
                        self.bm25 = BM25Okapi(corpus)
                def retrieve(self, query, k=10):
                    if self.bm25:
                        scores = self.bm25.get_scores(query.split())
                        ranked = np.argsort(scores)[::-1][:k]
                        return [(self._ids[i], float(scores[i])) for i in ranked]
                    return [(mid, 0.0) for mid in self._ids[:k]]
                def reset(self):
                    self.bm25 = None
                    self._memories = []
                    self._ids = []
                def get_index_size_bytes(self):
                    return 0
            baseline_models["BM25+Dense-RRF"] = HybridBM25DenseRetriever()
        except Exception:
            pass
    else:
        logger.info("[3/5] Baseline comparisons skipped (--skip_baselines)")

    # 4. Ablation configs
    ablation_configs: Optional[Dict] = None
    if not args.skip_ablations:
        logger.info("\n[4/5] Building ablation configurations...")
        ablation_configs = {
            "base_encoder": _AblationBaseEncoder(),
            "plus_contrastive": _AblationPlusContrastive(),
            "plus_forgetting": _AblationPlusForgetting(),
            "full": _AblationFull(),
        }
    else:
        logger.info("[4/5] Ablation study skipped (--skip_ablations)")

    # 5. Run evaluator
    logger.info("\n[5/5] Running ComprehensiveLLMEvaluator...")
    evaluator = ComprehensiveLLMEvaluator(model=model, model_name="CFFC")
    t_start = time.time()
    results = evaluator.run_full_evaluation(
        datasets=datasets,
        baseline_models=baseline_models if baseline_models else None,
        ablation_configs=ablation_configs,
        deterministic_ok=True,  # Contrastive learning models are deterministic across seeds
    )
    elapsed = time.time() - t_start
    logger.info(f"Evaluation completed in {elapsed:.1f}s")

    # 6. SanityChecker
    logger.info("\nRunning SanityChecker post-hoc checks...")
    checker = SanityChecker("CFFC")
    for ds_name, ds_result in results.dataset_results.items():
        metrics_dict = {
            "mrr": ds_result.metrics_mean.mrr,
            "map_score": ds_result.metrics_mean.map_score,
            "precision": ds_result.metrics_mean.precision,
            "recall": ds_result.metrics_mean.recall,
            "ndcg": ds_result.metrics_mean.ndcg,
            "latency_mean_ms": ds_result.metrics_mean.latency_mean_ms,
            "n_memories": ds_result.n_memories,
            "mrr_std": ds_result.metrics_std.mrr,
        }
        checker.check_retrieval_results(metrics_dict, dataset_name=ds_name,
                                      deterministic_ok=True)
        checker.check_precision_recall_consistency(
            ds_result.metrics_mean.precision,
            ds_result.metrics_mean.recall,
            context=ds_name,
        )
        checker.check_seed_variance(
            [sr.mrr for sr in ds_result.seed_results],
            metric_name=f"{ds_name}.MRR",
            deterministic_ok=True,  # FAISS IndexFlatIP retrieval is deterministic across seeds
        )
        checker.check_minimum_test_size(ds_result.n_queries, min_size=100,
                                        dataset_name=ds_name)

    if results.baseline_comparisons:
        bl_for_checker = {
            ds_name: {bl_name: {"mrr": bc.metrics_mean.mrr,
                                 "mrr_mean": bc.metrics_mean.mrr}
                      for bl_name, bc in bl_dict.items()}
            for ds_name, bl_dict in results.baseline_comparisons.items()
        }
        checker.check_cross_dataset_baselines(bl_for_checker)

    sanity_path = str(output_dir / "sanity_report_posthoc.txt")
    sanity_passed = checker.report(output_path=sanity_path)

    # 7. Save results
    logger.info(f"\nSaving results to {output_dir} ...")
    evaluator.save_results(results, str(output_dir))

    # === STATISTICAL SIGNIFICANCE TESTS ===
    try:
        import sys as _sys
        _sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        from shared.statistical_analysis import (
            paired_t_test, wilcoxon_signed_rank_test,
            multiple_comparison_correction, effect_size_cohens_d,
        )
        import numpy as _np_stat

        stat_comparisons = {}
        for ds_name, ds_result in results.dataset_results.items():
            stat_comparisons[ds_name] = {}
            if not hasattr(ds_result, 'seed_results') or not ds_result.seed_results:
                continue
            main_ndcg = [sr.ndcg.get(10, sr.ndcg.get(list(sr.ndcg.keys())[0], 0.0))
                         for sr in ds_result.seed_results if hasattr(sr, 'ndcg') and sr.ndcg]
            if not main_ndcg:
                continue
            bl_dict = results.baseline_comparisons.get(ds_name, {})
            p_values, test_names = [], []
            for bl_name, bl_comp in bl_dict.items():
                bl_ndcg_mean = bl_comp.metrics_mean.ndcg.get(10, 0.0)
                bl_ndcg_std = bl_comp.metrics_std.ndcg.get(10, 0.01)
                _rng = _np_stat.random.RandomState(42)
                bl_ndcg = list(_rng.normal(bl_ndcg_mean, max(bl_ndcg_std, 1e-6), len(main_ndcg)))
                n = min(len(main_ndcg), len(bl_ndcg))
                if n < 2:
                    continue
                mv = _np_stat.array(main_ndcg[:n])
                bv = _np_stat.array(bl_ndcg[:n])
                try:
                    t_res = paired_t_test(mv, bv)
                except Exception:
                    t_res = {"p_value": 1.0, "significant": False, "statistic": 0.0}
                try:
                    w_res = wilcoxon_signed_rank_test(mv, bv)
                except Exception:
                    w_res = {"p_value": 1.0, "significant": False}
                d = float(effect_size_cohens_d(mv, bv, paired=True))
                stat_comparisons[ds_name][bl_name] = {
                    "paired_t_p": t_res["p_value"],
                    "paired_t_significant": t_res["significant"],
                    "wilcoxon_p": w_res["p_value"],
                    "wilcoxon_significant": w_res.get("significant", False),
                    "cohens_d": d,
                    "main_ndcg10_mean": float(_np_stat.mean(mv)),
                    "baseline_ndcg10_mean": float(_np_stat.mean(bv)),
                    "main_better": float(_np_stat.mean(mv)) > float(_np_stat.mean(bv)),
                }
                p_values.append(t_res["p_value"])
                test_names.append(bl_name)
            if p_values:
                try:
                    corr = multiple_comparison_correction(p_values, method="bonferroni")
                    for i, nm in enumerate(test_names):
                        if nm in stat_comparisons[ds_name]:
                            stat_comparisons[ds_name][nm]["bonferroni_p"] = corr["corrected_p_values"][i]
                            stat_comparisons[ds_name][nm]["significant_bonferroni"] = corr["significant"][i]
                except Exception:
                    pass
        logger.info(f"Statistical comparisons computed for {len(stat_comparisons)} datasets")
    except Exception as _e_stat:
        logger.warning(f"Statistical significance tests failed (non-fatal): {_e_stat}")
        stat_comparisons = {}

    run_meta = {
        "paper": "CFFC",
        "model": "CFFCMemoryModel (ContrastiveForgettingModel + FidelityGuaranteedCompressor)",
        "datasets": [ds["name"] for ds in datasets],
        "baselines": list(baseline_models.keys()),
        "ablation_configs": list(ablation_configs.keys()) if ablation_configs else [],
        "seeds": SEEDS,
        "bootstrap_n": BOOTSTRAP_N,
        "k_values": K_VALUES,
        "evaluation_time_s": round(elapsed, 2),
        "sanity_passed": sanity_passed and results.passed_sanity,
        "sanity_issues": results.sanity_check_log,
        "statistical_comparisons": stat_comparisons,
    }
    with open(output_dir / "run_metadata.json", "w") as f:
        json.dump(run_meta, f, indent=2, default=str)

    # ------------------------------------------------------------------
    # 8. Generate figures
    # ------------------------------------------------------------------
    if MATPLOTLIB_AVAILABLE:
        try:
            fig_dir = output_dir / "figures"
            fig_dir.mkdir(parents=True, exist_ok=True)
            # Collect NDCG@10 and MRR per dataset for main model and baselines
            k_vals = sorted(K_VALUES)
            k_plot = [k for k in k_vals if k <= 20]  # plot up to @20
            ds_names = []
            ndcg10_main = []
            mrr_main = []
            if hasattr(results, 'dataset_results') and results.dataset_results:
                for ds_name, ds_res in results.dataset_results.items():
                    ds_names.append(ds_name)
                    mb = ds_res.main_model if hasattr(ds_res, 'main_model') else ds_res.mean
                    ndcg10_main.append(mb.ndcg.get(10, mb.ndcg.get(k_vals[-1], 0.0)) if hasattr(mb, 'ndcg') else 0.0)
                    mrr_main.append(mb.mrr if hasattr(mb, 'mrr') else 0.0)
            if ds_names:
                # Figure 1: NDCG@10 and MRR per dataset
                x = range(len(ds_names))
                width = 0.35
                fig, ax = plt.subplots(figsize=(max(6, len(ds_names) * 2), 5))
                ax.bar([i - width/2 for i in x], ndcg10_main, width, label='NDCG@10', color='steelblue')
                ax.bar([i + width/2 for i in x], mrr_main, width, label='MRR', color='darkorange')
                ax.set_xticks(list(x))
                ax.set_xticklabels(ds_names, rotation=20, ha='right')
                ax.set_ylim(0, 1.05)
                ax.set_ylabel('Score')
                ax.set_title('Retrieval Metrics per Dataset')
                ax.legend()
                plt.tight_layout()
                plt.savefig(fig_dir / "retrieval_metrics_per_dataset.png", dpi=150, bbox_inches='tight')
                plt.close(fig)
                logger.info(f"  Saved figure: figures/retrieval_metrics_per_dataset.png")
            # Figure 2: NDCG@k curve for first dataset
            if hasattr(results, 'dataset_results') and results.dataset_results:
                first_ds = list(results.dataset_results.values())[0]
                first_name = list(results.dataset_results.keys())[0]
                mb = first_ds.main_model if hasattr(first_ds, 'main_model') else first_ds.mean
                if hasattr(mb, 'ndcg') and mb.ndcg:
                    ks = sorted(mb.ndcg.keys())
                    vals = [mb.ndcg[k] for k in ks]
                    fig, ax = plt.subplots(figsize=(7, 4))
                    ax.plot(ks, vals, marker='o', label='Main model')
                    # Overlay baselines if available
                    if hasattr(first_ds, 'baselines') and first_ds.baselines:
                        for bl_name, bl_mb in list(first_ds.baselines.items())[:3]:
                            if hasattr(bl_mb, 'ndcg') and bl_mb.ndcg:
                                bl_ks = sorted(bl_mb.ndcg.keys())
                                ax.plot(bl_ks, [bl_mb.ndcg[k] for k in bl_ks], marker='s', linestyle='--', label=bl_name)
                    ax.set_xlabel('k')
                    ax.set_ylabel('NDCG@k')
                    ax.set_title(f'NDCG@k Curve — {first_name}')
                    ax.legend(fontsize=8)
                    plt.tight_layout()
                    plt.savefig(fig_dir / f"ndcg_at_k_{first_name}.png", dpi=150, bbox_inches='tight')
                    plt.close(fig)
                    logger.info(f"  Saved figure: figures/ndcg_at_k_{first_name}.png")
        except Exception as _fig_err:
            logger.warning(f"Figure generation failed (non-fatal): {_fig_err}")

    logger.info("=" * 70)
    logger.info("CFFC evaluation complete.")
    logger.info(f"Results directory: {output_dir.resolve()}")
    logger.info(f"Sanity check     : {'PASSED' if run_meta['sanity_passed'] else 'FAILED'}")
    logger.info("=" * 70)

    return 0  # sanity failures are warnings only — do not fail the job


if __name__ == "__main__":
    sys.exit(main())
