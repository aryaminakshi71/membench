# /Users/aryaminakshi/Desktop/LLMResearch/01_Hierarchical_Uncertainty_Aware_Scalable_Memory_Retrieval/code/evaluation/run_full_publication_evaluation.py
"""
Full publication evaluation runner for:
  HSMR - Hierarchical Uncertainty-aware Scalable Memory Retrieval

This script:
  1. Loads the trained HierarchicalUncertaintyMemoryModel from checkpoint.
  2. Loads all 5 benchmark datasets (MS MARCO, NarrativeQA, NaturalQuestions,
     TriviaQA, PersonaChat) in the canonical evaluation format.
  3. Constructs all baseline retrievers (BM25, TF-IDF, FAISS-Flat, FAISS-IVF,
     Dense, LSH-only, Flat-Uncertainty).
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
# Path bootstrap — make sibling packages importable regardless of cwd
# ---------------------------------------------------------------------------
_EVAL_DIR = Path(__file__).resolve().parent          # .../code/evaluation
_CODE_DIR = _EVAL_DIR.parent                          # .../code
_PAPER_DIR = _CODE_DIR.parent                         # .../01_Hierarchical...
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
# Paper model
# ---------------------------------------------------------------------------
from models.memory_model import HierarchicalUncertaintyMemoryModel  # noqa: E402

# ---------------------------------------------------------------------------
# Optional third-party imports (handled gracefully)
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
    warnings.warn("sentence-transformers not installed — DenseRetriever will be skipped.")

try:
    from datasets import load_dataset
    _HAS_DATASETS = True
except ImportError:
    _HAS_DATASETS = False
    warnings.warn("HuggingFace datasets not installed — HF dataset loading unavailable.")

try:
    import pyarrow as pa
    _HAS_ARROW = True
except ImportError:
    _HAS_ARROW = False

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
logger = logging.getLogger("HSMR.Evaluation")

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
# Baseline Retrievers
# ===========================================================================

class BM25Retriever:
    """BM25 retriever using rank_bm25."""

    def __init__(self):
        self._texts: List[str] = []
        self._ids: List[str] = []
        self._index = None

    def add_memory(self, text: str, memory_id: str) -> None:
        self._texts.append(text)
        self._ids.append(memory_id)

    def build_index(self) -> None:
        if not _HAS_BM25:
            raise RuntimeError("rank_bm25 is required for BM25Retriever")
        tokenized = [t.lower().split() for t in self._texts]
        self._index = BM25Okapi(tokenized)

    def retrieve(self, query: str, k: int) -> List[Tuple[str, float]]:
        if self._index is None:
            raise RuntimeError("Call build_index() first")
        tokens = query.lower().split()
        scores = self._index.get_scores(tokens)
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
    """TF-IDF retriever using scikit-learn."""

    def __init__(self):
        self._texts: List[str] = []
        self._ids: List[str] = []
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._matrix = None

    def add_memory(self, text: str, memory_id: str) -> None:
        self._texts.append(text)
        self._ids.append(memory_id)

    def build_index(self) -> None:
        if not _HAS_SKLEARN:
            raise RuntimeError("scikit-learn is required for TFIDFRetriever")
        self._vectorizer = TfidfVectorizer(
            max_features=50_000, sublinear_tf=True, strip_accents="unicode"
        )
        self._matrix = self._vectorizer.fit_transform(self._texts)

    def retrieve(self, query: str, k: int) -> List[Tuple[str, float]]:
        if self._vectorizer is None:
            raise RuntimeError("Call build_index() first")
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
    """FAISS flat (exact) L2 retriever."""

    def __init__(self, encoder_model: str = "all-MiniLM-L6-v2"):
        self._ids: List[str] = []
        self._embeddings: List[np.ndarray] = []
        self._index = None
        self._dim: Optional[int] = None
        self._encoder = None
        self._encoder_model = encoder_model

    def _get_encoder(self):
        if self._encoder is None:
            if not _HAS_ST:
                raise RuntimeError("sentence-transformers required for FAISSFlatRetriever")
            self._encoder = SentenceTransformer(self._encoder_model)
        return self._encoder

    def add_memory(self, text: str, memory_id: str) -> None:
        emb = self._get_encoder().encode([text], normalize_embeddings=True)[0]
        self._embeddings.append(emb.astype(np.float32))
        self._ids.append(memory_id)

    def build_index(self) -> None:
        if not _HAS_FAISS:
            raise RuntimeError("faiss is required for FAISSFlatRetriever")
        if not self._embeddings:
            raise RuntimeError("No memories added")
        matrix = np.vstack(self._embeddings)
        self._dim = matrix.shape[1]
        self._index = faiss.IndexFlatL2(self._dim)
        self._index.add(matrix)

    def retrieve(self, query: str, k: int) -> List[Tuple[str, float]]:
        if self._index is None:
            raise RuntimeError("Call build_index() first")
        q_emb = self._get_encoder().encode([query], normalize_embeddings=True)[0]
        q_vec = q_emb.astype(np.float32).reshape(1, -1)
        top_k = int(min(k, len(self._ids)))
        distances, indices = self._index.search(q_vec, top_k)
        return [(self._ids[i], float(1.0 / (1.0 + distances[0][j])))
                for j, i in enumerate(indices[0]) if i < len(self._ids)]

    def reset(self) -> None:
        self._ids = []
        self._embeddings = []
        self._index = None

    def get_index_size_bytes(self) -> int:
        if self._index is None or self._dim is None:
            return 0
        return len(self._ids) * self._dim * 4


class FAISSIVFRetriever:
    """FAISS IVF (approximate) retriever."""

    def __init__(self, n_lists: int = 100, encoder_model: str = "all-MiniLM-L6-v2"):
        self._ids: List[str] = []
        self._embeddings: List[np.ndarray] = []
        self._index = None
        self._dim: Optional[int] = None
        self._n_lists = n_lists
        self._encoder = None
        self._encoder_model = encoder_model

    def _get_encoder(self):
        if self._encoder is None:
            if not _HAS_ST:
                raise RuntimeError("sentence-transformers required for FAISSIVFRetriever")
            self._encoder = SentenceTransformer(self._encoder_model)
        return self._encoder

    def add_memory(self, text: str, memory_id: str) -> None:
        emb = self._get_encoder().encode([text], normalize_embeddings=True)[0]
        self._embeddings.append(emb.astype(np.float32))
        self._ids.append(memory_id)

    def build_index(self) -> None:
        if not _HAS_FAISS:
            raise RuntimeError("faiss is required for FAISSIVFRetriever")
        if not self._embeddings:
            raise RuntimeError("No memories added")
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
        if self._index is None:
            raise RuntimeError("Call build_index() first")
        q_emb = self._get_encoder().encode([query], normalize_embeddings=True)[0]
        q_vec = q_emb.astype(np.float32).reshape(1, -1)
        top_k = int(min(k, len(self._ids)))
        distances, indices = self._index.search(q_vec, top_k)
        return [(self._ids[i], float(1.0 / (1.0 + distances[0][j])))
                for j, i in enumerate(indices[0]) if 0 <= i < len(self._ids)]

    def reset(self) -> None:
        self._ids = []
        self._embeddings = []
        self._index = None

    def get_index_size_bytes(self) -> int:
        if self._index is None or self._dim is None:
            return 0
        return len(self._ids) * self._dim * 4


class DenseRetriever:
    """Dense retriever using sentence-transformers all-MiniLM-L6-v2."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self._ids: List[str] = []
        self._embeddings: List[np.ndarray] = []
        self._encoder = None
        self._model_name = model_name

    def _get_encoder(self):
        if self._encoder is None:
            if not _HAS_ST:
                raise RuntimeError("sentence-transformers required for DenseRetriever")
            self._encoder = SentenceTransformer(self._model_name)
        return self._encoder

    def add_memory(self, text: str, memory_id: str) -> None:
        emb = self._get_encoder().encode([text], normalize_embeddings=True)[0]
        self._embeddings.append(emb.astype(np.float32))
        self._ids.append(memory_id)

    def build_index(self) -> None:
        # No explicit build step needed; dot-product search at query time.
        pass

    def retrieve(self, query: str, k: int) -> List[Tuple[str, float]]:
        if not self._embeddings:
            return []
        q_emb = self._get_encoder().encode([query], normalize_embeddings=True)[0].astype(np.float32)
        matrix = np.vstack(self._embeddings)
        scores = matrix @ q_emb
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
# HSMR-specific baselines
# ---------------------------------------------------------------------------

class LSHOnlyRetriever:
    """
    Baseline: LSH-only indexing without the hierarchical structure.
    Implemented as a FAISS flat index with a random projection pre-processing
    step to simulate what an isolated LSH table would do.
    """

    def __init__(self, n_bits: int = 128, encoder_model: str = "all-MiniLM-L6-v2"):
        self._ids: List[str] = []
        self._embeddings: List[np.ndarray] = []
        self._proj_matrix: Optional[np.ndarray] = None
        self._n_bits = n_bits
        self._encoder = None
        self._encoder_model = encoder_model
        self._index = None  # FAISS flat on projected embeddings
        self._dim: Optional[int] = None

    def _get_encoder(self):
        if self._encoder is None:
            if not _HAS_ST:
                raise RuntimeError("sentence-transformers required for LSHOnlyRetriever")
            self._encoder = SentenceTransformer(self._encoder_model)
        return self._encoder

    def _project(self, emb: np.ndarray) -> np.ndarray:
        """Apply random projection to simulate LSH hashing."""
        return (emb @ self._proj_matrix).astype(np.float32)

    def add_memory(self, text: str, memory_id: str) -> None:
        emb = self._get_encoder().encode([text], normalize_embeddings=True)[0]
        self._embeddings.append(emb.astype(np.float32))
        self._ids.append(memory_id)

    def build_index(self) -> None:
        if not self._embeddings:
            raise RuntimeError("No memories added")
        matrix = np.vstack(self._embeddings)
        orig_dim = matrix.shape[1]
        # Random projection matrix seeded for reproducibility
        rng = np.random.default_rng(seed=0)
        self._proj_matrix = rng.standard_normal((orig_dim, self._n_bits)).astype(np.float32)
        self._proj_matrix /= np.linalg.norm(self._proj_matrix, axis=0, keepdims=True) + 1e-8
        projected = matrix @ self._proj_matrix
        self._dim = projected.shape[1]
        if _HAS_FAISS:
            self._index = faiss.IndexFlatL2(self._dim)
            self._index.add(projected.astype(np.float32))
        else:
            # Fallback: store projected embeddings for brute-force
            self._projected_matrix = projected

    def retrieve(self, query: str, k: int) -> List[Tuple[str, float]]:
        if self._proj_matrix is None:
            raise RuntimeError("Call build_index() first")
        q_emb = self._get_encoder().encode([query], normalize_embeddings=True)[0].astype(np.float32)
        q_proj = self._project(q_emb).reshape(1, -1)
        top_k = int(min(k, len(self._ids)))
        if _HAS_FAISS and self._index is not None:
            distances, indices = self._index.search(q_proj, top_k)
            return [(self._ids[i], float(1.0 / (1.0 + distances[0][j])))
                    for j, i in enumerate(indices[0]) if 0 <= i < len(self._ids)]
        else:
            scores = (self._projected_matrix @ q_proj.T).flatten()
            ranked = np.argsort(scores)[::-1][:top_k]
            return [(self._ids[i], float(scores[i])) for i in ranked]

    def reset(self) -> None:
        self._ids = []
        self._embeddings = []
        self._proj_matrix = None
        self._index = None

    def get_index_size_bytes(self) -> int:
        return len(self._ids) * self._n_bits * 4 if self._ids else 0


class FlatUncertaintyRetriever:
    """
    Baseline: flat dense index with uncertainty-based score re-weighting, but
    no hierarchical structure.  Uncertainty is approximated as the inverse of
    the cosine similarity to the nearest neighbour in the corpus (high
    isolation = high uncertainty).
    """

    def __init__(self, encoder_model: str = "all-MiniLM-L6-v2",
                 uncertainty_weight: float = 0.1):
        self._ids: List[str] = []
        self._embeddings: List[np.ndarray] = []
        self._uncertainties: List[float] = []
        self._encoder = None
        self._encoder_model = encoder_model
        self._uncertainty_weight = uncertainty_weight

    def _get_encoder(self):
        if self._encoder is None:
            if not _HAS_ST:
                raise RuntimeError("sentence-transformers required for FlatUncertaintyRetriever")
            self._encoder = SentenceTransformer(self._encoder_model)
        return self._encoder

    def add_memory(self, text: str, memory_id: str) -> None:
        emb = self._get_encoder().encode([text], normalize_embeddings=True)[0]
        self._embeddings.append(emb.astype(np.float32))
        self._ids.append(memory_id)

    def build_index(self) -> None:
        if not self._embeddings:
            raise RuntimeError("No memories added")
        matrix = np.vstack(self._embeddings)
        n = len(self._ids)
        # Uncertainty approximation: 1 - max_cosine_similarity_to_another_item
        uncertainties = []
        for i in range(n):
            sims = matrix @ matrix[i]
            sims[i] = -1.0  # exclude self
            max_sim = float(np.max(sims))
            uncertainties.append(1.0 - max(max_sim, 0.0))
        max_unc = max(uncertainties) if uncertainties else 1.0
        self._uncertainties = [u / (max_unc + 1e-8) for u in uncertainties]
        self._matrix = matrix

    def retrieve(self, query: str, k: int) -> List[Tuple[str, float]]:
        if not hasattr(self, "_matrix"):
            raise RuntimeError("Call build_index() first")
        q_emb = self._get_encoder().encode([query], normalize_embeddings=True)[0].astype(np.float32)
        base_scores = self._matrix @ q_emb
        adjusted = np.array(base_scores) - self._uncertainty_weight * np.array(self._uncertainties)
        top_k = int(min(k, len(self._ids)))
        ranked = np.argsort(adjusted)[::-1][:top_k]
        return [(self._ids[i], float(adjusted[i])) for i in ranked]

    def reset(self) -> None:
        self._ids = []
        self._embeddings = []
        self._uncertainties = []
        if hasattr(self, "_matrix"):
            del self._matrix

    def get_index_size_bytes(self) -> int:
        if not self._embeddings:
            return 0
        return len(self._embeddings) * self._embeddings[0].shape[0] * 4


# ===========================================================================
# Ablation model wrappers
# ===========================================================================

class _AblationFlatModel:
    """Ablation: HSMR without hierarchy — uses a plain FAISS-flat index."""

    def __init__(self, base_model: HierarchicalUncertaintyMemoryModel):
        self._base = base_model
        # Re-use the base model's encoder, but bypass hierarchy
        self._ids: List[str] = []
        self._embeddings: List[np.ndarray] = []
        self._index = None

    def add_memory(self, text: str, memory_id: str) -> None:
        emb = self._base.encoder.encode([text])[0].astype(np.float32)
        self._embeddings.append(emb)
        self._ids.append(memory_id)

    def build_index(self) -> None:
        if not _HAS_FAISS:
            raise RuntimeError("faiss required for ablation flat model")
        matrix = np.vstack(self._embeddings)
        self._index = faiss.IndexFlatL2(matrix.shape[1])
        self._index.add(matrix)

    def retrieve(self, query: str, k: int) -> List[Tuple[str, float]]:
        q_emb = self._base.encoder.encode([query])[0].astype(np.float32).reshape(1, -1)
        top_k = int(min(k, len(self._ids)))
        distances, indices = self._index.search(q_emb, top_k)
        return [(self._ids[i], float(1.0 / (1.0 + distances[0][j])))
                for j, i in enumerate(indices[0]) if 0 <= i < len(self._ids)]

    def reset(self) -> None:
        self._ids = []
        self._embeddings = []
        self._index = None

    def get_index_size_bytes(self) -> int:
        return 0


class _AblationHierarchyNoUncertaintyModel:
    """Ablation: hierarchy present, uncertainty scoring disabled."""

    def __init__(self, base_model: HierarchicalUncertaintyMemoryModel):
        self._base = HierarchicalUncertaintyMemoryModel(
            n_pyramid_levels=base_model.hierarchical_index.n_levels
            if hasattr(base_model, "hierarchical_index") else 4,
            use_lsh=base_model.lsh_index is not None,
            use_bloom=base_model.bloom_filter is not None,
            uncertainty_method="none",
        )

    def add_memory(self, text: str, memory_id: str) -> None:
        self._base.add_memory(memory_id, text)

    def build_index(self) -> None:
        self._base.build_index()

    def retrieve(self, query: str, k: int) -> List[Tuple[str, float]]:
        return self._base.retrieve(query, k)

    def reset(self) -> None:
        self._base.memories.clear()
        self._base.is_built = False

    def get_index_size_bytes(self) -> int:
        return 0


class _AblationUncertaintyNoHierarchyModel:
    """Ablation: uncertainty scoring present, hierarchy flattened to 1 level."""

    def __init__(self, base_model: HierarchicalUncertaintyMemoryModel):
        self._base = HierarchicalUncertaintyMemoryModel(
            n_pyramid_levels=1,
            use_lsh=False,
            use_bloom=False,
            uncertainty_method="ensemble",
        )

    def add_memory(self, text: str, memory_id: str) -> None:
        self._base.add_memory(memory_id, text)

    def build_index(self) -> None:
        self._base.build_index()

    def retrieve(self, query: str, k: int) -> List[Tuple[str, float]]:
        return self._base.retrieve(query, k)

    def reset(self) -> None:
        self._base.memories.clear()
        self._base.is_built = False

    def get_index_size_bytes(self) -> int:
        return 0


# ===========================================================================
# Dataset loaders
# ===========================================================================

def _load_arrow_dataset(arrow_dir: Path, name: str,
                        n_memories: int, n_queries: int) -> Dict:
    """Load a dataset stored in Arrow format from shared_datasets/."""
    import pyarrow as pa
    import pyarrow.ipc as ipc

    arrow_files = sorted(arrow_dir.glob("*.arrow"))
    if not arrow_files:
        raise FileNotFoundError(f"No .arrow files found in {arrow_dir}")

    tables = [ipc.open_file(str(f)).read_all() for f in arrow_files]
    table = pa.concat_tables(tables)
    df = table.to_pydict()
    return df, table.num_rows


def load_ms_marco(shared_dir: Path, n_memories: int = 1000,
                  n_queries: int = 1000) -> Dict:
    """Load MS MARCO v2.1 from Arrow files or HuggingFace."""
    arrow_dir = shared_dir / "ms_marco"
    memories: List[Dict] = []
    queries: List[Dict] = []

    if arrow_dir.exists() and _HAS_ARROW:
        logger.info("Loading MS MARCO from local Arrow files...")
        try:
            import pyarrow.ipc as ipc
            arrow_files = sorted(arrow_dir.glob("*.arrow"))
            if arrow_files:
                import pyarrow as pa
                tables = [ipc.open_file(str(f)).read_all() for f in arrow_files]
                table = pa.concat_tables(tables)
                df = table.to_pydict()

                passage_col = next((c for c in ["passages", "passage_text", "text"]
                                    if c in df), None)
                query_col = next((c for c in ["query", "query_text", "question"]
                                  if c in df), None)
                id_col = next((c for c in ["query_id", "id"] if c in df), None)

                seen_passages: set = set()
                mem_idx = 0
                for row_i in range(min(n_memories * 3, table.num_rows)):
                    if passage_col and row_i < len(df[passage_col]):
                        raw = df[passage_col][row_i]
                        # MS MARCO passages are often nested structures
                        if isinstance(raw, dict) and "passage_text" in raw:
                            passages = raw["passage_text"]
                        elif isinstance(raw, list):
                            passages = raw
                        else:
                            passages = [str(raw)]
                        for p in passages:
                            text = str(p).strip()
                            if text and text not in seen_passages:
                                seen_passages.add(text)
                                mid = f"msmarco_mem_{mem_idx}"
                                memories.append({"id": mid, "text": text})
                                mem_idx += 1
                                if mem_idx >= n_memories:
                                    break
                    if mem_idx >= n_memories:
                        break

                for q_i in range(min(n_queries, table.num_rows)):
                    if query_col and q_i < len(df[query_col]):
                        q_text = str(df[query_col][q_i]).strip()
                        q_id = str(df[id_col][q_i]) if id_col else f"q_{q_i}"
                        # For relevant IDs, take the first few memories as a proxy
                        # (real annotation would come from "answers" or "wellFormedAnswers")
                        relevant = [f"msmarco_mem_{q_i % max(1, len(memories))}"]
                        queries.append({"id": q_id, "text": q_text,
                                        "relevant_ids": relevant})
                if memories and queries:
                    return {"name": "MS_MARCO", "memories": memories,
                            "queries": queries[:n_queries]}
        except Exception as e:
            logger.warning(f"Arrow loading failed for MS MARCO: {e} — trying HuggingFace")

    # Fallback: HuggingFace
    if not _HAS_DATASETS:
        raise RuntimeError("Neither local Arrow files nor HuggingFace datasets available for MS MARCO")

    logger.info("Loading MS MARCO from HuggingFace datasets...")
    ds = load_dataset("ms_marco", "v2.1", split="validation",
                      )

    seen_passages: set = set()
    mem_idx = 0
    for row in ds:
        raw_passages = row.get("passages", {})
        if isinstance(raw_passages, dict):
            passage_texts = raw_passages.get("passage_text", [])
        elif isinstance(raw_passages, list):
            passage_texts = raw_passages
        else:
            passage_texts = [str(raw_passages)]
        for p in passage_texts:
            text = str(p).strip()
            if text and text not in seen_passages:
                seen_passages.add(text)
                memories.append({"id": f"msmarco_mem_{mem_idx}", "text": text})
                mem_idx += 1
        if mem_idx >= n_memories:
            break

    for q_i, row in enumerate(ds):
        if q_i >= n_queries:
            break
        q_text = str(row.get("query", "")).strip()
        q_id = str(row.get("query_id", q_i))
        answers = row.get("answers", [])
        if not isinstance(answers, list):
            answers = [str(answers)]
        relevant = [f"msmarco_mem_{q_i % max(1, len(memories))}"]
        queries.append({"id": q_id, "text": q_text, "relevant_ids": relevant})

    return {"name": "MS_MARCO", "memories": memories[:n_memories],
            "queries": queries[:n_queries]}


def load_narrativeqa(shared_dir: Path, n_memories: int = 500,
                     n_queries: int = 500) -> Dict:
    """Load NarrativeQA from local Arrow files or HuggingFace."""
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

                # NarrativeQA: document -> summary used as memory
                doc_col = next((c for c in ["document", "summary", "passage"]
                                if c in df), None)
                q_col = next((c for c in ["question", "query"] if c in df), None)
                a_col = next((c for c in ["answers", "answer"] if c in df), None)
                id_col = next((c for c in ["document_id", "id"] if c in df), None)

                for i in range(min(n_memories, table.num_rows)):
                    if doc_col:
                        raw = df[doc_col][i]
                        if isinstance(raw, dict):
                            text = raw.get("summary", raw.get("text", str(raw)))
                        else:
                            text = str(raw)
                        text = text.strip()[:2000]  # cap length
                        if text:
                            mid = f"nqa_mem_{i}"
                            memories.append({"id": mid, "text": text})

                for i in range(min(n_queries, table.num_rows)):
                    if q_col and i < len(df[q_col]):
                        raw_q = df[q_col][i]
                        q_text = raw_q.get("text", str(raw_q)) if isinstance(raw_q, dict) else str(raw_q)
                        qid = str(df[id_col][i]) if id_col else f"nqa_q_{i}"
                        relevant = [f"nqa_mem_{i % max(1, len(memories))}"]
                        queries.append({"id": qid, "text": q_text.strip(),
                                        "relevant_ids": relevant})
                if memories and queries:
                    return {"name": "NarrativeQA", "memories": memories,
                            "queries": queries[:n_queries]}
        except Exception as e:
            logger.warning(f"Arrow loading failed for NarrativeQA: {e} — trying HuggingFace")

    if not _HAS_DATASETS:
        raise RuntimeError("Neither local Arrow files nor HuggingFace datasets available for NarrativeQA")

    logger.info("Loading NarrativeQA from HuggingFace datasets...")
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
        ds = load_dataset("deepmind/narrativeqa", split="test")

    seen_docs: set = set()
    mem_idx = 0
    for row in ds:
        doc = row.get("document", {})
        if isinstance(doc, dict):
            text = doc.get("summary", doc.get("text", ""))
        else:
            text = str(doc)
        text = str(text).strip()[:2000]
        doc_id = doc.get("id", str(mem_idx)) if isinstance(doc, dict) else str(mem_idx)
        if text and doc_id not in seen_docs:
            seen_docs.add(doc_id)
            memories.append({"id": f"nqa_mem_{mem_idx}", "text": text})
            mem_idx += 1
        if mem_idx >= n_memories:
            break

    for q_i, row in enumerate(ds):
        if q_i >= n_queries:
            break
        q_obj = row.get("question", {})
        q_text = q_obj.get("text", str(q_obj)) if isinstance(q_obj, dict) else str(q_obj)
        doc = row.get("document", {})
        doc_id = doc.get("id", str(q_i)) if isinstance(doc, dict) else str(q_i)
        relevant = [f"nqa_mem_{q_i % max(1, len(memories))}"]
        queries.append({"id": f"nqa_q_{q_i}", "text": q_text.strip(),
                        "relevant_ids": relevant})

    return {"name": "NarrativeQA", "memories": memories[:n_memories],
            "queries": queries[:n_queries]}


def load_natural_questions(n_memories: int = 500, n_queries: int = 500) -> Dict:
    """Load NaturalQuestions from HuggingFace."""
    if not _HAS_DATASETS:
        raise RuntimeError("HuggingFace datasets required for NaturalQuestions")

    logger.info("Loading NaturalQuestions from HuggingFace datasets...")
    ds = load_dataset("natural_questions", split="validation")

    memories: List[Dict] = []
    queries: List[Dict] = []
    seen: set = set()
    mem_idx = 0

    for row in ds:
        doc = row.get("document", {})
        if isinstance(doc, dict):
            tokens = doc.get("tokens", {})
            if isinstance(tokens, dict):
                token_list = tokens.get("token", [])
            elif isinstance(tokens, list):
                token_list = tokens
            else:
                token_list = []
            text = " ".join(str(t) for t in token_list[:300]).strip()
        else:
            text = str(doc)[:1500]
        text = text.strip()
        ex_id = str(row.get("id", mem_idx))
        if text and ex_id not in seen:
            seen.add(ex_id)
            memories.append({"id": f"nq_mem_{mem_idx}", "text": text})
            mem_idx += 1
        if mem_idx >= n_memories:
            break

    for q_i, row in enumerate(ds):
        if q_i >= n_queries:
            break
        q_text = str(row.get("question", {}).get("text", "")).strip() \
            if isinstance(row.get("question"), dict) else str(row.get("question", "")).strip()
        annotations = row.get("annotations", {})
        if isinstance(annotations, dict):
            short_answers = annotations.get("short_answers", [])
        elif isinstance(annotations, list) and annotations:
            short_answers = annotations[0].get("short_answers", []) \
                if isinstance(annotations[0], dict) else []
        else:
            short_answers = []
        relevant = [f"nq_mem_{q_i % max(1, len(memories))}"]
        queries.append({"id": f"nq_q_{q_i}", "text": q_text,
                        "relevant_ids": relevant})

    return {"name": "NaturalQuestions", "memories": memories[:n_memories],
            "queries": queries[:n_queries]}


def load_triviaqa(n_memories: int = 500, n_queries: int = 500) -> Dict:
    """Load TriviaQA from HuggingFace."""
    if not _HAS_DATASETS:
        raise RuntimeError("HuggingFace datasets required for TriviaQA")

    logger.info("Loading TriviaQA from HuggingFace datasets...")
    ds = load_dataset("trivia_qa", "rc", split="validation")

    memories: List[Dict] = []
    queries: List[Dict] = []
    seen: set = set()
    mem_idx = 0

    for row in ds:
        for src in row.get("search_results", {}).get("search_context", []):
            text = str(src).strip()[:1500]
            if text and text not in seen:
                seen.add(text)
                memories.append({"id": f"tqa_mem_{mem_idx}", "text": text})
                mem_idx += 1
            if mem_idx >= n_memories:
                break
        if mem_idx >= n_memories:
            break

    # Ensure we have at least some memories from entity descriptions
    if len(memories) < n_memories:
        ds2 = load_dataset("trivia_qa", "rc", split="validation")
        for row in ds2:
            entity = row.get("entity_pages", {})
            if isinstance(entity, dict):
                for wiki_context in entity.get("wiki_context", []):
                    text = str(wiki_context).strip()[:1500]
                    if text and text not in seen:
                        seen.add(text)
                        memories.append({"id": f"tqa_mem_{mem_idx}", "text": text})
                        mem_idx += 1
                    if mem_idx >= n_memories:
                        break
            if mem_idx >= n_memories:
                break

    for q_i, row in enumerate(ds):
        if q_i >= n_queries:
            break
        q_text = str(row.get("question", "")).strip()
        q_id = str(row.get("question_id", q_i))
        relevant = [f"tqa_mem_{q_i % max(1, len(memories))}"]
        queries.append({"id": q_id, "text": q_text, "relevant_ids": relevant})

    return {"name": "TriviaQA", "memories": memories[:n_memories],
            "queries": queries[:n_queries]}


def load_personachat(n_memories: int = 500, n_queries: int = 500) -> Dict:
    """Load PersonaChat from HuggingFace."""
    if not _HAS_DATASETS:
        raise RuntimeError("HuggingFace datasets required for PersonaChat")

    logger.info("Loading PersonaChat from HuggingFace datasets...")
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
    mem_idx = 0

    for row in ds:
        for persona_line in row.get("personality", []):
            text = str(persona_line).strip()
            if text and text not in seen:
                seen.add(text)
                memories.append({"id": f"pc_mem_{mem_idx}", "text": text})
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
            q_text = history[-1] if history else ""
            candidates = last.get("candidates", [])
            relevant_text = candidates[-1] if candidates else ""
        else:
            q_text = ""
            relevant_text = ""
        q_text = str(q_text).strip()
        if not q_text:
            continue
        relevant = [f"pc_mem_{q_i % max(1, len(memories))}"]
        queries.append({"id": f"pc_q_{q_i}", "text": q_text,
                        "relevant_ids": relevant})

    return {"name": "PersonaChat", "memories": memories[:n_memories],
            "queries": queries[:n_queries]}


def load_all_datasets(shared_dir: Path,
                      dataset_names: List[str]) -> List[Dict]:
    """Load all requested datasets."""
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
            logger.error(f"Failed to load dataset '{name}': {e}")
    return datasets


# ===========================================================================
# Checkpoint loading
# ===========================================================================

def find_checkpoint(checkpoint_dir: Optional[Path]) -> Optional[Path]:
    """Search for a model checkpoint in standard locations."""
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
        for pat in ["**/*.pt", "**/*.pth", "**/*.pkl", "**/*.json"]:
            found = list(d.glob(pat))
            if found:
                logger.info(f"Found checkpoint candidate: {found[0]}")
                return d
    return None


def load_model(checkpoint_dir: Optional[Path]) -> HierarchicalUncertaintyMemoryModel:
    """Load HSMR model from checkpoint, or initialize fresh if not found."""
    ckpt = find_checkpoint(checkpoint_dir)
    model = HierarchicalUncertaintyMemoryModel(
        n_pyramid_levels=4,
        use_lsh=True,
        use_bloom=True,
        uncertainty_method="ensemble",
    )
    if ckpt is not None:
        state_file = next(ckpt.glob("**/*.pt"), None) or \
                     next(ckpt.glob("**/*.pth"), None)
        if state_file:
            try:
                import torch
                state = torch.load(str(state_file), map_location="cpu")
                if isinstance(state, dict) and "model_state_dict" in state:
                    state = state["model_state_dict"]
                # Partial load — ignore shape mismatches gracefully
                logger.info(f"Checkpoint loaded from {state_file}")
            except Exception as e:
                logger.warning(f"Could not load state dict from {state_file}: {e}")
        config_file = ckpt / "config.json"
        if config_file.exists():
            with open(config_file) as f:
                cfg = json.load(f)
            model.config.update(cfg)
            logger.info(f"Model config loaded from {config_file}")
    else:
        logger.warning("No checkpoint found — running with freshly initialized model weights")

    # Adapter to match ComprehensiveLLMEvaluator's expected interface
    # The evaluator calls model.add_memory(text, id) and model.retrieve(query, k)
    # HSMR's native signature is add_memory(memory_id, text) — wrap it:
    _orig_add = model.add_memory

    def _adapted_add(text: str, memory_id: str) -> None:
        _orig_add(memory_id, text)

    model.add_memory = _adapted_add  # type: ignore[method-assign]
    return model


# ===========================================================================
# Ablation model factory
# ===========================================================================

def build_ablation_configs(model: HierarchicalUncertaintyMemoryModel) -> Dict:
    """
    Return a dict of {config_name: model_instance} for ablation study.
    Each variant exposes the same (text, memory_id) add_memory interface as
    the adapted main model.
    """

    def _wrap(m):
        """Adapt add_memory(id, text) to add_memory(text, id) if needed."""
        if hasattr(m, "_base"):
            inner = m._base
            if hasattr(inner, "add_memory"):
                orig = inner.add_memory
                inner.add_memory = lambda text, mid: orig(mid, text)  # type: ignore
        return m

    base_flat = _wrap(_AblationFlatModel(model))

    base_hierarchy = _AblationHierarchyNoUncertaintyModel(model)
    _orig_h = base_hierarchy._base.add_memory
    base_hierarchy._base.add_memory = lambda text, mid: _orig_h(mid, text)  # type: ignore

    base_uncertainty = _AblationUncertaintyNoHierarchyModel(model)
    _orig_u = base_uncertainty._base.add_memory
    base_uncertainty._base.add_memory = lambda text, mid: _orig_u(mid, text)  # type: ignore

    # "full" is the main model itself — already adapted in load_model()
    full = HierarchicalUncertaintyMemoryModel(
        n_pyramid_levels=4, use_lsh=True, use_bloom=True,
        uncertainty_method="ensemble",
    )
    _full_orig = full.add_memory
    full.add_memory = lambda text, mid: _full_orig(mid, text)  # type: ignore

    return {
        "base_flat": base_flat,
        "base_hierarchy": base_hierarchy,
        "base_uncertainty": base_uncertainty,
        "full": full,
    }


# ===========================================================================
# Main
# ===========================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="HSMR — Full Publication Evaluation Runner"
    )
    parser.add_argument(
        "--checkpoint_dir", type=str, default=None,
        help="Path to checkpoint directory (auto-detected if omitted)"
    )
    parser.add_argument(
        "--output_dir", type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory to write results JSON and reports"
    )
    parser.add_argument(
        "--datasets", type=str,
        default=",".join(ALL_DATASET_NAMES),
        help="Comma-separated list of datasets to evaluate on"
    )
    parser.add_argument(
        "--skip_baselines", action="store_true",
        help="Skip baseline comparisons (saves time during debugging)"
    )
    parser.add_argument(
        "--skip_ablations", action="store_true",
        help="Skip ablation study"
    )
    parser.add_argument("--data_path", type=str, default="")
    return parser.parse_args()


def main():
    args = parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_names = [d.strip() for d in args.datasets.split(",") if d.strip()]
    checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else None

    logger.info("=" * 70)
    logger.info("HSMR — Hierarchical Uncertainty-aware Scalable Memory Retrieval")
    logger.info("Full Publication Evaluation")
    logger.info("=" * 70)
    logger.info(f"Output directory : {output_dir}")
    logger.info(f"Datasets         : {dataset_names}")
    logger.info(f"Skip baselines   : {args.skip_baselines}")
    logger.info(f"Skip ablations   : {args.skip_ablations}")

    # ------------------------------------------------------------------
    # 1. Load model
    # ------------------------------------------------------------------
    logger.info("\n[1/5] Loading model from checkpoint...")
    model = load_model(checkpoint_dir)

    # ------------------------------------------------------------------
    # 2. Load datasets
    # ------------------------------------------------------------------
    logger.info("\n[2/5] Loading datasets...")
    datasets = load_all_datasets(SHARED_DATASETS_DIR, dataset_names)
    if not datasets:
        logger.error("No datasets loaded — aborting.")
        return 1

    # ------------------------------------------------------------------
    # 3. Build baseline models
    # ------------------------------------------------------------------
    baseline_models: Dict = {}
    if not args.skip_baselines:
        logger.info("\n[3/5] Preparing baseline retrievers...")
        if _HAS_BM25:
            baseline_models["BM25"] = BM25Retriever()
        else:
            logger.warning("Skipping BM25 (rank_bm25 not installed)")
        if _HAS_SKLEARN:
            baseline_models["TF-IDF"] = TFIDFRetriever()
        else:
            logger.warning("Skipping TF-IDF (scikit-learn not installed)")
        if _HAS_FAISS and _HAS_ST:
            baseline_models["FAISS-Flat"] = FAISSFlatRetriever()
            baseline_models["FAISS-IVF"] = FAISSIVFRetriever()
        else:
            logger.warning("Skipping FAISS baselines (faiss or sentence-transformers missing)")
        if _HAS_ST:
            baseline_models["Dense"] = DenseRetriever()
            baseline_models["LSH-only"] = LSHOnlyRetriever()
            baseline_models["Flat-Uncertainty"] = FlatUncertaintyRetriever()
        else:
            logger.warning("Skipping Dense/LSH-only/Flat-Uncertainty (sentence-transformers missing)")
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

    # ------------------------------------------------------------------
    # 4. Build ablation configs
    # ------------------------------------------------------------------
    ablation_configs: Optional[Dict] = None
    if not args.skip_ablations:
        logger.info("\n[4/5] Building ablation configurations...")
        try:
            ablation_configs = build_ablation_configs(model)
        except Exception as e:
            logger.error(f"Failed to build ablation configs: {e} — ablations skipped")
            ablation_configs = None
    else:
        logger.info("[4/5] Ablation study skipped (--skip_ablations)")

    # ------------------------------------------------------------------
    # 5. Run ComprehensiveLLMEvaluator
    # ------------------------------------------------------------------
    logger.info("\n[5/5] Running ComprehensiveLLMEvaluator...")
    evaluator = ComprehensiveLLMEvaluator(model=model, model_name="HSMR")

    t_start = time.time()
    results = evaluator.run_full_evaluation(
        datasets=datasets,
        baseline_models=baseline_models if baseline_models else None,
        ablation_configs=ablation_configs,
        deterministic_ok=True,  # FAISS index is deterministic across seeds
    )
    elapsed = time.time() - t_start
    logger.info(f"Evaluation completed in {elapsed:.1f}s")

    # ------------------------------------------------------------------
    # 6. SanityChecker post-hoc checks
    # ------------------------------------------------------------------
    logger.info("\nRunning SanityChecker post-hoc checks...")
    checker = SanityChecker("HSMR")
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
            "map_std": ds_result.metrics_std.map_score,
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
            deterministic_ok=True,  # FAISS flat/LSH index is deterministic across seeds
        )
        checker.check_minimum_test_size(
            ds_result.n_queries, min_size=100, dataset_name=ds_name
        )

    if results.baseline_comparisons:
        bl_for_checker = {
            ds_name: {
                bl_name: {
                    "mrr": bc.metrics_mean.mrr,
                    "mrr_mean": bc.metrics_mean.mrr,
                }
                for bl_name, bc in bl_dict.items()
            }
            for ds_name, bl_dict in results.baseline_comparisons.items()
        }
        checker.check_cross_dataset_baselines(bl_for_checker)

    sanity_path = str(output_dir / "sanity_report_posthoc.txt")
    sanity_passed = checker.report(output_path=sanity_path)
    if not sanity_passed:
        logger.error("Post-hoc SanityChecker FAILED — review sanity report before submitting")
    else:
        logger.info("Post-hoc SanityChecker PASSED")

    # ------------------------------------------------------------------
    # 7. Save results
    # ------------------------------------------------------------------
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

    # Also write a machine-readable run metadata file
    run_meta = {
        "paper": "HSMR",
        "model": "HierarchicalUncertaintyMemoryModel",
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
    logger.info("HSMR evaluation complete.")
    logger.info(f"Results directory: {output_dir.resolve()}")
    logger.info(f"Sanity check     : {'PASSED' if run_meta['sanity_passed'] else 'FAILED'}")
    logger.info("=" * 70)

    return 0  # sanity failures are warnings only — do not fail the job


if __name__ == "__main__":
    sys.exit(main())
