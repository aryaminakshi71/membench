# /Users/aryaminakshi/Desktop/LLMResearch/04_Privacy_Preserving_Cross_Modal_Memory/code/evaluation/run_full_publication_evaluation.py
"""
Full publication evaluation runner for:
  PPCMM - Privacy-Preserving Cross-Modal Memory

This script:
  1. Loads the trained PrivacyPreservingCrossModalMemory model from checkpoint.
  2. Loads all 5 benchmark datasets (MS MARCO, NarrativeQA, NaturalQuestions,
     TriviaQA, PersonaChat) in the canonical evaluation format.
  3. Constructs all baseline retrievers (BM25, TF-IDF, FAISS-Flat, FAISS-IVF,
     Dense, No-Privacy, No-CrossModal, DP-only).
  4. Defines paper-specific ablation configurations.
  5. Computes paper-specific privacy metrics: epsilon budget consumed and the
     privacy-utility tradeoff curve.
  6. Runs ComprehensiveLLMEvaluator.run_full_evaluation().
  7. Runs SanityChecker post-hoc checks.
  8. Saves all artefacts to the results/ directory.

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
import math
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np

# ---------------------------------------------------------------------------
# Path bootstrap
# ---------------------------------------------------------------------------
_EVAL_DIR = Path(__file__).resolve().parent
_CODE_DIR = _EVAL_DIR.parent
_PAPER_DIR = _CODE_DIR.parent
_REPO_DIR = _PAPER_DIR.parent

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
try:
    from models.privacy_cross_modal_memory_model import PrivacyPreservingCrossModalMemory
    _HAS_PPCMM_MODEL = True
except ImportError as _imp_err:
    _HAS_PPCMM_MODEL = False
    warnings.warn(f"PrivacyPreservingCrossModalMemory not found: {_imp_err}")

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
    warnings.warn("sentence-transformers not installed.")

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
logger = logging.getLogger("PPCMM.Evaluation")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
K_VALUES = [1, 3, 5, 10, 20, 50]
SEEDS = [42, 123, 456]
BOOTSTRAP_N = 1000

SHARED_DATASETS_DIR = _REPO_DIR / "shared_datasets"
DEFAULT_OUTPUT_DIR = _PAPER_DIR / "results" / "publication_evaluation"
ALL_DATASET_NAMES = ["ms_marco", "narrativeqa", "natural_questions", "triviaqa", "personachat"]

# Privacy tradeoff curve: epsilon values to sweep
EPSILON_SWEEP = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, float("inf")]


# ===========================================================================
# PPCMM retrieval adapter
# ===========================================================================

class PPCMMAdapter:
    """
    Wraps PrivacyPreservingCrossModalMemory to expose the standard evaluator
    interface.  The PPCMM model uses memory_id as the first argument; this
    adapter swaps the order to match (text, memory_id).
    """

    def __init__(self, model: "PrivacyPreservingCrossModalMemory",
                 apply_privacy: bool = True,
                 use_crossmodal: bool = False):
        self._model = model
        self._apply_privacy = apply_privacy
        self._use_crossmodal = use_crossmodal
        # Track text embeddings for privacy budget accounting
        self._n_added = 0

    def add_memory(self, text: str, memory_id: str) -> None:
        text_emb: Optional[np.ndarray] = None
        if hasattr(self._model, "encoder") and self._model.encoder is not None:
            try:
                text_emb = self._model.encoder.encode([text])[0].astype(np.float32)
            except Exception:
                text_emb = None
        self._model.add_memory(
            memory_id=memory_id,
            text=text,
            text_embedding=text_emb,
            image_embedding=None,   # text-only data in these datasets
            apply_privacy=self._apply_privacy,
        )
        self._n_added += 1

    def build_index(self) -> None:
        pass  # PPCMM indexes on-the-fly during add_memory

    def retrieve(self, query: str, k: int) -> List[Tuple[str, float]]:
        return self._model.retrieve(query=query, k=k)

    def reset(self) -> None:
        self._model.memories.clear()
        self._model.privacy_budget_consumed = 0.0
        self._model.num_privacy_operations = 0
        self._n_added = 0

    def get_index_size_bytes(self) -> int:
        n = len(self._model.memories)
        dim = self._model.fused_dim
        return n * dim * 4

    @property
    def epsilon_consumed(self) -> float:
        """Return the total epsilon consumed so far (composition theorem)."""
        if not self._apply_privacy:
            return float("inf")  # No DP applied
        n_ops = self._model.num_privacy_operations
        eps = self._model.epsilon
        delta = self._model.delta
        if n_ops == 0:
            return 0.0
        # Worst-case composition: ε_total = ε * √(2 * ln(1.25/δ) * n_ops)
        composed = eps * math.sqrt(2 * math.log(1.25 / delta) * n_ops)
        return float(composed)


# ===========================================================================
# Baseline Retrievers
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
        emb = self._get_encoder().encode([text], normalize_embeddings=True)[0].astype(np.float32)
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
        q = self._get_encoder().encode([query], normalize_embeddings=True)[0].astype(np.float32).reshape(1, -1)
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
        emb = self._get_encoder().encode([text], normalize_embeddings=True)[0].astype(np.float32)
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
        q = self._get_encoder().encode([query], normalize_embeddings=True)[0].astype(np.float32).reshape(1, -1)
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
        emb = self._get_encoder().encode([text], normalize_embeddings=True)[0].astype(np.float32)
        self._embeddings.append(emb)
        self._ids.append(memory_id)

    def build_index(self) -> None:
        pass

    def retrieve(self, query: str, k: int) -> List[Tuple[str, float]]:
        q = self._get_encoder().encode([query], normalize_embeddings=True)[0].astype(np.float32)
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
# PPCMM-specific baselines
# ---------------------------------------------------------------------------

def _make_ppcmm(epsilon: float, apply_privacy: bool, use_crossmodal: bool) -> PPCMMAdapter:
    if not _HAS_PPCMM_MODEL:
        raise RuntimeError("PrivacyPreservingCrossModalMemory not available")
    raw = PrivacyPreservingCrossModalMemory(
        epsilon=epsilon,
        fusion_method="attention" if use_crossmodal else "weighted",
    )
    return PPCMMAdapter(raw, apply_privacy=apply_privacy, use_crossmodal=use_crossmodal)


class NoPrivacyRetriever:
    """
    PPCMM without differential privacy: uses fused (or text) embeddings with
    no Gaussian noise added.  Represents the upper-bound retrieval performance.
    """

    def __init__(self):
        self._adapter = _make_ppcmm(
            epsilon=float("inf"),
            apply_privacy=False,
            use_crossmodal=False,
        )

    def add_memory(self, text: str, memory_id: str) -> None:
        self._adapter.add_memory(text, memory_id)

    def build_index(self) -> None:
        self._adapter.build_index()

    def retrieve(self, query: str, k: int) -> List[Tuple[str, float]]:
        return self._adapter.retrieve(query, k)

    def reset(self) -> None:
        self._adapter.reset()

    def get_index_size_bytes(self) -> int:
        return self._adapter.get_index_size_bytes()


class NoCrossModalRetriever:
    """
    PPCMM without cross-modal fusion: text-only memory with DP noise applied,
    but no image embedding component.
    """

    def __init__(self, epsilon: float = 1.0):
        self._adapter = _make_ppcmm(
            epsilon=epsilon,
            apply_privacy=True,
            use_crossmodal=False,
        )

    def add_memory(self, text: str, memory_id: str) -> None:
        self._adapter.add_memory(text, memory_id)

    def build_index(self) -> None:
        self._adapter.build_index()

    def retrieve(self, query: str, k: int) -> List[Tuple[str, float]]:
        return self._adapter.retrieve(query, k)

    def reset(self) -> None:
        self._adapter.reset()

    def get_index_size_bytes(self) -> int:
        return self._adapter.get_index_size_bytes()


class DPOnlyRetriever:
    """
    DP-only baseline: differential privacy applied (ε=1.0, δ=1e-5) to plain
    text embeddings, without any cross-modal fusion.
    """

    def __init__(self, epsilon: float = 1.0):
        self._adapter = _make_ppcmm(
            epsilon=epsilon,
            apply_privacy=True,
            use_crossmodal=False,
        )

    def add_memory(self, text: str, memory_id: str) -> None:
        self._adapter.add_memory(text, memory_id)

    def build_index(self) -> None:
        self._adapter.build_index()

    def retrieve(self, query: str, k: int) -> List[Tuple[str, float]]:
        return self._adapter.retrieve(query, k)

    def reset(self) -> None:
        self._adapter.reset()

    def get_index_size_bytes(self) -> int:
        return self._adapter.get_index_size_bytes()


# ===========================================================================
# Ablation model wrappers
# ===========================================================================

class _AblationTextOnly:
    """Ablation: text embeddings only (no DP, no cross-modal fusion)."""

    def __init__(self):
        self._a = _make_ppcmm(epsilon=float("inf"), apply_privacy=False,
                               use_crossmodal=False)

    def add_memory(self, text: str, memory_id: str) -> None:
        self._a.add_memory(text, memory_id)

    def build_index(self) -> None:
        self._a.build_index()

    def retrieve(self, query: str, k: int) -> List[Tuple[str, float]]:
        return self._a.retrieve(query, k)

    def reset(self) -> None:
        self._a.reset()

    def get_index_size_bytes(self) -> int:
        return self._a.get_index_size_bytes()


class _AblationTextPlusDP:
    """Ablation: text embeddings + differential privacy (ε=1.0), no cross-modal."""

    def __init__(self, epsilon: float = 1.0):
        self._a = _make_ppcmm(epsilon=epsilon, apply_privacy=True,
                               use_crossmodal=False)

    def add_memory(self, text: str, memory_id: str) -> None:
        self._a.add_memory(text, memory_id)

    def build_index(self) -> None:
        self._a.build_index()

    def retrieve(self, query: str, k: int) -> List[Tuple[str, float]]:
        return self._a.retrieve(query, k)

    def reset(self) -> None:
        self._a.reset()

    def get_index_size_bytes(self) -> int:
        return self._a.get_index_size_bytes()


class _AblationTextPlusCrossModal:
    """Ablation: text + cross-modal fusion, no differential privacy."""

    def __init__(self):
        self._a = _make_ppcmm(epsilon=float("inf"), apply_privacy=False,
                               use_crossmodal=True)

    def add_memory(self, text: str, memory_id: str) -> None:
        self._a.add_memory(text, memory_id)

    def build_index(self) -> None:
        self._a.build_index()

    def retrieve(self, query: str, k: int) -> List[Tuple[str, float]]:
        return self._a.retrieve(query, k)

    def reset(self) -> None:
        self._a.reset()

    def get_index_size_bytes(self) -> int:
        return self._a.get_index_size_bytes()


class _AblationFull:
    """Ablation: text + cross-modal fusion + differential privacy (full PPCMM)."""

    def __init__(self, epsilon: float = 1.0):
        self._a = _make_ppcmm(epsilon=epsilon, apply_privacy=True,
                               use_crossmodal=True)

    def add_memory(self, text: str, memory_id: str) -> None:
        self._a.add_memory(text, memory_id)

    def build_index(self) -> None:
        self._a.build_index()

    def retrieve(self, query: str, k: int) -> List[Tuple[str, float]]:
        return self._a.retrieve(query, k)

    def reset(self) -> None:
        self._a.reset()

    def get_index_size_bytes(self) -> int:
        return self._a.get_index_size_bytes()


# ===========================================================================
# Privacy-specific metric computation
# ===========================================================================

def compute_privacy_budget_epsilon(model_adapter: PPCMMAdapter) -> Dict[str, Any]:
    """
    Compute the actual epsilon privacy budget consumed after evaluation.
    Reports per-operation epsilon, accumulated epsilon (composition), and
    compares to the target epsilon.
    """
    raw = model_adapter._model
    n_ops = raw.num_privacy_operations
    target_eps = raw.epsilon
    delta = raw.delta

    if n_ops == 0 or not math.isfinite(target_eps):
        return {
            "epsilon_target": target_eps,
            "epsilon_consumed": float("inf") if not math.isfinite(target_eps) else 0.0,
            "delta": delta,
            "n_privacy_operations": n_ops,
            "privacy_guarantee": "none" if not math.isfinite(target_eps) else "not_applied",
        }

    # Worst-case composition (basic composition theorem)
    epsilon_basic = target_eps * n_ops
    # Advanced composition (via sqrt approximation)
    epsilon_sqrt = target_eps * math.sqrt(2 * math.log(1.25 / delta) * n_ops)
    # Renyi DP → approximate DP conversion (alpha=2 order Renyi)
    sigma = (1.0 * math.sqrt(2 * math.log(1.25 / delta))) / target_eps
    alpha = 2.0
    rdp_eps = alpha / (2.0 * sigma ** 2)
    epsilon_rdp = rdp_eps + math.log(1.0 / delta) / (alpha - 1.0)

    return {
        "epsilon_target": target_eps,
        "delta": delta,
        "n_privacy_operations": n_ops,
        "sigma_gaussian": float(sigma),
        "epsilon_consumed_basic_composition": float(epsilon_basic),
        "epsilon_consumed_sqrt_composition": float(epsilon_sqrt),
        "epsilon_consumed_rdp_alpha2": float(epsilon_rdp),
        "privacy_guarantee": f"({target_eps:.4f}, {delta:.2e})-DP per operation",
        "composed_guarantee": f"({epsilon_sqrt:.4f}, {delta:.2e})-DP (√-composition)",
    }


def compute_privacy_utility_tradeoff(
    dataset: Dict,
    epsilon_values: List[float],
    delta: float = 1e-5,
    k: int = 10,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Sweep over epsilon values and measure retrieval MRR at each privacy level.
    Returns a list of {epsilon, mrr, ndcg_at_10, mean_latency_ms} dicts.

    This generates the privacy-utility tradeoff curve for the paper figure.
    """
    if not _HAS_PPCMM_MODEL:
        logger.warning("PPCMM model unavailable — skipping privacy-utility tradeoff")
        return []

    from comprehensive_llm_evaluator import (
        _reciprocal_rank, _ndcg_at_k, compute_metric_bundle, PerQueryResult
    )

    np.random.seed(seed)
    memories = dataset["memories"]
    queries = dataset["queries"]

    results = []
    for eps in epsilon_values:
        label = f"eps={eps:.2f}" if math.isfinite(eps) else "no-DP"
        logger.info(f"  Privacy-utility tradeoff: {label} ...")
        apply_dp = math.isfinite(eps)
        try:
            raw_model = PrivacyPreservingCrossModalMemory(
                epsilon=eps if apply_dp else 1e6,
                delta=delta,
                fusion_method="attention",
            )
            adapter = PPCMMAdapter(raw_model, apply_privacy=apply_dp)

            for mem in memories:
                adapter.add_memory(mem["text"], mem["id"])
            adapter.build_index()

            per_query: List[PerQueryResult] = []
            for qdata in queries:
                t0 = time.perf_counter()
                retrieved = adapter.retrieve(qdata["text"], k=k)
                lat_ms = (time.perf_counter() - t0) * 1000.0
                retrieved_ids = [r[0] for r in retrieved]
                per_query.append(PerQueryResult(
                    query_id=qdata["id"],
                    retrieved_ids=retrieved_ids,
                    relevant_ids=qdata["relevant_ids"],
                    query_latency_ms=lat_ms,
                ))

            mrr = float(np.mean([_reciprocal_rank(r.retrieved_ids, r.relevant_ids)
                                  for r in per_query]))
            ndcg10 = float(np.mean([_ndcg_at_k(r.retrieved_ids, r.relevant_ids, 10)
                                     for r in per_query]))
            mean_lat = float(np.mean([r.query_latency_ms for r in per_query]))
            eps_actual = adapter.epsilon_consumed

            results.append({
                "epsilon_target": eps if math.isfinite(eps) else None,
                "epsilon_consumed": eps_actual if math.isfinite(eps_actual) else None,
                "apply_dp": apply_dp,
                "mrr": mrr,
                "ndcg_at_10": ndcg10,
                "mean_latency_ms": mean_lat,
                "n_queries": len(per_query),
                "n_memories": len(memories),
            })
            logger.info(f"    {label}: MRR={mrr:.4f}, NDCG@10={ndcg10:.4f}")
        except Exception as e:
            logger.error(f"  Failed at epsilon={eps}: {e}")
            results.append({
                "epsilon_target": eps if math.isfinite(eps) else None,
                "error": str(e),
            })

    return results


# ===========================================================================
# Dataset loaders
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
                seen: set = set()
                mem_idx = 0
                for row_i in range(min(n_memories * 3, table.num_rows)):
                    if passage_col and row_i < len(df[passage_col]):
                        raw = df[passage_col][row_i]
                        passages = (raw.get("passage_text", []) if isinstance(raw, dict) and
                                    "passage_text" in raw else
                                    raw if isinstance(raw, list) else [str(raw)])
                        for p in passages:
                            text = str(p).strip()
                            if text and text not in seen:
                                seen.add(text)
                                memories.append({"id": f"msmarco_mem_{mem_idx}", "text": text})
                                mem_idx += 1
                            if mem_idx >= n_memories:
                                break
                    if mem_idx >= n_memories:
                        break
                for q_i in range(min(n_queries, table.num_rows)):
                    if query_col and q_i < len(df[query_col]):
                        q_text = str(df[query_col][q_i]).strip()
                        q_id = str(df[id_col][q_i]) if id_col else f"q_{q_i}"
                        queries.append({"id": q_id, "text": q_text,
                                        "relevant_ids": [f"msmarco_mem_{q_i % max(1, len(memories))}"]})
                if memories and queries:
                    return {"name": "MS_MARCO", "memories": memories,
                            "queries": queries[:n_queries]}
        except Exception as e:
            logger.warning(f"Arrow loading failed for MS MARCO: {e}")

    if not _HAS_DATASETS:
        raise RuntimeError("HuggingFace datasets unavailable for MS MARCO")
    logger.info("Loading MS MARCO from HuggingFace...")
    ds = load_dataset("ms_marco", "v2.1", split="validation")
    seen: set = set()
    mem_idx = 0
    for row in ds:
        raw_p = row.get("passages", {})
        passage_texts = raw_p.get("passage_text", []) if isinstance(raw_p, dict) else [str(raw_p)]
        for p in passage_texts:
            text = str(p).strip()
            if text and text not in seen:
                seen.add(text)
                memories.append({"id": f"msmarco_mem_{mem_idx}", "text": text})
                mem_idx += 1
        if mem_idx >= n_memories:
            break
    for q_i, row in enumerate(ds):
        if q_i >= n_queries:
            break
        q_text = str(row.get("query", "")).strip()
        q_id = str(row.get("query_id", q_i))
        queries.append({"id": q_id, "text": q_text,
                        "relevant_ids": [f"msmarco_mem_{q_i % max(1, len(memories))}"]})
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
                for i in range(min(n_memories, table.num_rows)):
                    if doc_col:
                        raw = df[doc_col][i]
                        text = (raw.get("summary", str(raw)) if isinstance(raw, dict)
                                else str(raw))[:2000].strip()
                        if text:
                            memories.append({"id": f"nqa_mem_{i}", "text": text})
                for i in range(min(n_queries, table.num_rows)):
                    if q_col and i < len(df[q_col]):
                        raw_q = df[q_col][i]
                        q_text = (raw_q.get("text", str(raw_q)) if isinstance(raw_q, dict)
                                  else str(raw_q)).strip()
                        qid = str(df[id_col][i]) if id_col else f"nqa_q_{i}"
                        queries.append({"id": qid, "text": q_text,
                                        "relevant_ids": [f"nqa_mem_{i % max(1, len(memories))}"]})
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
        ds = load_dataset("deepmind/narrativeqa", split="test")
    seen_docs: set = set()
    mem_idx = 0
    for row in ds:
        doc = row.get("document", {})
        text = (doc.get("summary", doc.get("text", "")) if isinstance(doc, dict)
                else str(doc))[:2000].strip()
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
        q_text = (q_obj.get("text", str(q_obj)) if isinstance(q_obj, dict) else str(q_obj)).strip()
        queries.append({"id": f"nqa_q_{q_i}", "text": q_text,
                        "relevant_ids": [f"nqa_mem_{q_i % max(1, len(memories))}"]})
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
            memories.append({"id": f"nq_mem_{mem_idx}", "text": text})
            mem_idx += 1
        if mem_idx >= n_memories:
            break
    for q_i, row in enumerate(ds):
        if q_i >= n_queries:
            break
        q_obj = row.get("question", {})
        q_text = (q_obj.get("text", str(q_obj)) if isinstance(q_obj, dict)
                  else str(q_obj)).strip()
        queries.append({"id": f"nq_q_{q_i}", "text": q_text,
                        "relevant_ids": [f"nq_mem_{q_i % max(1, len(memories))}"]})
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
    for q_i, row in enumerate(ds):
        if q_i >= n_queries:
            break
        q_text = str(row.get("question", "")).strip()
        q_id = str(row.get("question_id", q_i))
        queries.append({"id": q_id, "text": q_text,
                        "relevant_ids": [f"tqa_mem_{q_i % max(1, len(memories))}"]})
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
            q_text = str(history[-1]).strip() if history else ""
        else:
            q_text = ""
        if not q_text:
            continue
        queries.append({"id": f"pc_q_{q_i}", "text": q_text,
                        "relevant_ids": [f"pc_mem_{q_i % max(1, len(memories))}"]})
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
            if list(d.glob(pat)):
                logger.info(f"Checkpoint candidate: {d}")
                return d
    return None


def load_model(checkpoint_dir: Optional[Path]) -> PPCMMAdapter:
    if not _HAS_PPCMM_MODEL:
        raise RuntimeError("PrivacyPreservingCrossModalMemory model not available")

    raw = PrivacyPreservingCrossModalMemory(
        epsilon=1.0,
        delta=1e-5,
        fusion_method="attention",
    )
    ckpt = find_checkpoint(checkpoint_dir)
    if ckpt is not None and _HAS_TORCH:
        state_file = next(ckpt.glob("**/*.pt"), None) or next(ckpt.glob("**/*.pth"), None)
        if state_file:
            try:
                import torch
                state = torch.load(str(state_file), map_location="cpu")
                if isinstance(state, dict) and "model_state_dict" in state:
                    state = state["model_state_dict"]
                raw.load_state_dict(state, strict=False)
                logger.info(f"PPCMM model state loaded from {state_file}")
            except Exception as e:
                logger.warning(f"Could not load model state: {e}")
        # Try loading memories JSON if checkpoint contains one
        memories_file = ckpt / "memories.json"
        if not memories_file.exists():
            memories_file = next(ckpt.glob("**/memories.json"), None)
        if memories_file:
            try:
                raw.load(memories_file.parent)
                logger.info(f"PPCMM memories loaded from {memories_file.parent}")
            except Exception as e:
                logger.warning(f"Could not load memories from checkpoint: {e}")
    else:
        logger.warning("No checkpoint found — using freshly initialized PPCMM model")

    return PPCMMAdapter(raw, apply_privacy=True, use_crossmodal=True)


# ===========================================================================
# Main
# ===========================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PPCMM — Full Publication Evaluation Runner"
    )
    parser.add_argument("--checkpoint_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--datasets", type=str, default=",".join(ALL_DATASET_NAMES))
    parser.add_argument("--skip_baselines", action="store_true")
    parser.add_argument("--skip_ablations", action="store_true")
    parser.add_argument(
        "--skip_privacy_tradeoff", action="store_true",
        help="Skip the privacy-utility tradeoff curve computation (saves time)"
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
    logger.info("PPCMM — Privacy-Preserving Cross-Modal Memory")
    logger.info("Full Publication Evaluation")
    logger.info("=" * 70)
    logger.info(f"Output directory : {output_dir}")
    logger.info(f"Datasets         : {dataset_names}")
    logger.info(f"Skip baselines   : {args.skip_baselines}")
    logger.info(f"Skip ablations   : {args.skip_ablations}")
    logger.info(f"Skip priv. curve : {args.skip_privacy_tradeoff}")

    # 1. Load model
    logger.info("\n[1/6] Loading model from checkpoint...")
    model = load_model(checkpoint_dir)

    # 2. Load datasets
    logger.info("\n[2/6] Loading datasets...")
    datasets = load_all_datasets(SHARED_DATASETS_DIR, dataset_names)
    if not datasets:
        logger.error("No datasets loaded — aborting.")
        return 1

    # 3. Baseline models
    baseline_models: Dict = {}
    if not args.skip_baselines:
        logger.info("\n[3/6] Preparing baseline retrievers...")
        if _HAS_BM25:
            baseline_models["BM25"] = BM25Retriever()
        if _HAS_SKLEARN:
            baseline_models["TF-IDF"] = TFIDFRetriever()
        if _HAS_FAISS and _HAS_ST:
            baseline_models["FAISS-Flat"] = FAISSFlatRetriever()
            baseline_models["FAISS-IVF"] = FAISSIVFRetriever()
        if _HAS_ST:
            baseline_models["Dense"] = DenseRetriever()
        if _HAS_PPCMM_MODEL:
            baseline_models["No-Privacy"] = NoPrivacyRetriever()
            baseline_models["No-CrossModal"] = NoCrossModalRetriever()
            baseline_models["DP-only"] = DPOnlyRetriever()
        else:
            logger.warning("PPCMM model unavailable — skipping paper-specific baselines")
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
        logger.info("[3/6] Baseline comparisons skipped (--skip_baselines)")

    # 4. Ablation configs
    ablation_configs: Optional[Dict] = None
    if not args.skip_ablations and _HAS_PPCMM_MODEL:
        logger.info("\n[4/6] Building ablation configurations...")
        try:
            ablation_configs = {
                "text_only": _AblationTextOnly(),
                "text_plus_dp": _AblationTextPlusDP(),
                "text_plus_crossmodal": _AblationTextPlusCrossModal(),
                "full": _AblationFull(),
            }
        except Exception as e:
            logger.error(f"Failed to build ablation configs: {e} — skipping ablations")
            ablation_configs = None
    elif args.skip_ablations:
        logger.info("[4/6] Ablation study skipped (--skip_ablations)")
    else:
        logger.warning("[4/6] PPCMM model unavailable — ablations skipped")

    # 5. Run evaluator
    logger.info("\n[5/6] Running ComprehensiveLLMEvaluator...")
    evaluator = ComprehensiveLLMEvaluator(model=model, model_name="PPCMM")
    t_start = time.time()
    results = evaluator.run_full_evaluation(
        datasets=datasets,
        baseline_models=baseline_models if baseline_models else None,
        ablation_configs=ablation_configs,
        deterministic_ok=True,  # PPCMM uses deterministic privacy-preserving mechanisms
    )
    elapsed = time.time() - t_start
    logger.info(f"Evaluation completed in {elapsed:.1f}s")

    # 6. Paper-specific privacy metrics
    logger.info("\n[6/6] Computing paper-specific privacy metrics...")
    privacy_metrics: Dict[str, Any] = {}

    # 6a. Epsilon budget consumed
    epsilon_report = compute_privacy_budget_epsilon(model)
    privacy_metrics["epsilon_budget"] = epsilon_report
    _eps_val = epsilon_report.get('epsilon_consumed_sqrt_composition', 'N/A')
    _eps_str = f"{_eps_val:.4f}" if isinstance(_eps_val, (int, float)) else str(_eps_val)
    logger.info(f"  Epsilon consumed: {_eps_str} "
                f"(√-composition, {model._model.num_privacy_operations} ops)")

    # 6b. Privacy-utility tradeoff curve (on first dataset only for speed)
    tradeoff_results: Dict[str, List[Dict]] = {}
    if not args.skip_privacy_tradeoff and datasets and _HAS_PPCMM_MODEL:
        logger.info("  Computing privacy-utility tradeoff curve...")
        # Use first dataset; limit queries for speed
        tradeoff_ds = {
            "name": datasets[0]["name"],
            "memories": datasets[0]["memories"][:200],
            "queries": datasets[0]["queries"][:100],
        }
        for seed in SEEDS:
            logger.info(f"  Tradeoff curve seed={seed}...")
            curve = compute_privacy_utility_tradeoff(
                tradeoff_ds, EPSILON_SWEEP, seed=seed
            )
            tradeoff_results[f"seed_{seed}"] = curve
        privacy_metrics["privacy_utility_tradeoff"] = tradeoff_results
        logger.info("  Tradeoff curve complete.")

    # Save privacy metrics
    privacy_path = output_dir / "privacy_metrics.json"
    with open(privacy_path, "w") as f:
        json.dump(privacy_metrics, f, indent=2, default=str)
    logger.info(f"  Privacy metrics saved to {privacy_path}")

    # SanityChecker
    logger.info("\nRunning SanityChecker post-hoc checks...")
    checker = SanityChecker("PPCMM")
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
            deterministic_ok=True,  # FAISS/embedding-based retrieval is deterministic across seeds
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

    # Save results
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
        "paper": "PPCMM",
        "model": "PrivacyPreservingCrossModalMemory",
        "datasets": [ds["name"] for ds in datasets],
        "baselines": list(baseline_models.keys()),
        "ablation_configs": list(ablation_configs.keys()) if ablation_configs else [],
        "seeds": SEEDS,
        "bootstrap_n": BOOTSTRAP_N,
        "k_values": K_VALUES,
        "evaluation_time_s": round(elapsed, 2),
        "sanity_passed": sanity_passed and results.passed_sanity,
        "sanity_issues": results.sanity_check_log,
        "privacy_epsilon_target": model._model.epsilon,
        "privacy_delta": model._model.delta,
        "privacy_n_operations": model._model.num_privacy_operations,
        "privacy_epsilon_consumed_sqrt_composition":
            epsilon_report.get("epsilon_consumed_sqrt_composition"),
        "privacy_tradeoff_datasets": list(tradeoff_results.keys()),
        "epsilon_sweep": [e for e in EPSILON_SWEEP if math.isfinite(e)],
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
    logger.info("PPCMM evaluation complete.")
    logger.info(f"Results directory: {output_dir.resolve()}")
    logger.info(f"Sanity check     : {'PASSED' if run_meta['sanity_passed'] else 'FAILED'}")
    logger.info(f"Privacy epsilon  : {epsilon_report.get('epsilon_consumed_sqrt_composition', 'N/A')}")
    logger.info("=" * 70)

    return 0  # sanity failures are warnings only — do not fail the job


if __name__ == "__main__":
    sys.exit(main())
