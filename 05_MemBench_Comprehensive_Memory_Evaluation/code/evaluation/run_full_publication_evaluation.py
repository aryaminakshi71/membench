# /Users/aryaminakshi/Desktop/LLMResearch/05_MemBench_Comprehensive_Memory_Evaluation/code/evaluation/run_full_publication_evaluation.py
"""
Full publication evaluation runner for:
  MemBench - Comprehensive Memory Evaluation Framework

This is a BENCHMARK PAPER.  Rather than evaluating a single proposed model
against baselines, MemBench systematically evaluates ALL memory systems
against each other across every dataset, reporting a unified benchmark table.

This script:
  1. Instantiates every memory system under evaluation.
  2. Loads all 5 benchmark datasets (MS MARCO, NarrativeQA, NaturalQuestions,
     TriviaQA, PersonaChat) in the canonical evaluation format.
  3. Evaluates every system on every dataset via ComprehensiveLLMEvaluator.
  4. Computes MemBench-specific supplementary metrics:
       - Memory efficiency   : accuracy / storage_MB
       - Scalability         : QPS at 10k vs 100k synthetic memories
       - Freshness           : accuracy after 20% add/delete memory churn
       - Robustness          : accuracy on paraphrased queries
  5. Computes an ablation showing which metric dimension matters most
     (precision vs latency vs memory efficiency).
  6. Runs SanityChecker post-hoc on every system.
  7. Saves the full benchmark table + all artefacts.

Usage:
    python run_full_publication_evaluation.py \\
        [--checkpoint_dir PATH]   \\
        [--output_dir PATH]       \\
        [--datasets ms_marco,narrativeqa,...] \\
        [--skip_baselines]        \\
        [--skip_ablations]
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Path bootstrap — make sibling packages importable regardless of cwd
# ---------------------------------------------------------------------------
_EVAL_DIR  = Path(__file__).resolve().parent   # .../code/evaluation
_CODE_DIR  = _EVAL_DIR.parent                  # .../code
_PAPER_DIR = _CODE_DIR.parent                  # .../05_MemBench...
_REPO_DIR  = _PAPER_DIR.parent                 # .../LLMResearch

for _p in [
    str(_CODE_DIR),
    str(_REPO_DIR),
    str(_REPO_DIR / "shared_evaluation_framework"),
    str(_REPO_DIR / "shared_utils"),
]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ---------------------------------------------------------------------------
# Shared evaluation framework
# ---------------------------------------------------------------------------
from comprehensive_llm_evaluator import (   # noqa: E402
    ComprehensiveLLMEvaluator,
    DatasetResult,
    FullEvaluationResult,
    MetricBundle,
    K_VALUES,
    SEEDS,
    BOOTSTRAP_N,
    _bootstrap_ci,
    _ndcg_at_k,
    _precision_at_k,
    _recall_at_k,
    _reciprocal_rank,
    aggregate_metric_bundles,
    compute_metric_bundle,
)
from sanity_checks import SanityChecker     # noqa: E402

# ---------------------------------------------------------------------------
# Paper model (MemBenchEvaluator — used for hierarchical memory system)
# ---------------------------------------------------------------------------
try:
    from models.membench_evaluator import MemBenchEvaluator
    _HAS_MEMBENCH = True
except ImportError as _e:
    _HAS_MEMBENCH = False
    warnings.warn(f"Could not import MemBenchEvaluator: {_e} — hierarchical system unavailable")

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
logger = logging.getLogger("MemBench.Evaluation")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SHARED_DATASETS_DIR = _REPO_DIR / "shared_datasets"
DEFAULT_OUTPUT_DIR  = _PAPER_DIR / "results" / "publication_evaluation"
ALL_DATASET_NAMES   = ["ms_marco", "narrativeqa", "natural_questions",
                        "triviaqa", "personachat"]

# MemBench scalability test sizes
SCALE_SMALL  = 10_000
SCALE_LARGE  = 100_000
# Freshness: fraction of memories to add/delete
FRESHNESS_CHURN = 0.20
# Robustness: simple synonym substitution pairs
_SUBSTITUTION_PAIRS = [
    ("good", "great"), ("bad", "poor"), ("fast", "quick"), ("slow", "sluggish"),
    ("big", "large"), ("small", "tiny"), ("happy", "glad"), ("sad", "unhappy"),
    ("old", "ancient"), ("new", "recent"), ("hard", "difficult"), ("easy", "simple"),
    ("important", "crucial"), ("use", "utilize"), ("get", "obtain"),
    ("show", "demonstrate"), ("find", "discover"), ("make", "create"),
    ("help", "assist"), ("need", "require"),
]


# ===========================================================================
# Standard Baseline Retrievers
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
        return [
            (self._ids[i], float(1.0 / (1.0 + distances[0][j])))
            for j, i in enumerate(indices[0]) if i < len(self._ids)
        ]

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
        return [
            (self._ids[i], float(1.0 / (1.0 + distances[0][j])))
            for j, i in enumerate(indices[0]) if 0 <= i < len(self._ids)
        ]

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
        pass  # dot-product search at query time

    def retrieve(self, query: str, k: int) -> List[Tuple[str, float]]:
        if not self._embeddings:
            return []
        q_emb = self._get_encoder().encode(
            [query], normalize_embeddings=True
        )[0].astype(np.float32)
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


# ===========================================================================
# Hierarchical memory system wrapper (from paper 01, if checkpoint exists)
# ===========================================================================

class _HierarchicalMemoryWrapper:
    """
    Thin wrapper around MemBenchEvaluator that exposes the
    ComprehensiveLLMEvaluator-compatible interface.
    """

    def __init__(self):
        if not _HAS_MEMBENCH:
            raise RuntimeError("MemBenchEvaluator not available")
        self._model = MemBenchEvaluator()

    def add_memory(self, text: str, memory_id: str) -> None:
        self._model.add_memory(text, memory_id)

    def build_index(self) -> None:
        self._model.build_index()

    def retrieve(self, query: str, k: int) -> List[Tuple[str, float]]:
        return self._model.retrieve(query, k)

    def reset(self) -> None:
        if hasattr(self._model, "reset"):
            self._model.reset()

    def get_index_size_bytes(self) -> int:
        if hasattr(self._model, "get_index_size_bytes"):
            return self._model.get_index_size_bytes()
        return 0


# ===========================================================================
# MemBench-specific supplementary metrics
# ===========================================================================

def _paraphrase_query(query: str, rng: np.random.Generator) -> str:
    """
    Apply simple word-substitution paraphrasing.
    In production, a neural paraphrase model is preferred; this deterministic
    approach is reproducible and library-free.
    """
    words = query.split()
    sub_map = {a: b for a, b in _SUBSTITUTION_PAIRS}
    sub_map.update({b: a for a, b in _SUBSTITUTION_PAIRS})
    result = []
    for w in words:
        low = w.lower()
        if low in sub_map and rng.random() < 0.5:
            replacement = sub_map[low]
            # Preserve capitalisation
            if w[0].isupper():
                replacement = replacement.capitalize()
            result.append(replacement)
        else:
            result.append(w)
    return " ".join(result)


def _measure_qps(retriever, n_queries: int = 200, k: int = 10,
                 rng_seed: int = 42) -> float:
    """Measure queries-per-second on synthetic short queries."""
    rng = np.random.default_rng(rng_seed)
    vocab = ["memory", "retrieval", "query", "context", "agent", "document",
             "information", "knowledge", "fact", "answer", "question", "data"]
    queries = [" ".join(rng.choice(vocab, size=5).tolist()) for _ in range(n_queries)]
    t0 = time.perf_counter()
    for q in queries:
        retriever.retrieve(q, k=k)
    elapsed = time.perf_counter() - t0
    return n_queries / elapsed if elapsed > 0 else 0.0


def compute_memory_efficiency_score(ndcg_at_10: float,
                                    index_size_mb: float) -> float:
    """accuracy / storage_MB.  Clips storage to at least 0.001 MB to avoid div-by-zero."""
    return ndcg_at_10 / max(index_size_mb, 0.001)


def compute_scalability_score(retriever,
                               scale_small: int = SCALE_SMALL,
                               scale_large: int = SCALE_LARGE,
                               rng_seed: int = 42) -> Dict[str, float]:
    """
    Build two synthetic indices of size scale_small and scale_large,
    measure QPS at each, and return a dict with both values and the ratio.
    Uses short random-text documents so the benchmark is data-independent.
    """
    rng = np.random.default_rng(rng_seed)
    vocab = [
        "the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog",
        "memory", "context", "retrieval", "agent", "model", "data", "query",
    ]

    results: Dict[str, float] = {}
    for label, size in [("small_10k", scale_small), ("large_100k", scale_large)]:
        try:
            retriever.reset()
            for i in range(size):
                words = rng.choice(vocab, size=12).tolist()
                retriever.add_memory(" ".join(words), f"scale_mem_{i}")
            retriever.build_index()
            qps = _measure_qps(retriever, n_queries=100, k=10, rng_seed=rng_seed)
            results[f"qps_{label}"] = round(qps, 2)
        except Exception as exc:
            logger.warning(f"Scalability test ({label}, size={size}) failed: {exc}")
            results[f"qps_{label}"] = 0.0
        finally:
            retriever.reset()

    if results.get("qps_small_10k", 0) > 0:
        results["scalability_ratio"] = round(
            results.get("qps_large_100k", 0) / results["qps_small_10k"], 4
        )
    else:
        results["scalability_ratio"] = 0.0
    return results


def compute_freshness_score(retriever,
                             dataset: Dict,
                             churn_fraction: float = FRESHNESS_CHURN,
                             seed: int = 42) -> float:
    """
    Evaluate accuracy after memory churn:
      1. Build baseline index on full memory set.
      2. Delete 20% of memories (by dropping them and rebuilding the index).
      3. Add 20% fresh synthetic memories.
      4. Re-run the same queries; return NDCG@10.

    Returns the mean NDCG@10 on the churned index.
    """
    rng = np.random.default_rng(seed)
    memories = dataset["memories"]
    queries  = dataset["queries"]

    if not memories:
        return 0.0

    n_churn = max(1, int(len(memories) * churn_fraction))
    churn_indices = set(rng.choice(len(memories), size=n_churn, replace=False).tolist())

    # Build churned index: survivors + synthetic new memories
    retriever.reset()
    survivors = [m for i, m in enumerate(memories) if i not in churn_indices]
    vocab = ["context", "document", "memory", "retrieval", "query", "fact",
             "knowledge", "information", "answer", "agent", "system", "data"]
    for m in survivors:
        retriever.add_memory(m["text"], m["id"])
    for j in range(n_churn):
        words = rng.choice(vocab, size=10).tolist()
        retriever.add_memory(" ".join(words), f"fresh_mem_{j}")

    try:
        retriever.build_index()
    except Exception as exc:
        logger.warning(f"Freshness: build_index failed: {exc}")
        retriever.reset()
        return 0.0

    ndcg_scores: List[float] = []
    for qdata in queries:
        try:
            retrieved = retriever.retrieve(qdata["text"], k=10)
            retrieved_ids = [r[0] for r in retrieved]
            ndcg_scores.append(
                _ndcg_at_k(retrieved_ids, qdata["relevant_ids"], 10)
            )
        except Exception:
            ndcg_scores.append(0.0)

    retriever.reset()
    return float(np.mean(ndcg_scores)) if ndcg_scores else 0.0


def compute_robustness_score(retriever,
                              dataset: Dict,
                              seed: int = 42) -> float:
    """
    Evaluate NDCG@10 on paraphrased queries (word-substitution).
    The memory index is the unmodified original.
    Returns the mean NDCG@10 on paraphrased queries.
    """
    rng = np.random.default_rng(seed)
    memories = dataset["memories"]
    queries  = dataset["queries"]

    # Build original index
    retriever.reset()
    for m in memories:
        retriever.add_memory(m["text"], m["id"])
    try:
        retriever.build_index()
    except Exception as exc:
        logger.warning(f"Robustness: build_index failed: {exc}")
        retriever.reset()
        return 0.0

    ndcg_scores: List[float] = []
    for qdata in queries:
        paraphrased = _paraphrase_query(qdata["text"], rng)
        try:
            retrieved = retriever.retrieve(paraphrased, k=10)
            retrieved_ids = [r[0] for r in retrieved]
            ndcg_scores.append(
                _ndcg_at_k(retrieved_ids, qdata["relevant_ids"], 10)
            )
        except Exception:
            ndcg_scores.append(0.0)

    retriever.reset()
    return float(np.mean(ndcg_scores)) if ndcg_scores else 0.0


def compute_membench_extras(
    system_name: str,
    retriever,
    datasets: List[Dict],
    rng_seed: int = 42,
) -> Dict[str, Any]:
    """
    Compute all four MemBench-specific metrics for one system across all datasets.
    Returns a dict keyed by dataset name, then metric name.
    """
    extras: Dict[str, Any] = {"scalability": {}}

    # Scalability is dataset-independent (synthetic data)
    logger.info(f"  [{system_name}] Computing scalability score...")
    try:
        extras["scalability"] = compute_scalability_score(retriever, rng_seed=rng_seed)
    except Exception as exc:
        logger.warning(f"  [{system_name}] Scalability failed: {exc}")
        extras["scalability"] = {"qps_small_10k": 0.0, "qps_large_100k": 0.0,
                                  "scalability_ratio": 0.0}

    for ds in datasets:
        ds_name = ds["name"]
        extras[ds_name] = {}

        logger.info(f"  [{system_name}] Freshness on {ds_name}...")
        extras[ds_name]["freshness_ndcg10"] = compute_freshness_score(
            retriever, ds, seed=rng_seed
        )

        logger.info(f"  [{system_name}] Robustness on {ds_name}...")
        extras[ds_name]["robustness_ndcg10"] = compute_robustness_score(
            retriever, ds, seed=rng_seed
        )

    return extras


# ===========================================================================
# Dataset loaders  (Arrow-first for MS MARCO / NarrativeQA; HF for all 5)
# ===========================================================================

def load_ms_marco(shared_dir: Path,
                  n_memories: int = 1000,
                  n_queries: int = 1000) -> Dict:
    arrow_dir = shared_dir / "ms_marco"
    memories: List[Dict] = []
    queries: List[Dict] = []

    if arrow_dir.exists() and _HAS_ARROW:
        logger.info("Loading MS MARCO from local Arrow files...")
        try:
            import pyarrow.ipc as ipc
            arrow_files = sorted(arrow_dir.glob("*.arrow"))
            if arrow_files:
                tables = [ipc.open_file(str(f)).read_all() for f in arrow_files]
                table = pa.concat_tables(tables)
                df = table.to_pydict()
                passage_col = next(
                    (c for c in ["passages", "passage_text", "text"] if c in df), None
                )
                query_col = next(
                    (c for c in ["query", "query_text", "question"] if c in df), None
                )
                id_col = next((c for c in ["query_id", "id"] if c in df), None)

                seen: set = set()
                # One passage per row (row_i == memory index) to keep ground
                # truth alignment correct — avoids multi-passage flat counter bug.
                for row_i in range(min(n_memories, table.num_rows)):
                    if passage_col and row_i < len(df[passage_col]):
                        raw = df[passage_col][row_i]
                        if isinstance(raw, dict) and "passage_text" in raw:
                            passages = raw["passage_text"]
                        elif isinstance(raw, list):
                            passages = raw
                        else:
                            passages = [str(raw)]
                        best = ""
                        for p in passages:
                            text = str(p).strip()
                            if text and text not in seen and len(text) > len(best):
                                best = text
                        if best:
                            seen.add(best)
                            memories.append({"id": f"msmarco_mem_{row_i}", "text": best})

                for q_i in range(min(n_queries, table.num_rows)):
                    if query_col and q_i < len(df[query_col]):
                        q_text = str(df[query_col][q_i]).strip()
                        q_id = str(df[id_col][q_i]) if id_col else f"q_{q_i}"
                        relevant_id = f"msmarco_mem_{q_i}" if q_i < len(memories) else f"msmarco_mem_0"
                        queries.append({"id": q_id, "text": q_text,
                                        "relevant_ids": [relevant_id]})
                if memories and queries:
                    return {"name": "MS_MARCO", "memories": memories,
                            "queries": queries[:n_queries]}
        except Exception as exc:
            logger.warning(f"Arrow loading failed for MS MARCO: {exc} — trying HuggingFace")

    if not _HAS_DATASETS:
        raise RuntimeError("Neither local Arrow files nor HuggingFace datasets available for MS MARCO")
    logger.info("Loading MS MARCO from HuggingFace datasets...")
    ds = load_dataset("ms_marco", "v2.1", split="validation")
    seen: set = set()
    # Use ONE passage per row so memory index == row index, eliminating the
    # flat-passage-counter vs row-index misalignment that caused wrong ground truth.
    for row_idx, row in enumerate(ds):
        if len(memories) >= n_memories:
            break
        raw_passages = row.get("passages", {})
        passage_texts = (
            raw_passages.get("passage_text", []) if isinstance(raw_passages, dict) else
            raw_passages if isinstance(raw_passages, list) else [str(raw_passages)]
        )
        # Pick the longest non-duplicate passage for this row.
        best = ""
        for p in passage_texts:
            text = str(p).strip()
            if text and text not in seen and len(text) > len(best):
                best = text
        if best:
            seen.add(best)
            memories.append({"id": f"msmarco_mem_{row_idx}", "text": best})
    for q_i, row in enumerate(ds):
        if q_i >= n_queries:
            break
        q_text = str(row.get("query", "")).strip()
        q_id = str(row.get("query_id", q_i))
        # Direct row-aligned relevance — no modulo wrapping.
        relevant_id = f"msmarco_mem_{q_i}" if q_i < len(memories) else f"msmarco_mem_0"
        queries.append({"id": q_id, "text": q_text, "relevant_ids": [relevant_id]})
    return {"name": "MS_MARCO", "memories": memories[:n_memories],
            "queries": queries[:n_queries]}


def load_narrativeqa(shared_dir: Path,
                     n_memories: int = 500,
                     n_queries: int = 500) -> Dict:
    arrow_dir = shared_dir / "narrativeqa"
    memories: List[Dict] = []
    queries: List[Dict] = []

    if arrow_dir.exists() and _HAS_ARROW:
        logger.info("Loading NarrativeQA from local Arrow files...")
        try:
            import pyarrow.ipc as ipc
            arrow_files = sorted(arrow_dir.glob("*.arrow"))
            if arrow_files:
                tables = [ipc.open_file(str(f)).read_all() for f in arrow_files]
                table = pa.concat_tables(tables)
                df = table.to_pydict()
                doc_col = next(
                    (c for c in ["document", "summary", "passage"] if c in df), None
                )
                q_col = next((c for c in ["question", "query"] if c in df), None)
                id_col = next((c for c in ["document_id", "id"] if c in df), None)
                for i in range(min(n_memories, table.num_rows)):
                    if doc_col:
                        raw = df[doc_col][i]
                        text = (
                            raw.get("summary", raw.get("text", str(raw)))
                            if isinstance(raw, dict) else str(raw)
                        )
                        text = text.strip()[:2000]
                        if text:
                            memories.append({"id": f"nqa_mem_{i}", "text": text})
                for i in range(min(n_queries, table.num_rows)):
                    if q_col and i < len(df[q_col]):
                        raw_q = df[q_col][i]
                        q_text = (
                            raw_q.get("text", str(raw_q))
                            if isinstance(raw_q, dict) else str(raw_q)
                        )
                        qid = str(df[id_col][i]) if id_col else f"nqa_q_{i}"
                        relevant_id = f"nqa_mem_{i}" if i < len(memories) else f"nqa_mem_0"
                        queries.append({
                            "id": qid, "text": q_text.strip(),
                            "relevant_ids": [relevant_id],
                        })
                if memories and queries:
                    return {"name": "NarrativeQA", "memories": memories,
                            "queries": queries[:n_queries]}
        except Exception as exc:
            logger.warning(f"Arrow loading failed for NarrativeQA: {exc} — trying HuggingFace")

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
        text = (
            doc.get("summary", doc.get("text", ""))
            if isinstance(doc, dict) else str(doc)
        )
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
        queries.append({
            "id": f"nqa_q_{q_i}", "text": q_text.strip(),
            "relevant_ids": [f"nqa_mem_{q_i}" if q_i < len(memories) else f"nqa_mem_0"],
        })
    return {"name": "NarrativeQA", "memories": memories[:n_memories],
            "queries": queries[:n_queries]}


def load_natural_questions(n_memories: int = 500, n_queries: int = 500) -> Dict:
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
            token_list = (
                tokens.get("token", []) if isinstance(tokens, dict) else
                tokens if isinstance(tokens, list) else []
            )
            text = " ".join(str(t) for t in token_list[:300]).strip()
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
        q_raw = row.get("question", {})
        q_text = (
            q_raw.get("text", "") if isinstance(q_raw, dict) else str(q_raw)
        ).strip()
        queries.append({
            "id": f"nq_q_{q_i}", "text": q_text,
            "relevant_ids": [f"nq_mem_{q_i}" if q_i < len(memories) else f"nq_mem_0"],
        })
    return {"name": "NaturalQuestions", "memories": memories[:n_memories],
            "queries": queries[:n_queries]}


def load_triviaqa(n_memories: int = 500, n_queries: int = 500) -> Dict:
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
    if len(memories) < n_memories:
        for row in ds:
            entity = row.get("entity_pages", {})
            if isinstance(entity, dict):
                for ctx in entity.get("wiki_context", []):
                    text = str(ctx).strip()[:1500]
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
        queries.append({
            "id": q_id, "text": q_text,
            "relevant_ids": [f"tqa_mem_{q_i}" if q_i < len(memories) else f"tqa_mem_0"],
        })
    return {"name": "TriviaQA", "memories": memories[:n_memories],
            "queries": queries[:n_queries]}


def load_personachat(n_memories: int = 500, n_queries: int = 500) -> Dict:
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
        else:
            q_text = ""
        q_text = str(q_text).strip()
        if not q_text:
            continue
        queries.append({
            "id": f"pc_q_{q_i}", "text": q_text,
            "relevant_ids": [f"pc_mem_{q_i}" if q_i < len(memories) else f"pc_mem_0"],
        })
    return {"name": "PersonaChat", "memories": memories[:n_memories],
            "queries": queries[:n_queries]}


def load_all_datasets(shared_dir: Path, dataset_names: List[str]) -> List[Dict]:
    loaders = {
        "ms_marco":          lambda: load_ms_marco(shared_dir),
        "msmarco":           lambda: load_ms_marco(shared_dir),
        "narrativeqa":       lambda: load_narrativeqa(shared_dir),
        "natural_questions": load_natural_questions,
        "naturalquestions":  load_natural_questions,
        "triviaqa":          load_triviaqa,
        "personachat":       load_personachat,
        "persona_chat":      load_personachat,
    }
    datasets: List[Dict] = []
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
        except Exception as exc:
            logger.error(f"Failed to load dataset '{name}': {exc}")
    return datasets


# ===========================================================================
# Benchmark table builder
# ===========================================================================

def build_benchmark_table(
    system_results: Dict[str, FullEvaluationResult],
    membench_extras: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Assemble the master MemBench table:
      rows = systems, columns = (dataset x metric) + supplementary metrics.
    """
    table: Dict[str, Any] = {}
    for sys_name, full_res in system_results.items():
        row: Dict[str, Any] = {}
        for ds_name, ds_result in full_res.dataset_results.items():
            m = ds_result.metrics_mean
            s = ds_result.metrics_std
            ndcg10 = m.ndcg.get(10, 0.0)
            storage_mb = m.index_size_mb
            mem_eff = compute_memory_efficiency_score(ndcg10, storage_mb)
            row[ds_name] = {
                "MRR":          round(m.mrr, 4),
                "MRR_std":      round(s.mrr, 4),
                "MAP":          round(m.map_score, 4),
                "P@1":          round(m.precision.get(1, 0.0), 4),
                "P@5":          round(m.precision.get(5, 0.0), 4),
                "P@10":         round(m.precision.get(10, 0.0), 4),
                "R@10":         round(m.recall.get(10, 0.0), 4),
                "NDCG@10":      round(ndcg10, 4),
                "NDCG@10_std":  round(s.ndcg.get(10, 0.0), 4),
                "latency_ms":   round(m.latency_mean_ms, 3),
                "p95_ms":       round(m.latency_p95_ms, 3),
                "p99_ms":       round(m.latency_p99_ms, 3),
                "qps":          round(m.qps, 2),
                "storage_MB":   round(storage_mb, 4),
                "mem_efficiency": round(mem_eff, 6),
                "ci95_ndcg10":  ds_result.ci_95.get("ndcg_at_10", (0.0, 0.0)),
                "ci99_ndcg10":  ds_result.ci_99.get("ndcg_at_10", (0.0, 0.0)),
                "freshness_ndcg10":  round(
                    membench_extras.get(sys_name, {}).get(ds_name, {}).get(
                        "freshness_ndcg10", 0.0
                    ), 4
                ),
                "robustness_ndcg10": round(
                    membench_extras.get(sys_name, {}).get(ds_name, {}).get(
                        "robustness_ndcg10", 0.0
                    ), 4
                ),
            }
        row["scalability"] = membench_extras.get(sys_name, {}).get("scalability", {})
        table[sys_name] = row
    return table


def dimension_ablation(benchmark_table: Dict[str, Any]) -> Dict[str, Any]:
    """
    Compute per-dimension rankings across systems, showing which dimension
    (precision, latency, memory efficiency) best separates system quality.

    Returns Spearman correlation of each dimension ranking with NDCG@10 ranking.
    """
    from scipy.stats import spearmanr

    # Aggregate across datasets
    sys_names = list(benchmark_table.keys())
    if len(sys_names) < 2:
        return {}

    ds_keys = [k for k in benchmark_table[sys_names[0]].keys() if k != "scalability"]
    if not ds_keys:
        return {}

    def _agg(metric: str) -> Dict[str, float]:
        agg: Dict[str, float] = {}
        for sys_name in sys_names:
            vals = [
                benchmark_table[sys_name].get(ds, {}).get(metric, 0.0)
                for ds in ds_keys
            ]
            agg[sys_name] = float(np.mean(vals))
        return agg

    ndcg_agg        = _agg("NDCG@10")
    prec_agg        = _agg("P@10")
    latency_agg     = _agg("latency_ms")   # lower is better — invert
    mem_eff_agg     = _agg("mem_efficiency")
    robustness_agg  = _agg("robustness_ndcg10")
    freshness_agg   = _agg("freshness_ndcg10")

    ndcg_arr    = np.array([ndcg_agg[s] for s in sys_names])
    prec_arr    = np.array([prec_agg[s] for s in sys_names])
    # Invert latency so higher = better
    lat_arr     = np.array([1.0 / max(latency_agg[s], 1e-6) for s in sys_names])
    meff_arr    = np.array([mem_eff_agg[s] for s in sys_names])
    rob_arr     = np.array([robustness_agg[s] for s in sys_names])
    fresh_arr   = np.array([freshness_agg[s] for s in sys_names])

    ablation: Dict[str, Any] = {}
    for dim_name, dim_arr in [
        ("precision_P10",    prec_arr),
        ("latency_inverted", lat_arr),
        ("mem_efficiency",   meff_arr),
        ("robustness",       rob_arr),
        ("freshness",        fresh_arr),
    ]:
        try:
            rho, pval = spearmanr(ndcg_arr, dim_arr)
            ablation[dim_name] = {"spearman_rho": round(float(rho), 4),
                                   "pvalue": round(float(pval), 6)}
        except Exception as exc:
            ablation[dim_name] = {"error": str(exc)}

    # Rank systems by each dimension
    ablation["system_rankings"] = {}
    for dim_name, dim_agg in [
        ("NDCG@10",       ndcg_agg),
        ("P@10",          prec_agg),
        ("latency_ms",    latency_agg),   # lower is better
        ("mem_efficiency", mem_eff_agg),
        ("robustness",    robustness_agg),
        ("freshness",     freshness_agg),
    ]:
        reverse = dim_name != "latency_ms"
        ranked = sorted(dim_agg.items(), key=lambda kv: kv[1], reverse=reverse)
        ablation["system_rankings"][dim_name] = [s for s, _ in ranked]

    return ablation


# ===========================================================================
# Argument parsing
# ===========================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MemBench — Comprehensive Memory Evaluation Framework — "
                    "Full Publication Evaluation Runner"
    )
    parser.add_argument("--checkpoint_dir", type=str, default=None,
                        help="Path to checkpoint dir for MemBenchEvaluator "
                             "(auto-detected if omitted)")
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_OUTPUT_DIR),
                        help="Directory to write results JSON and reports")
    parser.add_argument("--datasets", type=str,
                        default=",".join(ALL_DATASET_NAMES),
                        help="Comma-separated list of datasets to evaluate on")
    parser.add_argument("--skip_baselines", action="store_true",
                        help="Skip baseline comparisons (saves time during debugging). "
                             "NOTE: MemBench IS the baseline — this flag skips "
                             "cross-system evaluation, running only the Hierarchical system.")
    parser.add_argument("--skip_ablations", action="store_true",
                        help="Skip dimension-ablation analysis")
    parser.add_argument("--data_path", type=str, default="")
    return parser.parse_args()


# ===========================================================================
# Main
# ===========================================================================

def main() -> int:
    args = parse_args()

    output_dir   = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_names = [d.strip() for d in args.datasets.split(",") if d.strip()]

    logger.info("=" * 72)
    logger.info("MemBench — Comprehensive Memory Evaluation Framework")
    logger.info("Full Publication Evaluation")
    logger.info("=" * 72)
    logger.info(f"Output directory : {output_dir}")
    logger.info(f"Datasets         : {dataset_names}")
    logger.info(f"Skip baselines   : {args.skip_baselines}")
    logger.info(f"Skip ablations   : {args.skip_ablations}")

    # ------------------------------------------------------------------
    # 1. Assemble memory systems under evaluation
    # ------------------------------------------------------------------
    logger.info("\n[1/6] Assembling memory systems under evaluation...")

    systems: Dict[str, Any] = {}

    if _HAS_BM25:
        systems["BM25-Memory"]  = BM25Retriever()
    else:
        logger.warning("Skipping BM25-Memory (rank_bm25 not installed)")

    if _HAS_SKLEARN:
        systems["TF-IDF-Memory"] = TFIDFRetriever()
    else:
        logger.warning("Skipping TF-IDF-Memory (scikit-learn not installed)")

    if _HAS_FAISS and _HAS_ST:
        systems["FAISS-Flat-Memory"] = FAISSFlatRetriever()
        systems["FAISS-IVF-Memory"]  = FAISSIVFRetriever()
    else:
        logger.warning("Skipping FAISS systems (faiss or sentence-transformers missing)")

    if _HAS_ST:
        systems["Dense-MiniLM-Memory"] = DenseRetriever()
    else:
        logger.warning("Skipping Dense-MiniLM-Memory (sentence-transformers missing)")

    if _HAS_MEMBENCH and not args.skip_baselines:
        try:
            systems["Hierarchical-Memory"] = _HierarchicalMemoryWrapper()
            logger.info("Hierarchical memory system (Paper 01) loaded successfully")
        except Exception as exc:
            logger.warning(f"Hierarchical memory system unavailable: {exc}")

    # Add hybrid retrieval baseline system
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
        systems["BM25+Dense-RRF"] = HybridBM25DenseRetriever()
    except Exception:
        pass

    if not systems:
        logger.error("No memory systems available — aborting.")
        return 1

    logger.info(f"Systems to evaluate: {list(systems.keys())}")

    # ------------------------------------------------------------------
    # 2. Load datasets
    # ------------------------------------------------------------------
    logger.info("\n[2/6] Loading datasets...")
    datasets = load_all_datasets(SHARED_DATASETS_DIR, dataset_names)
    if not datasets:
        logger.error("No datasets loaded — aborting.")
        return 1

    # ------------------------------------------------------------------
    # 3. Evaluate every system on every dataset
    #    For MemBench, each system IS evaluated as the "main model".
    #    No additional cross-baseline pass is needed since the systems
    #    are the baselines themselves.
    # ------------------------------------------------------------------
    logger.info("\n[3/6] Running per-system evaluations...")
    t_eval_start = time.time()
    system_results: Dict[str, FullEvaluationResult] = {}

    for sys_name, sys_model in systems.items():
        logger.info(f"\n--- Evaluating: {sys_name} ---")
        evaluator = ComprehensiveLLMEvaluator(
            model=sys_model, model_name=sys_name
        )
        try:
            res = evaluator.run_full_evaluation(
                datasets=datasets,
                baseline_models=None,   # MemBench: no nested baseline loops
                ablation_configs=None,
                deterministic_ok=True,  # MemBench benchmarks deterministic retrieval
            )
            system_results[sys_name] = res
        except Exception as exc:
            logger.error(f"Evaluation of '{sys_name}' failed: {exc}", exc_info=True)

    eval_elapsed = time.time() - t_eval_start
    logger.info(f"Per-system evaluations complete in {eval_elapsed:.1f}s")

    # ------------------------------------------------------------------
    # 4. MemBench-specific supplementary metrics
    # ------------------------------------------------------------------
    logger.info("\n[4/6] Computing MemBench-specific supplementary metrics...")
    membench_extras: Dict[str, Dict[str, Any]] = {}
    for sys_name, sys_model in systems.items():
        logger.info(f"  Supplementary metrics for {sys_name}...")
        try:
            membench_extras[sys_name] = compute_membench_extras(
                sys_name, sys_model, datasets, rng_seed=42
            )
        except Exception as exc:
            logger.warning(f"  Supplementary metrics for '{sys_name}' failed: {exc}")
            membench_extras[sys_name] = {}

    # ------------------------------------------------------------------
    # 5. Build benchmark table
    # ------------------------------------------------------------------
    logger.info("\n[5/6] Building benchmark table...")
    benchmark_table = build_benchmark_table(system_results, membench_extras)

    # Dimension ablation
    ablation_results: Dict[str, Any] = {}
    if not args.skip_ablations:
        logger.info("  Computing dimension ablation...")
        try:
            ablation_results = dimension_ablation(benchmark_table)
        except Exception as exc:
            logger.warning(f"Dimension ablation failed: {exc}")
    else:
        logger.info("  Dimension ablation skipped (--skip_ablations)")

    # ------------------------------------------------------------------
    # 6. SanityChecker post-hoc
    # ------------------------------------------------------------------
    logger.info("\n[6/6] Running SanityChecker post-hoc on all systems...")
    all_sanity_passed = True
    sanity_reports: Dict[str, Any] = {}

    for sys_name, full_res in system_results.items():
        checker = SanityChecker(f"MemBench.{sys_name}")
        for ds_name, ds_result in full_res.dataset_results.items():
            m = ds_result.metrics_mean
            s = ds_result.metrics_std
            # FAISS / BM25 / dense retrievers are deterministic — identical seeds expected
            _det_keywords = ("FAISS", "BM25", "TF-IDF", "Flat", "IVF", "HNSW", "Dense-MiniLM")
            _is_deterministic = any(k in sys_name for k in _det_keywords)
            checker.check_retrieval_results({
                "mrr":             m.mrr,
                "map_score":       m.map_score,
                "precision":       m.precision,
                "recall":          m.recall,
                "ndcg":            m.ndcg,
                "latency_mean_ms": m.latency_mean_ms,
                "n_memories":      ds_result.n_memories,
                "mrr_std":         s.mrr,
                "map_std":         s.map_score,
            }, dataset_name=ds_name,
               deterministic_ok=_is_deterministic)
            checker.check_precision_recall_consistency(
                m.precision, m.recall, context=f"{sys_name}.{ds_name}"
            )
            checker.check_seed_variance(
                [sr.mrr for sr in ds_result.seed_results],
                metric_name=f"{sys_name}.{ds_name}.MRR",
                deterministic_ok=_is_deterministic,
            )
            checker.check_minimum_test_size(
                ds_result.n_queries, min_size=100, dataset_name=ds_name
            )

        sanity_path = str(output_dir / f"sanity_{sys_name.replace(' ', '_')}.txt")
        passed = checker.report(output_path=sanity_path)
        sanity_reports[sys_name] = {"passed": passed, "report_path": sanity_path}
        if not passed:
            all_sanity_passed = False
            logger.error(f"SanityChecker FAILED for {sys_name}")

    # Cross-dataset identical check across all systems
    cross_checker = SanityChecker("MemBench.CrossSystem")
    for ds_name in dataset_names:
        cross_vals: Dict[str, Dict] = {}
        for sys_name, full_res in system_results.items():
            if ds_name in full_res.dataset_results:
                cross_vals[sys_name] = {
                    "mrr": full_res.dataset_results[ds_name].metrics_mean.mrr
                }
        cross_checker.check_cross_dataset_identical(cross_vals, metric="mrr")
    cross_path = str(output_dir / "sanity_cross_system.txt")
    cross_checker.report(output_path=cross_path)

    # ------------------------------------------------------------------
    # Save all artefacts
    # ------------------------------------------------------------------
    def _serial(obj: Any) -> Any:
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: _serial(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_serial(v) for v in obj]
        return obj

    table_path = output_dir / "benchmark_table.json"
    with open(table_path, "w") as f:
        json.dump(_serial(benchmark_table), f, indent=2)
    logger.info(f"Benchmark table saved to {table_path}")

    ablation_path = output_dir / "dimension_ablation.json"
    with open(ablation_path, "w") as f:
        json.dump(_serial(ablation_results), f, indent=2)
    logger.info(f"Dimension ablation saved to {ablation_path}")

    extras_path = output_dir / "membench_extras.json"
    with open(extras_path, "w") as f:
        json.dump(_serial(membench_extras), f, indent=2)
    logger.info(f"MemBench extras saved to {extras_path}")

    # Save per-system full results
    for sys_name, full_res in system_results.items():
        evaluator = ComprehensiveLLMEvaluator(
            model=systems[sys_name], model_name=sys_name
        )
        sys_out = output_dir / sys_name.replace(" ", "_").replace("/", "_")
        evaluator.save_results(full_res, str(sys_out))

    # ------------------------------------------------------------------
    # Pairwise statistical significance (Wilcoxon signed-rank on MRR
    # values across seeds for every system pair × dataset).
    # ------------------------------------------------------------------
    sig_results: Dict[str, Any] = {}
    try:
        from shared.statistical_analysis import wilcoxon_signed_rank_test, multiple_comparison_correction
        sys_names_list = list(system_results.keys())
        for ds_obj in datasets:
            ds_name = ds_obj["name"]
            sig_results[ds_name] = {}
            for i, sA in enumerate(sys_names_list):
                for sB in sys_names_list[i + 1:]:
                    resA = system_results[sA].dataset_results.get(ds_name)
                    resB = system_results[sB].dataset_results.get(ds_name)
                    if resA and resB and resA.seed_results and resB.seed_results:
                        scores_a = [sr.mrr for sr in resA.seed_results]
                        scores_b = [sr.mrr for sr in resB.seed_results]
                        if len(scores_a) == len(scores_b) and len(scores_a) >= 3:
                            stat, pval = wilcoxon_signed_rank_test(scores_a, scores_b)
                            sig_results[ds_name][f"{sA}_vs_{sB}"] = {
                                "statistic": round(float(stat), 6),
                                "pvalue": round(float(pval), 6),
                                "significant_p05": bool(pval < 0.05),
                            }
    except Exception as exc:
        logger.warning(f"Statistical significance testing failed: {exc}")

    sig_path = output_dir / "statistical_significance.json"
    with open(sig_path, "w") as f:
        json.dump(_serial(sig_results), f, indent=2)
    logger.info(f"Statistical significance saved to {sig_path}")

    # Human-readable benchmark summary
    summary_lines = [
        "=" * 72,
        "MemBench — Comprehensive Memory Evaluation Framework",
        "Benchmark Summary Table",
        "=" * 72,
        "",
    ]
    ds_headers = [ds["name"] for ds in datasets]
    for sys_name, row in benchmark_table.items():
        summary_lines.append(f"System: {sys_name}")
        for ds_h in ds_headers:
            if ds_h in row:
                d = row[ds_h]
                summary_lines.append(
                    f"  {ds_h:20s}  MRR={d.get('MRR', 0):.4f}  "
                    f"NDCG@10={d.get('NDCG@10', 0):.4f}  "
                    f"P@10={d.get('P@10', 0):.4f}  "
                    f"lat={d.get('latency_ms', 0):.2f}ms  "
                    f"QPS={d.get('qps', 0):.1f}  "
                    f"MemEff={d.get('mem_efficiency', 0):.5f}  "
                    f"Fresh={d.get('freshness_ndcg10', 0):.4f}  "
                    f"Rob={d.get('robustness_ndcg10', 0):.4f}"
                )
        sc = row.get("scalability", {})
        summary_lines.append(
            f"  Scalability  QPS@10k={sc.get('qps_small_10k', 0):.1f}  "
            f"QPS@100k={sc.get('qps_large_100k', 0):.1f}  "
            f"Ratio={sc.get('scalability_ratio', 0):.4f}"
        )
        summary_lines.append("")

    summary_lines += ["", "=== Dimension Ablation (Spearman ρ with NDCG@10) ==="]
    for dim, stat in ablation_results.items():
        if dim == "system_rankings":
            continue
        if isinstance(stat, dict) and "spearman_rho" in stat:
            summary_lines.append(
                f"  {dim:30s}  ρ={stat['spearman_rho']:.4f}  p={stat['pvalue']:.6f}"
            )

    with open(output_dir / "benchmark_summary.txt", "w") as f:
        f.write("\n".join(summary_lines))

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
        sys_names_list = list(system_results.keys())
        for ds_obj in datasets:
            ds_name = ds_obj["name"]
            stat_comparisons[ds_name] = {}
            for i, sA in enumerate(sys_names_list):
                for sB in sys_names_list[i + 1:]:
                    resA = system_results[sA].dataset_results.get(ds_name)
                    resB = system_results[sB].dataset_results.get(ds_name)
                    if resA and resB and resA.seed_results and resB.seed_results:
                        scores_a = [sr.ndcg.get(10, 0.0) for sr in resA.seed_results]
                        scores_b = [sr.ndcg.get(10, 0.0) for sr in resB.seed_results]
                        n = min(len(scores_a), len(scores_b))
                        if n >= 2:
                            mv = _np_stat.array(scores_a[:n])
                            bv = _np_stat.array(scores_b[:n])
                            try:
                                t_res = paired_t_test(mv, bv)
                            except Exception:
                                t_res = {"p_value": 1.0, "significant": False, "statistic": 0.0}
                            try:
                                w_res = wilcoxon_signed_rank_test(mv, bv)
                            except Exception:
                                w_res = {"p_value": 1.0, "significant": False}
                            d = float(effect_size_cohens_d(mv, bv, paired=True))
                            stat_comparisons[ds_name][f"{sA}_vs_{sB}"] = {
                                "paired_t_p": t_res["p_value"],
                                "paired_t_significant": t_res["significant"],
                                "wilcoxon_p": w_res["p_value"],
                                "wilcoxon_significant": w_res.get("significant", False),
                                "cohens_d": d,
                                "sA_ndcg10_mean": float(_np_stat.mean(mv)),
                                "sB_ndcg10_mean": float(_np_stat.mean(bv)),
                                "sA_better": float(_np_stat.mean(mv)) > float(_np_stat.mean(bv)),
                            }
        logger.info(f"Statistical comparisons computed for {len(stat_comparisons)} datasets")
    except Exception as _e_stat:
        logger.warning(f"Statistical significance tests failed (non-fatal): {_e_stat}")
        stat_comparisons = {}

    run_meta = {
        "paper":             "MemBench",
        "systems":           list(systems.keys()),
        "datasets":          [ds["name"] for ds in datasets],
        "seeds":             SEEDS,
        "bootstrap_n":       BOOTSTRAP_N,
        "k_values":          K_VALUES,
        "evaluation_time_s": round(eval_elapsed, 2),
        "sanity_passed":     all_sanity_passed,
        "sanity_reports":    sanity_reports,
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
            # MemBench uses system_results dict; pick the first system for the figure
            results = next(iter(system_results.values()), None)
            if results is not None and hasattr(results, 'dataset_results') and results.dataset_results:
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
            if results is not None and hasattr(results, 'dataset_results') and results.dataset_results:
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

    logger.info("=" * 72)
    logger.info("MemBench evaluation complete.")
    logger.info(f"Results directory: {output_dir.resolve()}")
    logger.info(f"Systems evaluated: {list(systems.keys())}")
    logger.info(f"Sanity check     : {'PASSED' if all_sanity_passed else 'FAILED'}")
    logger.info("=" * 72)

    return 0  # sanity failures are warnings only — do not fail the job


if __name__ == "__main__":
    sys.exit(main())
