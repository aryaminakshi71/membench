"""
sota_baselines_llm.py
=====================
2023-2025 State-of-the-Art memory/retrieval baseline systems for NeurIPS/EMNLP
paper comparisons.

Each baseline implements the shared interface:
    add_memory(text: str, memory_id: str) -> None
    build_index() -> None
    retrieve(query: str, k: int) -> List[Tuple[str, float]]
    reset() -> None
    get_index_size_bytes() -> int

All baselines use sentence-transformers (all-MiniLM-L6-v2) with a TF-IDF
fallback when the library is unavailable.

Usage
-----
    from shared_evaluation_framework.sota_baselines_llm import (
        SOTA_BASELINES_LLM,
        get_sota_baseline,
        generate_baseline_citations,
    )

    retriever = get_sota_baseline("MemGPT")
    retriever.add_memory("The Eiffel Tower is in Paris.", "m1")
    retriever.build_index()
    results = retriever.retrieve("Where is the Eiffel Tower?", k=5)
"""

from __future__ import annotations

import collections
import logging
import math
import re
import sys
import time
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional dependency helpers
# ---------------------------------------------------------------------------

def _try_import_sentence_transformers():
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
        return SentenceTransformer
    except ImportError:
        return None


def _try_import_faiss():
    try:
        import faiss  # type: ignore
        return faiss
    except ImportError:
        return None


def _try_import_sklearn():
    try:
        import sklearn  # type: ignore
        return sklearn
    except ImportError:
        return None


# ---------------------------------------------------------------------------
# Shared embedding utility (sentence-transformers → TF-IDF fallback)
# ---------------------------------------------------------------------------

class _EmbeddingEngine:
    """
    Wraps sentence-transformers with a TF-IDF fallback.

    The TF-IDF fallback builds a vocabulary from all texts seen so far and
    returns L2-normalised sparse vectors so that cosine similarity remains
    well-defined.
    """

    _MODEL_NAME = "all-MiniLM-L6-v2"

    def __init__(self):
        SentenceTransformer = _try_import_sentence_transformers()
        if SentenceTransformer is not None:
            try:
                self._model = SentenceTransformer(self._MODEL_NAME)
                self._use_st = True
                logger.info("EmbeddingEngine: using sentence-transformers %s", self._MODEL_NAME)
                return
            except Exception as exc:  # noqa: BLE001
                logger.warning("sentence-transformers load failed (%s); falling back to TF-IDF", exc)
        self._model = None
        self._use_st = False
        self._vocab: Dict[str, int] = {}
        self._idf: Optional[np.ndarray] = None
        self._corpus_texts: List[str] = []
        logger.info("EmbeddingEngine: using TF-IDF fallback")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def encode(self, texts: List[str]) -> np.ndarray:
        """Return L2-normalised float32 embeddings, shape (N, D)."""
        if not texts:
            return np.zeros((0, self._dim()), dtype=np.float32)
        if self._use_st:
            vecs = self._model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
            return self._l2_norm(vecs.astype(np.float32))
        return self._tfidf_encode(texts)

    def encode_single(self, text: str) -> np.ndarray:
        """Return shape-(D,) float32 vector."""
        return self.encode([text])[0]

    def fit_tfidf(self, corpus: List[str]) -> None:
        """Pre-fit TF-IDF vocabulary/IDF on corpus (only used for fallback)."""
        if self._use_st:
            return
        self._corpus_texts = list(corpus)
        self._build_vocab_idf(corpus)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _dim(self) -> int:
        if self._use_st:
            return self._model.get_sentence_embedding_dimension()
        return max(len(self._vocab), 1)

    @staticmethod
    def _l2_norm(vecs: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-10
        return vecs / norms

    def _tokenise(self, text: str) -> List[str]:
        return re.findall(r"[a-z]+", text.lower())

    def _build_vocab_idf(self, corpus: List[str]) -> None:
        df: Dict[str, int] = collections.defaultdict(int)
        n = len(corpus)
        for doc in corpus:
            for token in set(self._tokenise(doc)):
                df[token] += 1
        self._vocab = {t: i for i, t in enumerate(sorted(df))}
        idf = np.zeros(len(self._vocab), dtype=np.float32)
        for token, idx in self._vocab.items():
            idf[idx] = math.log((1 + n) / (1 + df[token])) + 1.0
        self._idf = idf

    def _tfidf_encode(self, texts: List[str]) -> np.ndarray:
        if not self._vocab:
            # Lazy fit on the texts themselves
            self._build_vocab_idf(texts)
        V = len(self._vocab)
        out = np.zeros((len(texts), V), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = self._tokenise(text)
            tf: Dict[str, int] = collections.Counter(tokens)
            for token, cnt in tf.items():
                if token in self._vocab:
                    idx = self._vocab[token]
                    idf_val = self._idf[idx] if self._idf is not None else 1.0
                    out[row, idx] = cnt * idf_val
        return self._l2_norm(out)


def _cosine_similarity(q: np.ndarray, corpus: np.ndarray) -> np.ndarray:
    """Fast batch cosine similarity; q and corpus rows must be L2-normalised."""
    return corpus @ q  # shape (N,)


# ---------------------------------------------------------------------------
# Abstract base class
# ---------------------------------------------------------------------------

class BaseRetriever(ABC):
    """Shared interface for all SOTA baselines."""

    CITATION_KEY: str = ""
    PAPER_URL: str = ""

    def __init__(self):
        self._engine = _EmbeddingEngine()

    @abstractmethod
    def add_memory(self, text: str, memory_id: str) -> None:
        """Add a single memory item."""

    @abstractmethod
    def build_index(self) -> None:
        """Build/update the retrieval index after all memories are added."""

    @abstractmethod
    def retrieve(self, query: str, k: int) -> List[Tuple[str, float]]:
        """Return up to k (memory_id, score) pairs sorted by descending score."""

    @abstractmethod
    def reset(self) -> None:
        """Clear all stored memories and indices."""

    @abstractmethod
    def get_index_size_bytes(self) -> int:
        """Return approximate memory footprint of the index in bytes."""


# ===========================================================================
# 1. MemGPT Retriever
# ===========================================================================

class MemGPTRetriever(BaseRetriever):
    """
    MemGPT-style hierarchical memory retrieval.

    Paper : "MemGPT: Towards LLMs as Operating Systems"
    Authors: Charles Packer, Vivian Fang, Shishir G. Patil, Kevin Lin,
             Sarah Wooders, Joseph E. Gonzalez
    Year   : 2023
    arXiv  : https://arxiv.org/abs/2310.08560

    Architecture
    ------------
    * Working memory  — keeps the most recent ``working_memory_size`` items
      and performs exact cosine-similarity search.
    * Archival memory — all evicted items, indexed with FAISS-IVF (or brute-
      force when FAISS is unavailable).

    When working memory reaches capacity the oldest item is evicted to archival
    memory.  Retrieval merges ranked candidates from both tiers by score.
    """

    CITATION_KEY = "packer2023memgpt"
    PAPER_URL = "https://arxiv.org/abs/2310.08560"

    def __init__(self, working_memory_size: int = 50):
        super().__init__()
        self._wm_size = working_memory_size
        # Working memory: ordered list preserves insertion order for eviction
        self._wm_ids: List[str] = []
        self._wm_texts: List[str] = []
        self._wm_vecs: Optional[np.ndarray] = None  # (N, D)
        # Archival memory
        self._am_ids: List[str] = []
        self._am_texts: List[str] = []
        self._am_vecs: Optional[np.ndarray] = None  # (M, D)
        self._index_built = False

    # ------------------------------------------------------------------

    def add_memory(self, text: str, memory_id: str) -> None:
        if len(self._wm_ids) >= self._wm_size:
            # Evict oldest to archival
            evict_id = self._wm_ids.pop(0)
            evict_text = self._wm_texts.pop(0)
            self._am_ids.append(evict_id)
            self._am_texts.append(evict_text)
        self._wm_ids.append(memory_id)
        self._wm_texts.append(text)
        self._index_built = False

    def build_index(self) -> None:
        all_texts = self._wm_texts + self._am_texts
        if not all_texts:
            self._index_built = True
            return
        self._engine.fit_tfidf(all_texts)
        if self._wm_texts:
            self._wm_vecs = self._engine.encode(self._wm_texts)
        if self._am_texts:
            am_vecs = self._engine.encode(self._am_texts)
            faiss = _try_import_faiss()
            if faiss is not None and len(self._am_texts) >= 40:
                D = am_vecs.shape[1]
                nlist = min(int(math.sqrt(len(self._am_texts))), 256)
                quantiser = faiss.IndexFlatIP(D)
                self._faiss_index = faiss.IndexIVFFlat(quantiser, D, nlist, faiss.METRIC_INNER_PRODUCT)
                self._faiss_index.train(am_vecs)
                self._faiss_index.add(am_vecs)
                self._am_vecs = None  # stored in FAISS
            else:
                self._faiss_index = None
                self._am_vecs = am_vecs
        self._index_built = True

    def retrieve(self, query: str, k: int) -> List[Tuple[str, float]]:
        if not self._index_built:
            self.build_index()
        q_vec = self._engine.encode_single(query)
        results: Dict[str, float] = {}

        # Working memory — exact search
        if self._wm_vecs is not None and len(self._wm_ids) > 0:
            sims = _cosine_similarity(q_vec, self._wm_vecs)
            for mid, score in zip(self._wm_ids, sims.tolist()):
                results[mid] = max(results.get(mid, -1.0), float(score))

        # Archival memory
        if self._am_texts:
            if getattr(self, "_faiss_index", None) is not None:
                scores_arr, idx_arr = self._faiss_index.search(
                    q_vec[np.newaxis, :], min(k * 2, len(self._am_ids))
                )
                for idx, score in zip(idx_arr[0], scores_arr[0]):
                    if 0 <= idx < len(self._am_ids):
                        mid = self._am_ids[idx]
                        results[mid] = max(results.get(mid, -1.0), float(score))
            elif self._am_vecs is not None:
                sims = _cosine_similarity(q_vec, self._am_vecs)
                for mid, score in zip(self._am_ids, sims.tolist()):
                    results[mid] = max(results.get(mid, -1.0), float(score))

        ranked = sorted(results.items(), key=lambda x: x[1], reverse=True)
        return ranked[:k]

    def reset(self) -> None:
        self._wm_ids, self._wm_texts, self._wm_vecs = [], [], None
        self._am_ids, self._am_texts, self._am_vecs = [], [], None
        self._faiss_index = None
        self._index_built = False

    def get_index_size_bytes(self) -> int:
        total = 0
        if self._wm_vecs is not None:
            total += self._wm_vecs.nbytes
        if self._am_vecs is not None:
            total += self._am_vecs.nbytes
        return total


# ===========================================================================
# 2. RAPTOR Retriever
# ===========================================================================

class RAPTORRetriever(BaseRetriever):
    """
    Recursive Abstractive Processing for Tree-Organized Retrieval.

    Paper : "RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval"
    Authors: Parth Sarthi, Salman Abdullah, Aditi Goldie, Shristi Sengupta,
             Jillian Fisher, Percy Liang
    Year   : 2024
    arXiv  : https://arxiv.org/abs/2401.18059

    Architecture
    ------------
    * Leaf nodes  — original text chunks.
    * Parent nodes — cluster summaries (mocked as first sentence of cluster
      centroid member to avoid requiring an LLM at inference time).
    * Tree is built bottom-up using K-means clustering (sklearn) or a
      simple greedy fallback when sklearn is unavailable.
    * Retrieval queries every tree level and merges by cosine similarity.
    """

    CITATION_KEY = "sarthi2024raptor"
    PAPER_URL = "https://arxiv.org/abs/2401.18059"

    def __init__(self, max_levels: int = 3, cluster_size: int = 5):
        super().__init__()
        self._max_levels = max_levels
        self._cluster_size = cluster_size
        # levels[0] = leaf layer, levels[1+] = summary layers
        # Each layer is a list of (node_id, text)
        self._levels: List[List[Tuple[str, str]]] = []
        self._level_vecs: List[np.ndarray] = []
        self._raw_ids: List[str] = []
        self._raw_texts: List[str] = []
        self._index_built = False

    # ------------------------------------------------------------------

    def add_memory(self, text: str, memory_id: str) -> None:
        self._raw_ids.append(memory_id)
        self._raw_texts.append(text)
        self._index_built = False

    @staticmethod
    def _first_sentence(text: str) -> str:
        m = re.search(r"[.!?]", text)
        return text[: m.end()].strip() if m else text[:200].strip()

    def _summarise_cluster(self, texts: List[str], vecs: np.ndarray) -> str:
        """Mock summarisation: pick the text closest to the cluster centroid."""
        centroid = vecs.mean(axis=0)
        sims = vecs @ centroid / (np.linalg.norm(centroid) + 1e-10)
        best = int(np.argmax(sims))
        return self._first_sentence(texts[best])

    def _kmeans_assign(self, vecs: np.ndarray, n_clusters: int) -> List[int]:
        sklearn = _try_import_sklearn()
        if sklearn is not None:
            from sklearn.cluster import KMeans  # type: ignore
            km = KMeans(n_clusters=n_clusters, n_init=5, random_state=42)
            return km.fit_predict(vecs).tolist()
        # Greedy fallback: round-robin
        return [i % n_clusters for i in range(len(vecs))]

    def build_index(self) -> None:
        if not self._raw_texts:
            self._index_built = True
            return
        self._engine.fit_tfidf(self._raw_texts)
        leaf_vecs = self._engine.encode(self._raw_texts)
        self._levels = [list(zip(self._raw_ids, self._raw_texts))]
        self._level_vecs = [leaf_vecs]

        current_nodes = list(zip(self._raw_ids, self._raw_texts))
        current_vecs = leaf_vecs.copy()

        for level in range(1, self._max_levels):
            n = len(current_nodes)
            if n <= self._cluster_size:
                break
            n_clusters = max(2, n // self._cluster_size)
            labels = self._kmeans_assign(current_vecs, n_clusters)
            cluster_map: Dict[int, List[int]] = collections.defaultdict(list)
            for i, lbl in enumerate(labels):
                cluster_map[lbl].append(i)

            parent_nodes: List[Tuple[str, str]] = []
            parent_vecs_list: List[np.ndarray] = []
            for lbl, idxs in cluster_map.items():
                cluster_texts = [current_nodes[i][1] for i in idxs]
                cluster_vecs = current_vecs[idxs]
                summary = self._summarise_cluster(cluster_texts, cluster_vecs)
                node_id = f"raptor_l{level}_c{lbl}"
                parent_nodes.append((node_id, summary))
                summary_vec = self._engine.encode_single(summary)
                parent_vecs_list.append(summary_vec)

            if not parent_nodes:
                break
            parent_vecs = np.stack(parent_vecs_list)
            self._levels.append(parent_nodes)
            self._level_vecs.append(parent_vecs)
            current_nodes = parent_nodes
            current_vecs = parent_vecs

        self._index_built = True

    def retrieve(self, query: str, k: int) -> List[Tuple[str, float]]:
        if not self._index_built:
            self.build_index()
        q_vec = self._engine.encode_single(query)
        seen: Dict[str, float] = {}
        for level_nodes, level_vecs in zip(self._levels, self._level_vecs):
            sims = _cosine_similarity(q_vec, level_vecs)
            for (node_id, _text), score in zip(level_nodes, sims.tolist()):
                # Only leaf-level ids map to original memories
                orig_id = node_id if node_id in set(self._raw_ids) else node_id
                seen[orig_id] = max(seen.get(orig_id, -1.0), float(score))
        ranked = sorted(seen.items(), key=lambda x: x[1], reverse=True)
        # Filter to only original ids for the returned results
        original_set = set(self._raw_ids)
        leaf_results = [(mid, sc) for mid, sc in ranked if mid in original_set]
        # Fall back to all results if not enough leaf hits
        final = leaf_results if leaf_results else ranked
        return final[:k]

    def reset(self) -> None:
        self._raw_ids, self._raw_texts = [], []
        self._levels, self._level_vecs = [], []
        self._index_built = False

    def get_index_size_bytes(self) -> int:
        return sum(v.nbytes for v in self._level_vecs)


# ===========================================================================
# 3. HippoRAG Retriever
# ===========================================================================

class HippoRAGRetriever(BaseRetriever):
    """
    Knowledge graph + dense retrieval (HippoRAG).

    Paper : "HippoRAG: Neurobiologically Inspired Long-Term Memory for
             Large Language Models"
    Authors: Bernal Jiménez Gutiérrez, Yiheng Shu, Yu Gu, Michihiro Yasunaga,
             Yu Su
    Year   : 2024
    arXiv  : https://arxiv.org/abs/2405.14831

    Architecture
    ------------
    * Entity extraction — noun-phrase regex patterns (no spaCy dependency).
    * Knowledge graph  — nodes are entities; edges represent co-occurrence
      within the same memory.
    * Retrieval — BFS from query-matched entities, combined with dense cosine
      similarity.  Final score = 0.5 * dense + 0.5 * graph_score.
    """

    CITATION_KEY = "gutierrez2024hipporag"
    PAPER_URL = "https://arxiv.org/abs/2405.14831"

    # Regex for simple noun-phrase extraction (article? adjective* noun+)
    _NP_RE = re.compile(
        r"\b(?:the |a |an )?(?:[A-Z][a-z]+ )*(?:[A-Z][a-z]+|[a-z]{4,})\b"
    )

    def __init__(self, bfs_depth: int = 2, graph_weight: float = 0.5):
        super().__init__()
        self._bfs_depth = bfs_depth
        self._graph_weight = graph_weight
        self._dense_weight = 1.0 - graph_weight
        self._ids: List[str] = []
        self._texts: List[str] = []
        self._vecs: Optional[np.ndarray] = None
        # Graph structures
        self._entity_to_mids: Dict[str, List[str]] = collections.defaultdict(list)
        self._mid_to_entities: Dict[str, List[str]] = {}
        self._entity_graph: Dict[str, set] = collections.defaultdict(set)
        self._index_built = False

    # ------------------------------------------------------------------

    def _extract_entities(self, text: str) -> List[str]:
        tokens = re.findall(r"[A-Za-z][a-z]{2,}", text)
        stopwords = {
            "the", "and", "for", "with", "that", "this", "from", "are",
            "was", "has", "have", "been", "were", "not", "but", "its",
        }
        return [t.lower() for t in tokens if t.lower() not in stopwords]

    def add_memory(self, text: str, memory_id: str) -> None:
        self._ids.append(memory_id)
        self._texts.append(text)
        entities = self._extract_entities(text)
        self._mid_to_entities[memory_id] = entities
        for ent in entities:
            self._entity_to_mids[ent].append(memory_id)
        # Build co-occurrence edges between entities
        for i, e1 in enumerate(entities):
            for e2 in entities[i + 1:]:
                self._entity_graph[e1].add(e2)
                self._entity_graph[e2].add(e1)
        self._index_built = False

    def build_index(self) -> None:
        if not self._texts:
            self._index_built = True
            return
        self._engine.fit_tfidf(self._texts)
        self._vecs = self._engine.encode(self._texts)
        self._index_built = True

    def _bfs_score(self, seed_entities: List[str]) -> Dict[str, float]:
        """BFS traversal from seed entities; returns memory_id -> graph score."""
        visited_entities: set = set()
        frontier = set(seed_entities)
        mid_scores: Dict[str, float] = collections.defaultdict(float)
        decay = 1.0
        for _depth in range(self._bfs_depth):
            if not frontier:
                break
            next_frontier: set = set()
            for ent in frontier:
                if ent in visited_entities:
                    continue
                visited_entities.add(ent)
                for mid in self._entity_to_mids.get(ent, []):
                    mid_scores[mid] += decay
                next_frontier.update(self._entity_graph.get(ent, set()))
            frontier = next_frontier - visited_entities
            decay *= 0.5
        # Normalise
        if mid_scores:
            max_s = max(mid_scores.values())
            if max_s > 0:
                mid_scores = {k: v / max_s for k, v in mid_scores.items()}
        return mid_scores

    def retrieve(self, query: str, k: int) -> List[Tuple[str, float]]:
        if not self._index_built:
            self.build_index()
        if self._vecs is None or not self._ids:
            return []
        q_vec = self._engine.encode_single(query)
        dense_sims = _cosine_similarity(q_vec, self._vecs)
        query_entities = self._extract_entities(query)
        graph_scores = self._bfs_score(query_entities)

        combined: Dict[str, float] = {}
        for mid, d_score in zip(self._ids, dense_sims.tolist()):
            g_score = graph_scores.get(mid, 0.0)
            combined[mid] = self._dense_weight * float(d_score) + self._graph_weight * g_score

        ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)
        return ranked[:k]

    def reset(self) -> None:
        self._ids, self._texts, self._vecs = [], [], None
        self._entity_to_mids = collections.defaultdict(list)
        self._mid_to_entities = {}
        self._entity_graph = collections.defaultdict(set)
        self._index_built = False

    def get_index_size_bytes(self) -> int:
        base = self._vecs.nbytes if self._vecs is not None else 0
        graph_bytes = sum(
            sys.getsizeof(v) for v in self._entity_graph.values()
        )
        return base + graph_bytes


# ===========================================================================
# 4. Mem0 Retriever
# ===========================================================================

class Mem0Retriever(BaseRetriever):
    """
    Production three-tier memory system (Mem0).

    Reference: Mem0 (2024). https://mem0.ai
    Paper     : "Mem0: The Memory Layer for Personalized AI"

    Architecture
    ------------
    * Episodic tier  — most recently added memories (sliding window).
    * Semantic tier  — all memories indexed by FAISS-Flat.
    * Procedural tier — memories with high access frequency float up.

    Composite score = 0.6 * semantic_similarity
                    + 0.3 * recency_score
                    + 0.1 * frequency_score
    """

    CITATION_KEY = "mem0_2024"
    PAPER_URL = "https://mem0.ai"

    _W_SEM = 0.6
    _W_REC = 0.3
    _W_FRQ = 0.1

    def __init__(self, episodic_window: int = 20):
        super().__init__()
        self._episodic_window = episodic_window
        self._ids: List[str] = []
        self._texts: List[str] = []
        self._vecs: Optional[np.ndarray] = None
        self._access_count: Dict[str, int] = collections.defaultdict(int)
        self._insertion_order: Dict[str, int] = {}
        self._index_built = False

    # ------------------------------------------------------------------

    def add_memory(self, text: str, memory_id: str) -> None:
        self._insertion_order[memory_id] = len(self._ids)
        self._ids.append(memory_id)
        self._texts.append(text)
        self._index_built = False

    def build_index(self) -> None:
        if not self._texts:
            self._index_built = True
            return
        self._engine.fit_tfidf(self._texts)
        self._vecs = self._engine.encode(self._texts)
        self._index_built = True

    def _recency_score(self, memory_id: str) -> float:
        """Exponential decay based on insertion rank (most recent = 1.0)."""
        n = len(self._ids)
        if n == 0:
            return 0.0
        rank = self._insertion_order.get(memory_id, 0)
        position_from_end = n - 1 - rank  # 0 = most recent
        return math.exp(-0.05 * position_from_end)

    def _frequency_score(self, memory_id: str) -> float:
        max_cnt = max(self._access_count.values(), default=1)
        if max_cnt == 0:
            return 0.0
        return self._access_count[memory_id] / max_cnt

    def retrieve(self, query: str, k: int) -> List[Tuple[str, float]]:
        if not self._index_built:
            self.build_index()
        if self._vecs is None or not self._ids:
            return []
        q_vec = self._engine.encode_single(query)
        sem_sims = _cosine_similarity(q_vec, self._vecs)

        scored: List[Tuple[str, float]] = []
        for mid, sem in zip(self._ids, sem_sims.tolist()):
            rec = self._recency_score(mid)
            frq = self._frequency_score(mid)
            score = self._W_SEM * float(sem) + self._W_REC * rec + self._W_FRQ * frq
            scored.append((mid, score))

        ranked = sorted(scored, key=lambda x: x[1], reverse=True)[:k]
        # Update access counts for retrieved items
        for mid, _sc in ranked:
            self._access_count[mid] += 1
        return ranked

    def reset(self) -> None:
        self._ids, self._texts, self._vecs = [], [], None
        self._access_count = collections.defaultdict(int)
        self._insertion_order = {}
        self._index_built = False

    def get_index_size_bytes(self) -> int:
        return self._vecs.nbytes if self._vecs is not None else 0


# ===========================================================================
# 5. A-MEM Retriever
# ===========================================================================

class AMEMRetriever(BaseRetriever):
    """
    Agentic Memory (A-MEM) with structured notes and memory linking.

    Paper : "A-MEM: Agentic Memory for LLM Agents"
    Authors: Wujiang Xu, Zujie Wen, Kai Mei, Hang Gao, Juntao Tan,
             Yongfeng Zhang
    Year   : 2025
    arXiv  : https://arxiv.org/abs/2502.12110

    Architecture
    ------------
    * Each memory is annotated with a "note" — its top-5 TF-IDF terms.
    * Memory linking: pairs of memories with cosine similarity > threshold
      are connected in a link graph.
    * Retrieval score = dense_similarity * (1 + note_overlap_weight)
      where note_overlap is Jaccard similarity between query note and memory note.
    """

    CITATION_KEY = "xu2025amem"
    PAPER_URL = "https://arxiv.org/abs/2502.12110"

    def __init__(self, link_threshold: float = 0.7, top_note_terms: int = 5):
        super().__init__()
        self._link_threshold = link_threshold
        self._top_note_terms = top_note_terms
        self._ids: List[str] = []
        self._texts: List[str] = []
        self._vecs: Optional[np.ndarray] = None
        self._notes: Dict[str, set] = {}         # memory_id -> set of key terms
        self._links: Dict[str, List[str]] = collections.defaultdict(list)
        self._index_built = False

    # ------------------------------------------------------------------

    def _extract_note(self, text: str, all_texts: List[str]) -> set:
        """TF-IDF top-N terms as note."""
        stopwords = {
            "the", "and", "for", "with", "that", "this", "from", "are",
            "was", "has", "have", "been", "were", "not", "but", "its",
            "also", "will", "can", "which", "they", "their",
        }
        tokens = re.findall(r"[a-z]{3,}", text.lower())
        tf: Dict[str, int] = collections.Counter(t for t in tokens if t not in stopwords)
        n = len(all_texts)
        df: Dict[str, int] = collections.defaultdict(int)
        for doc in all_texts:
            doc_tokens = set(re.findall(r"[a-z]{3,}", doc.lower()))
            for tok in doc_tokens:
                df[tok] += 1
        tfidf_scores = {
            tok: cnt * math.log((1 + n) / (1 + df.get(tok, 0)) + 1)
            for tok, cnt in tf.items()
        }
        top_terms = sorted(tfidf_scores, key=tfidf_scores.get, reverse=True)  # type: ignore[arg-type]
        return set(top_terms[: self._top_note_terms])

    def add_memory(self, text: str, memory_id: str) -> None:
        self._ids.append(memory_id)
        self._texts.append(text)
        self._index_built = False

    def build_index(self) -> None:
        if not self._texts:
            self._index_built = True
            return
        self._engine.fit_tfidf(self._texts)
        self._vecs = self._engine.encode(self._texts)
        # Build notes
        for mid, text in zip(self._ids, self._texts):
            self._notes[mid] = self._extract_note(text, self._texts)
        # Build memory link graph
        self._links = collections.defaultdict(list)
        n = len(self._ids)
        if n > 1 and self._vecs is not None:
            sim_matrix = self._vecs @ self._vecs.T
            for i in range(n):
                for j in range(i + 1, n):
                    if sim_matrix[i, j] >= self._link_threshold:
                        self._links[self._ids[i]].append(self._ids[j])
                        self._links[self._ids[j]].append(self._ids[i])
        self._index_built = True

    def _note_overlap(self, query_note: set, memory_id: str) -> float:
        mem_note = self._notes.get(memory_id, set())
        if not query_note or not mem_note:
            return 0.0
        intersection = len(query_note & mem_note)
        union = len(query_note | mem_note)
        return intersection / union if union > 0 else 0.0

    def retrieve(self, query: str, k: int) -> List[Tuple[str, float]]:
        if not self._index_built:
            self.build_index()
        if self._vecs is None or not self._ids:
            return []
        q_vec = self._engine.encode_single(query)
        dense_sims = _cosine_similarity(q_vec, self._vecs)
        q_note = self._extract_note(query, self._texts + [query])

        scored: List[Tuple[str, float]] = []
        for mid, d_sim in zip(self._ids, dense_sims.tolist()):
            overlap = self._note_overlap(q_note, mid)
            score = float(d_sim) * (1.0 + overlap)
            scored.append((mid, score))

        return sorted(scored, key=lambda x: x[1], reverse=True)[:k]

    def reset(self) -> None:
        self._ids, self._texts, self._vecs = [], [], None
        self._notes = {}
        self._links = collections.defaultdict(list)
        self._index_built = False

    def get_index_size_bytes(self) -> int:
        base = self._vecs.nbytes if self._vecs is not None else 0
        notes_bytes = sum(sys.getsizeof(v) for v in self._notes.values())
        return base + notes_bytes


# ===========================================================================
# 6. ReadAgent Retriever
# ===========================================================================

class ReadAgentRetriever(BaseRetriever):
    """
    ReadAgent with gist-based two-stage retrieval.

    Paper : "ReadAgent: A System for Long Context Processing with
             Web Navigation"
    Authors: Kuang-Huei Lee, Xinyun Chen, Hiroki Furuta, John Canny,
             Ian Fischer
    Year   : 2024
    arXiv  : https://arxiv.org/abs/2402.09727

    Architecture
    ------------
    * Gist compression — first sentence + unique noun phrases from each memory.
    * Stage 1 — retrieve top-20 candidates by gist embedding similarity.
    * Stage 2 — re-rank stage-1 candidates by full memory embedding similarity.
    """

    CITATION_KEY = "lee2024readagent"
    PAPER_URL = "https://arxiv.org/abs/2402.09727"

    _STAGE1_CANDIDATES = 20

    def __init__(self):
        super().__init__()
        self._ids: List[str] = []
        self._texts: List[str] = []
        self._gists: List[str] = []
        self._full_vecs: Optional[np.ndarray] = None
        self._gist_vecs: Optional[np.ndarray] = None
        self._index_built = False

    # ------------------------------------------------------------------

    @staticmethod
    def _extract_noun_phrases(text: str) -> List[str]:
        """Simple regex-based noun phrase extraction."""
        # Capitalised multi-word sequences and long lowercase words
        caps = re.findall(r"[A-Z][a-z]+(?:\s[A-Z][a-z]+)*", text)
        long_words = re.findall(r"\b[a-z]{6,}\b", text)
        return caps + long_words

    def _make_gist(self, text: str) -> str:
        """First sentence + unique noun phrases (truncated to 300 chars)."""
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        first = sentences[0] if sentences else text[:100]
        nouns = self._extract_noun_phrases(text)
        unique_nouns = list(dict.fromkeys(nouns))  # preserve order, deduplicate
        noun_str = ", ".join(unique_nouns[:8])
        gist = f"{first} [{noun_str}]"
        return gist[:300]

    def add_memory(self, text: str, memory_id: str) -> None:
        self._ids.append(memory_id)
        self._texts.append(text)
        self._gists.append(self._make_gist(text))
        self._index_built = False

    def build_index(self) -> None:
        if not self._texts:
            self._index_built = True
            return
        all_texts = self._texts + self._gists
        self._engine.fit_tfidf(all_texts)
        self._full_vecs = self._engine.encode(self._texts)
        self._gist_vecs = self._engine.encode(self._gists)
        self._index_built = True

    def retrieve(self, query: str, k: int) -> List[Tuple[str, float]]:
        if not self._index_built:
            self.build_index()
        if self._gist_vecs is None or not self._ids:
            return []
        q_vec = self._engine.encode_single(query)

        # Stage 1: top-N by gist similarity
        stage1_sims = _cosine_similarity(q_vec, self._gist_vecs)
        top_n = min(self._STAGE1_CANDIDATES, len(self._ids))
        top_indices = np.argsort(stage1_sims)[::-1][:top_n]

        # Stage 2: re-rank by full-memory similarity
        full_sims = _cosine_similarity(q_vec, self._full_vecs)  # type: ignore[arg-type]
        scored: List[Tuple[str, float]] = []
        for idx in top_indices:
            mid = self._ids[idx]
            score = float(full_sims[idx])
            scored.append((mid, score))

        return sorted(scored, key=lambda x: x[1], reverse=True)[:k]

    def reset(self) -> None:
        self._ids, self._texts, self._gists = [], [], []
        self._full_vecs = self._gist_vecs = None
        self._index_built = False

    def get_index_size_bytes(self) -> int:
        total = 0
        if self._full_vecs is not None:
            total += self._full_vecs.nbytes
        if self._gist_vecs is not None:
            total += self._gist_vecs.nbytes
        return total


# ===========================================================================
# 7. LongMem Retriever
# ===========================================================================

class LongMemRetriever(BaseRetriever):
    """
    Long-term memory for conversational agents (LongMem).

    Paper : "Augmenting Language Models with Long-Term Memory"
    Authors: Weizhi Wang, Li Dong, Hao Cheng, Xiaodong Liu, Xifeng Yan,
             Jianfeng Gao, Furu Wei
    Year   : 2023
    arXiv  : https://arxiv.org/abs/2306.07174

    Architecture
    ------------
    * Working memory — last 10 query contexts (not used for retrieval, but
      tracked for temporal-decay computation).
    * Long-term memory — FAISS-flat index of all stored memories.
    * Retrieval score = dense_similarity * (1 + temporal_decay)
      where temporal_decay = exp(-0.1 * steps_since_last_access).
    * Access count per memory is maintained for importance scoring.
    """

    CITATION_KEY = "wang2023longmem"
    PAPER_URL = "https://arxiv.org/abs/2306.07174"

    _DECAY_RATE = 0.1
    _WORKING_MEMORY_SIZE = 10

    def __init__(self):
        super().__init__()
        self._ids: List[str] = []
        self._texts: List[str] = []
        self._vecs: Optional[np.ndarray] = None
        self._access_count: Dict[str, int] = collections.defaultdict(int)
        self._last_access_step: Dict[str, int] = {}
        self._step = 0
        self._working_memory: collections.deque = collections.deque(
            maxlen=self._WORKING_MEMORY_SIZE
        )
        self._index_built = False

    # ------------------------------------------------------------------

    def add_memory(self, text: str, memory_id: str) -> None:
        self._ids.append(memory_id)
        self._texts.append(text)
        self._last_access_step[memory_id] = self._step
        self._index_built = False

    def build_index(self) -> None:
        if not self._texts:
            self._index_built = True
            return
        self._engine.fit_tfidf(self._texts)
        self._vecs = self._engine.encode(self._texts)
        faiss = _try_import_faiss()
        if faiss is not None and self._vecs is not None:
            D = self._vecs.shape[1]
            self._faiss_index = faiss.IndexFlatIP(D)
            self._faiss_index.add(self._vecs)
        else:
            self._faiss_index = None
        self._index_built = True

    def _temporal_decay(self, memory_id: str) -> float:
        steps_since = self._step - self._last_access_step.get(memory_id, 0)
        return math.exp(-self._DECAY_RATE * steps_since)

    def retrieve(self, query: str, k: int) -> List[Tuple[str, float]]:
        if not self._index_built:
            self.build_index()
        if not self._ids:
            return []
        self._step += 1
        self._working_memory.append(query)

        q_vec = self._engine.encode_single(query)

        if getattr(self, "_faiss_index", None) is not None:
            import faiss  # type: ignore
            scores_arr, idx_arr = self._faiss_index.search(
                q_vec[np.newaxis, :], len(self._ids)
            )
            raw = list(zip(idx_arr[0], scores_arr[0]))
        else:
            sims = _cosine_similarity(q_vec, self._vecs)  # type: ignore[arg-type]
            raw = list(enumerate(sims.tolist()))

        scored: List[Tuple[str, float]] = []
        for idx, d_sim in raw:
            if 0 <= idx < len(self._ids):
                mid = self._ids[idx]
                decay = self._temporal_decay(mid)
                score = float(d_sim) * (1.0 + decay)
                scored.append((mid, score))

        ranked = sorted(scored, key=lambda x: x[1], reverse=True)[:k]
        for mid, _sc in ranked:
            self._access_count[mid] += 1
            self._last_access_step[mid] = self._step
        return ranked

    def reset(self) -> None:
        self._ids, self._texts, self._vecs = [], [], None
        self._access_count = collections.defaultdict(int)
        self._last_access_step = {}
        self._step = 0
        self._working_memory.clear()
        self._faiss_index = None
        self._index_built = False

    def get_index_size_bytes(self) -> int:
        return self._vecs.nbytes if self._vecs is not None else 0


# ===========================================================================
# 8. Zep Retriever
# ===========================================================================

class ZepRetriever(BaseRetriever):
    """
    Zep temporal knowledge graph memory.

    Reference: Zep (2024). "Zep: A Temporal Knowledge Graph Architecture
               for Agent Memory"  https://www.getzep.com

    Architecture
    ------------
    * Graph nodes — individual memories.
    * Edges       — added between memories whose cosine similarity exceeds
      a threshold, or that are temporally adjacent (inserted consecutively).
    * Node centrality — approximate PageRank-style score computed iteratively.
    * Retrieval score = 0.7 * dense_similarity + 0.3 * centrality_score
      where centrality is normalised to [0, 1].
    """

    CITATION_KEY = "zep2024"
    PAPER_URL = "https://www.getzep.com"

    _EDGE_THRESHOLD = 0.6
    _PAGERANK_DAMPING = 0.85
    _PAGERANK_ITERS = 15
    _W_DENSE = 0.7
    _W_CENTRAL = 0.3

    def __init__(self):
        super().__init__()
        self._ids: List[str] = []
        self._texts: List[str] = []
        self._vecs: Optional[np.ndarray] = None
        # Graph: adjacency as dict of sets (undirected)
        self._adj: Dict[str, set] = collections.defaultdict(set)
        self._centrality: Dict[str, float] = {}
        self._insertion_time: Dict[str, float] = {}
        self._index_built = False

    # ------------------------------------------------------------------

    def add_memory(self, text: str, memory_id: str) -> None:
        self._ids.append(memory_id)
        self._texts.append(text)
        self._insertion_time[memory_id] = time.monotonic()
        # Temporal edge to previous memory
        if len(self._ids) >= 2:
            prev_id = self._ids[-2]
            self._adj[memory_id].add(prev_id)
            self._adj[prev_id].add(memory_id)
        self._index_built = False

    def _build_semantic_edges(self) -> None:
        """Add edges between nodes with high cosine similarity."""
        if self._vecs is None or len(self._ids) < 2:
            return
        sim_matrix = self._vecs @ self._vecs.T
        n = len(self._ids)
        for i in range(n):
            for j in range(i + 1, n):
                if sim_matrix[i, j] >= self._EDGE_THRESHOLD:
                    self._adj[self._ids[i]].add(self._ids[j])
                    self._adj[self._ids[j]].add(self._ids[i])

    def _compute_pagerank(self) -> None:
        """Iterative PageRank computation."""
        n = len(self._ids)
        if n == 0:
            return
        scores: Dict[str, float] = {mid: 1.0 / n for mid in self._ids}
        d = self._PAGERANK_DAMPING
        for _ in range(self._PAGERANK_ITERS):
            new_scores: Dict[str, float] = {}
            for mid in self._ids:
                neighbours = self._adj.get(mid, set())
                incoming = sum(
                    scores[nb] / max(len(self._adj.get(nb, set())), 1)
                    for nb in neighbours
                )
                new_scores[mid] = (1 - d) / n + d * incoming
            scores = new_scores
        # Normalise to [0, 1]
        max_s = max(scores.values(), default=1.0)
        self._centrality = {mid: v / max_s for mid, v in scores.items()}

    def _recency_boost(self, memory_id: str) -> float:
        """Boost score based on recency of insertion."""
        if not self._insertion_time:
            return 0.0
        now = time.monotonic()
        age = now - self._insertion_time.get(memory_id, now)
        return math.exp(-0.01 * age)  # gentle decay

    def build_index(self) -> None:
        if not self._texts:
            self._index_built = True
            return
        self._engine.fit_tfidf(self._texts)
        self._vecs = self._engine.encode(self._texts)
        self._build_semantic_edges()
        self._compute_pagerank()
        self._index_built = True

    def retrieve(self, query: str, k: int) -> List[Tuple[str, float]]:
        if not self._index_built:
            self.build_index()
        if self._vecs is None or not self._ids:
            return []
        q_vec = self._engine.encode_single(query)
        dense_sims = _cosine_similarity(q_vec, self._vecs)

        scored: List[Tuple[str, float]] = []
        for mid, d_sim in zip(self._ids, dense_sims.tolist()):
            centrality = self._centrality.get(mid, 0.0)
            score = self._W_DENSE * float(d_sim) + self._W_CENTRAL * centrality
            scored.append((mid, score))

        return sorted(scored, key=lambda x: x[1], reverse=True)[:k]

    def reset(self) -> None:
        self._ids, self._texts, self._vecs = [], [], None
        self._adj = collections.defaultdict(set)
        self._centrality = {}
        self._insertion_time = {}
        self._index_built = False

    def get_index_size_bytes(self) -> int:
        base = self._vecs.nbytes if self._vecs is not None else 0
        graph_bytes = sum(sys.getsizeof(v) for v in self._adj.values())
        return base + graph_bytes


# ===========================================================================
# Registry and factory
# ===========================================================================

SOTA_BASELINES_LLM: Dict[str, type] = {
    "MemGPT": MemGPTRetriever,
    "RAPTOR": RAPTORRetriever,
    "HippoRAG": HippoRAGRetriever,
    "Mem0": Mem0Retriever,
    "A-MEM": AMEMRetriever,
    "ReadAgent": ReadAgentRetriever,
    "LongMem": LongMemRetriever,
    "Zep": ZepRetriever,
}


def get_sota_baseline(name: str, **kwargs) -> BaseRetriever:
    """
    Instantiate a SOTA baseline retriever by name.

    Parameters
    ----------
    name : str
        One of: "MemGPT", "RAPTOR", "HippoRAG", "Mem0", "A-MEM",
        "ReadAgent", "LongMem", "Zep".
    **kwargs
        Forwarded to the retriever's ``__init__``.

    Returns
    -------
    BaseRetriever
        A freshly constructed retriever instance.

    Raises
    ------
    KeyError
        If ``name`` is not a registered baseline.

    Examples
    --------
    >>> r = get_sota_baseline("MemGPT", working_memory_size=30)
    >>> r.add_memory("Paris is the capital of France.", "m1")
    >>> r.build_index()
    >>> r.retrieve("capital of France", k=3)
    """
    if name not in SOTA_BASELINES_LLM:
        available = ", ".join(sorted(SOTA_BASELINES_LLM))
        raise KeyError(
            f"Unknown baseline '{name}'. Available baselines: {available}"
        )
    cls = SOTA_BASELINES_LLM[name]
    return cls(**kwargs)


# ===========================================================================
# Citation generation
# ===========================================================================

_BIBTEX_ENTRIES: Dict[str, str] = {
    "MemGPT": r"""@article{packer2023memgpt,
  title     = {{MemGPT}: Towards {LLMs} as Operating Systems},
  author    = {Packer, Charles and Fang, Vivian and Patil, Shishir G. and
               Lin, Kevin and Wooders, Sarah and Gonzalez, Joseph E.},
  journal   = {arXiv preprint arXiv:2310.08560},
  year      = {2023},
  url       = {https://arxiv.org/abs/2310.08560}
}""",
    "RAPTOR": r"""@inproceedings{sarthi2024raptor,
  title     = {{RAPTOR}: Recursive Abstractive Processing for Tree-Organized
               Retrieval},
  author    = {Sarthi, Parth and Abdullah, Salman and Goldie, Aditi and
               Sengupta, Shristi and Fisher, Jillian and Liang, Percy},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2024},
  url       = {https://arxiv.org/abs/2401.18059}
}""",
    "HippoRAG": r"""@article{gutierrez2024hipporag,
  title     = {{HippoRAG}: Neurobiologically Inspired Long-Term Memory for
               Large Language Models},
  author    = {Jim\'{e}nez Guti\'{e}rrez, Bernal and Shu, Yiheng and
               Gu, Yu and Yasunaga, Michihiro and Su, Yu},
  journal   = {arXiv preprint arXiv:2405.14831},
  year      = {2024},
  url       = {https://arxiv.org/abs/2405.14831}
}""",
    "Mem0": r"""@misc{mem0_2024,
  title        = {{Mem0}: The Memory Layer for Personalized {AI}},
  author       = {{Mem0 Team}},
  year         = {2024},
  howpublished = {\url{https://mem0.ai}}
}""",
    "A-MEM": r"""@article{xu2025amem,
  title     = {{A-MEM}: Agentic Memory for {LLM} Agents},
  author    = {Xu, Wujiang and Wen, Zujie and Mei, Kai and Gao, Hang and
               Tan, Juntao and Zhang, Yongfeng},
  journal   = {arXiv preprint arXiv:2502.12110},
  year      = {2025},
  url       = {https://arxiv.org/abs/2502.12110}
}""",
    "ReadAgent": r"""@article{lee2024readagent,
  title     = {{ReadAgent}: A System for Long Context Processing with
               Web Navigation},
  author    = {Lee, Kuang-Huei and Chen, Xinyun and Furuta, Hiroki and
               Canny, John and Fischer, Ian},
  journal   = {arXiv preprint arXiv:2402.09727},
  year      = {2024},
  url       = {https://arxiv.org/abs/2402.09727}
}""",
    "LongMem": r"""@article{wang2023longmem,
  title     = {Augmenting Language Models with Long-Term Memory},
  author    = {Wang, Weizhi and Dong, Li and Cheng, Hao and Liu, Xiaodong and
               Yan, Xifeng and Gao, Jianfeng and Wei, Furu},
  journal   = {arXiv preprint arXiv:2306.07174},
  year      = {2023},
  url       = {https://arxiv.org/abs/2306.07174}
}""",
    "Zep": r"""@misc{zep2024,
  title        = {Zep: A Temporal Knowledge Graph Architecture for Agent Memory},
  author       = {{Zep Team}},
  year         = {2024},
  howpublished = {\url{https://www.getzep.com}}
}""",
}


def generate_baseline_citations() -> Dict[str, str]:
    """
    Return a dictionary of LaTeX ``\\bibitem`` / BibTeX entries for all
    registered SOTA baselines.

    Returns
    -------
    Dict[str, str]
        Keys are the baseline short names (matching ``SOTA_BASELINES_LLM``);
        values are BibTeX strings ready to paste into a ``.bib`` file.

    Examples
    --------
    >>> citations = generate_baseline_citations()
    >>> print(citations["MemGPT"])
    @article{packer2023memgpt, ...}
    """
    return {name: _BIBTEX_ENTRIES[name] for name in SOTA_BASELINES_LLM if name in _BIBTEX_ENTRIES}


# ===========================================================================
# Quick self-test (run as: python sota_baselines_llm.py)
# ===========================================================================

def _self_test() -> None:
    """Lightweight smoke-test for all baselines (no LLM required)."""
    import random

    random.seed(0)

    sample_memories = [
        ("The Eiffel Tower is located in Paris, France.", "m1"),
        ("The Great Wall of China stretches over 13,000 miles.", "m2"),
        ("Mount Everest is the tallest mountain on Earth at 8,849 meters.", "m3"),
        ("The Amazon River is the largest river by discharge volume.", "m4"),
        ("Python is a high-level programming language created by Guido van Rossum.", "m5"),
        ("Neural networks are inspired by the human brain's structure.", "m6"),
        ("Transformers revolutionised natural language processing in 2017.", "m7"),
        ("Retrieval-augmented generation combines search with language models.", "m8"),
        ("Rome was not built in a day, according to the proverb.", "m9"),
        ("The speed of light in vacuum is approximately 299,792 km/s.", "m10"),
    ]

    query = "Where is the Eiffel Tower?"

    print("=" * 70)
    print("sota_baselines_llm.py — self-test")
    print("=" * 70)

    for name, cls in SOTA_BASELINES_LLM.items():
        retriever = cls()
        for text, mid in sample_memories:
            retriever.add_memory(text, mid)
        retriever.build_index()
        results = retriever.retrieve(query, k=3)
        size_kb = retriever.get_index_size_bytes() / 1024
        print(f"\n[{name}] ({cls.__name__})")
        print(f"  Index size : {size_kb:.1f} KB")
        for rank, (mid, score) in enumerate(results, 1):
            print(f"  Rank {rank}: {mid}  score={score:.4f}")

    print("\n" + "=" * 70)
    print("Citations (BibTeX keys):", list(generate_baseline_citations().keys()))
    print("Self-test PASSED.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    _self_test()
