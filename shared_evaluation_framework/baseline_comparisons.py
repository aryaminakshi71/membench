"""
Baseline comparison implementations for memory retrieval systems.
Supports FAISS, HNSW, and other standard baselines.
"""

import numpy as np
import time
from typing import List, Tuple, Optional, Dict
import faiss
try:
    import hnswlib
    HNSW_AVAILABLE = True
except ImportError:
    HNSW_AVAILABLE = False


class BaselineRetriever:
    """Base class for baseline retrieval methods."""
    
    def __init__(self, embeddings: np.ndarray = None, memory_ids: List[str] = None, embeddings_dim: int = None):
        """
        Initialize retriever.
        
        Args:
            embeddings: Memory embeddings (optional, can be provided in build_index)
            memory_ids: List of memory IDs (optional, can be provided in build_index)
            embeddings_dim: Dimension of embeddings (for lazy initialization)
        """
        if embeddings is not None:
            self.embeddings = embeddings.astype('float32')
            self.memory_ids = memory_ids
            self.dimension = embeddings.shape[1]
        elif embeddings_dim is not None:
            self.embeddings = None
            self.memory_ids = None
            self.dimension = embeddings_dim
        else:
            raise ValueError("Must provide either embeddings or embeddings_dim")
        self.index = None
        self.encoder = None
    
    def build_index(self, memories: List[Dict] = None):
        """
        Build the index.
        
        Args:
            memories: List of memory dictionaries (for lazy initialization)
        """
        if memories is not None:
            # Extract embeddings from memories. Supports dict and tuple/list formats.
            from shared_utils.encoder import EmbeddingEncoder
            if self.encoder is None:
                self.encoder = EmbeddingEncoder()

            resolved_embeddings = []
            resolved_ids = []
            texts_to_encode = []
            text_ids = []

            for mem in memories:
                mem_id = None
                emb = None
                text = None

                if isinstance(mem, dict):
                    mem_id = mem.get("id")
                    emb = mem.get("embedding")
                    text = mem.get("text", mem.get("content", mem.get("query", "")))
                elif isinstance(mem, (tuple, list)):
                    if len(mem) >= 2:
                        mem_id = mem[0]
                        text = mem[1]
                    elif len(mem) == 1:
                        text = mem[0]
                else:
                    text = str(mem)

                if mem_id is None:
                    mem_id = f"mem_{len(resolved_ids) + len(text_ids)}"
                mem_id = str(mem_id)

                if emb is not None:
                    emb_arr = np.asarray(emb, dtype="float32")
                    if emb_arr.ndim > 1:
                        emb_arr = emb_arr[0]
                    resolved_embeddings.append(emb_arr)
                    resolved_ids.append(mem_id)
                    continue

                if text is None:
                    continue

                text = str(text).strip()
                if not text:
                    continue
                texts_to_encode.append(text)
                text_ids.append(mem_id)

            if texts_to_encode:
                encoded = np.asarray(self.encoder.encode(texts_to_encode), dtype="float32")
                if encoded.ndim == 1:
                    encoded = encoded.reshape(1, -1)
                for mem_id, emb_arr in zip(text_ids, encoded):
                    resolved_embeddings.append(emb_arr)
                    resolved_ids.append(mem_id)

            if not resolved_embeddings:
                raise ValueError("No valid memories found to build index")

            self.embeddings = np.asarray(resolved_embeddings, dtype="float32")
            self.memory_ids = resolved_ids
            # Always trust the embeddings we actually built.
            # Some callers pass an `embeddings_dim` placeholder that can be wrong.
            self.dimension = int(self.embeddings.shape[1])
        
        if self.embeddings is None:
            raise ValueError("No embeddings available for building index")
        
        self._build_index_impl()
    
    def _build_index_impl(self):
        """Build the index. Must be implemented by subclasses."""
        raise NotImplementedError
    
    def retrieve(self, query, k: int = 10) -> List[Dict]:
        """
        Retrieve k most similar memories.
        
        Args:
            query: Query dict or embedding
            k: Number of results
            
        Returns:
            List of memory dictionaries with scores
        """
        # Extract query embedding
        if isinstance(query, dict):
            if 'embedding' in query:
                query_emb = np.array(query['embedding'])
            else:
                if self.encoder is None:
                    from shared_utils.encoder import EmbeddingEncoder
                    self.encoder = EmbeddingEncoder()
                text = query.get('text', query.get('content', query.get('query', '')))
                if hasattr(self.encoder, "encode_single"):
                    query_emb = self.encoder.encode_single(text)
                else:
                    encoded = self.encoder.encode([text])
                    query_emb = np.asarray(encoded)[0]
        else:
            query_emb = np.array(query)

        if query_emb.ndim > 1:
            query_emb = query_emb[0]
        
        # Search
        ids, distances, elapsed = self.search(query_emb, k)
        
        # Format results
        results = []
        for mem_id, dist in zip(ids, distances):
            results.append({
                'id': mem_id,
                'distance': dist,
                'score': 1.0 / (1.0 + dist)  # Convert distance to similarity score
            })
        
        return results
    
    def search(self, query_embedding: np.ndarray, k: int) -> Tuple[List[str], List[float], float]:
        """
        Search for k nearest neighbors.
        
        Returns:
            (memory_ids, distances, elapsed_time)
        """
        raise NotImplementedError


class FAISSFlatRetriever(BaselineRetriever):
    """FAISS Flat (exact) search baseline."""
    
    def _build_index_impl(self):
        """Build FAISS flat index."""
        self.index = faiss.IndexFlatL2(self.dimension)
        self.index.add(self.embeddings)
    
    def search(self, query_embedding: np.ndarray, k: int) -> Tuple[List[str], List[float], float]:
        query_embedding = query_embedding.astype('float32').reshape(1, -1)
        start = time.time()
        distances, indices = self.index.search(query_embedding, k)
        elapsed = time.time() - start

        valid = [(idx, dist) for idx, dist in zip(indices[0], distances[0]) if 0 <= idx < len(self.memory_ids)]
        result_ids = [self.memory_ids[idx] for idx, _ in valid]
        result_distances = [float(dist) for _, dist in valid]
        return result_ids, result_distances, elapsed


class FAISSIVFRetriever(BaselineRetriever):
    """FAISS IVF (Inverted File Index) baseline."""
    
    def __init__(self, embeddings: np.ndarray = None, memory_ids: List[str] = None, 
                 embeddings_dim: int = None, n_clusters: int = 100):
        super().__init__(embeddings, memory_ids, embeddings_dim)
        self.n_clusters = n_clusters
    
    def _build_index_impl(self):
        """Build FAISS IVF index."""
        quantizer = faiss.IndexFlatL2(self.dimension)
        self.index = faiss.IndexIVFFlat(quantizer, self.dimension, self.n_clusters)
        self.index.train(self.embeddings)
        self.index.add(self.embeddings)
    
    def search(self, query_embedding: np.ndarray, k: int, n_probe: int = 10) -> Tuple[List[str], List[float], float]:
        query_embedding = query_embedding.astype('float32').reshape(1, -1)
        self.index.nprobe = n_probe
        start = time.time()
        distances, indices = self.index.search(query_embedding, k)
        elapsed = time.time() - start

        valid = [(idx, dist) for idx, dist in zip(indices[0], distances[0]) if 0 <= idx < len(self.memory_ids)]
        result_ids = [self.memory_ids[idx] for idx, _ in valid]
        result_distances = [float(dist) for _, dist in valid]
        return result_ids, result_distances, elapsed


class FAISSIVFPQRetriever(BaselineRetriever):
    """FAISS IVF with Product Quantization baseline."""
    
    def __init__(self, embeddings: np.ndarray = None, memory_ids: List[str] = None, 
                 embeddings_dim: int = None, n_clusters: int = 100, m: int = 64, n_bits: int = 8):
        super().__init__(embeddings, memory_ids, embeddings_dim)
        self.n_clusters = n_clusters
        self.m = m  # number of subquantizers
        self.n_bits = n_bits
    
    def _build_index_impl(self):
        """Build FAISS IVF-PQ index."""
        quantizer = faiss.IndexFlatL2(self.dimension)
        self.index = faiss.IndexIVFPQ(quantizer, self.dimension, self.n_clusters, 
                                     self.m, self.n_bits)
        self.index.train(self.embeddings)
        self.index.add(self.embeddings)
    
    def search(self, query_embedding: np.ndarray, k: int, n_probe: int = 10) -> Tuple[List[str], List[float], float]:
        query_embedding = query_embedding.astype('float32').reshape(1, -1)
        self.index.nprobe = n_probe
        start = time.time()
        distances, indices = self.index.search(query_embedding, k)
        elapsed = time.time() - start

        valid = [(idx, dist) for idx, dist in zip(indices[0], distances[0]) if 0 <= idx < len(self.memory_ids)]
        result_ids = [self.memory_ids[idx] for idx, _ in valid]
        result_distances = [float(dist) for _, dist in valid]
        return result_ids, result_distances, elapsed


class HNSWRetriever(BaselineRetriever):
    """HNSW (Hierarchical Navigable Small World) baseline."""
    
    def __init__(self, embeddings: np.ndarray = None, memory_ids: List[str] = None,
                 embeddings_dim: int = None, M: int = 16, ef_construction: int = 200, ef_search: int = 50):
        super().__init__(embeddings, memory_ids, embeddings_dim)
        # Some runners create the class unconditionally; keep it non-fatal here.
        # build_index/search will raise a clear error if the dependency is missing.
        self.M = M
        self.ef_construction = ef_construction
        self.ef_search = ef_search
    
    def _build_index_impl(self):
        """Build HNSW index."""
        if not HNSW_AVAILABLE:
            raise ImportError("hnswlib not available. Install with: pip install hnswlib")
        self.index = hnswlib.Index(space='l2', dim=self.dimension)
        self.index.init_index(max_elements=len(self.embeddings), 
                            M=self.M, 
                            ef_construction=self.ef_construction)
        self.index.add_items(self.embeddings, list(range(len(self.memory_ids))))
    
    def search(self, query_embedding: np.ndarray, k: int) -> Tuple[List[str], List[float], float]:
        query_embedding = query_embedding.astype('float32').reshape(1, -1)
        self.index.set_ef(self.ef_search)
        start = time.time()
        indices, distances = self.index.knn_query(query_embedding, k=k)
        elapsed = time.time() - start

        valid = [(idx, dist) for idx, dist in zip(indices[0], distances[0]) if 0 <= idx < len(self.memory_ids)]
        result_ids = [self.memory_ids[idx] for idx, _ in valid]
        result_distances = [float(dist) for _, dist in valid]
        return result_ids, result_distances, elapsed


def compare_baselines(
    our_model_retrieval_func,
    embeddings: np.ndarray,
    memory_ids: List[str],
    queries: List[np.ndarray],
    ground_truth: List[List[str]],
    k: int = 10
) -> Dict:
    """
    Compare our model against multiple baselines.
    
    Args:
        our_model_retrieval_func: Function that takes (query, k) and returns (ids, scores, time)
        embeddings: Memory embeddings
        memory_ids: List of memory IDs
        queries: List of query embeddings
        ground_truth: List of relevant memory IDs for each query
        k: Number of results to retrieve
        
    Returns:
        Dictionary with comparison results
    """
    try:
        from .evaluation_metrics import evaluate_retrieval_metrics, evaluate_latency
    except ImportError:
        from evaluation_metrics import evaluate_retrieval_metrics, evaluate_latency
    
    results = {}
    
    # Our model
    print("Evaluating our model...")
    our_retrieved = []
    our_times = []
    for query in queries:
        ids, scores, elapsed = our_model_retrieval_func(query, k)
        our_retrieved.append(ids)
        our_times.append(elapsed)
    
    our_metrics = evaluate_retrieval_metrics(our_retrieved, ground_truth)
    our_latency = evaluate_latency(our_times)
    results["our_model"] = {**our_metrics, **our_latency}
    
    # FAISS Flat
    print("Evaluating FAISS Flat...")
    faiss_flat = FAISSFlatRetriever(embeddings, memory_ids)
    faiss_flat.build_index()
    faiss_flat_retrieved = []
    faiss_flat_times = []
    for query in queries:
        ids, scores, elapsed = faiss_flat.search(query, k)
        faiss_flat_retrieved.append(ids)
        faiss_flat_times.append(elapsed)
    
    faiss_flat_metrics = evaluate_retrieval_metrics(faiss_flat_retrieved, ground_truth)
    faiss_flat_latency = evaluate_latency(faiss_flat_times)
    results["faiss_flat"] = {**faiss_flat_metrics, **faiss_flat_latency}
    
    # FAISS IVF
    print("Evaluating FAISS IVF...")
    try:
        faiss_ivf = FAISSIVFRetriever(embeddings, memory_ids, n_clusters=min(100, len(embeddings)//10))
        faiss_ivf.build_index()
        faiss_ivf_retrieved = []
        faiss_ivf_times = []
        for query in queries:
            ids, scores, elapsed = faiss_ivf.search(query, k)
            faiss_ivf_retrieved.append(ids)
            faiss_ivf_times.append(elapsed)
        
        faiss_ivf_metrics = evaluate_retrieval_metrics(faiss_ivf_retrieved, ground_truth)
        faiss_ivf_latency = evaluate_latency(faiss_ivf_times)
        results["faiss_ivf"] = {**faiss_ivf_metrics, **faiss_ivf_latency}
    except Exception as e:
        print(f"FAISS IVF failed: {e}")
        results["faiss_ivf"] = None
    
    # HNSW
    if HNSW_AVAILABLE:
        print("Evaluating HNSW...")
        try:
            hnsw = HNSWRetriever(embeddings, memory_ids)
            hnsw.build_index()
            hnsw_retrieved = []
            hnsw_times = []
            for query in queries:
                ids, scores, elapsed = hnsw.search(query, k)
                hnsw_retrieved.append(ids)
                hnsw_times.append(elapsed)
            
            hnsw_metrics = evaluate_retrieval_metrics(hnsw_retrieved, ground_truth)
            hnsw_latency = evaluate_latency(hnsw_times)
            results["hnsw"] = {**hnsw_metrics, **hnsw_latency}
        except Exception as e:
            print(f"HNSW failed: {e}")
            results["hnsw"] = None
    
    return results
