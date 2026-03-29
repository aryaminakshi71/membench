"""
MemBench Evaluator - Comprehensive memory evaluation framework
"""

import numpy as np
from typing import List, Dict, Tuple, Optional, Callable
from dataclasses import dataclass
from pathlib import Path
import json
import time


@dataclass
class EvaluationResult:
    """Represents evaluation results."""
    metric_name: str
    value: float
    details: Optional[Dict] = None


class MemBenchEvaluator:
    """
    Comprehensive memory evaluation framework.
    """
    
    def __init__(self):
        self.evaluation_results: Dict[str, EvaluationResult] = {}
    
    def evaluate_retrieval_accuracy(
        self,
        query_embeddings: np.ndarray,
        memory_embeddings: np.ndarray,
        ground_truth: List[List[int]],
        k: int = 10
    ) -> EvaluationResult:
        """Evaluate retrieval accuracy (precision@k, recall@k, MRR)."""
        precisions = []
        recalls = []
        mrr_scores = []
        
        for i, (query_emb, gt_indices) in enumerate(zip(query_embeddings, ground_truth)):
            # Compute similarities
            similarities = query_emb @ memory_embeddings.T
            top_k_indices = np.argsort(similarities)[-k:][::-1]
            
            # Precision@k
            relevant_retrieved = len(set(top_k_indices) & set(gt_indices))
            precision = relevant_retrieved / k if k > 0 else 0
            precisions.append(precision)
            
            # Recall@k
            recall = relevant_retrieved / len(gt_indices) if len(gt_indices) > 0 else 0
            recalls.append(recall)
            
            # MRR
            mrr = 0.0
            for rank, idx in enumerate(top_k_indices, 1):
                if idx in gt_indices:
                    mrr = 1.0 / rank
                    break
            mrr_scores.append(mrr)
        
        avg_precision = np.mean(precisions)
        avg_recall = np.mean(recalls)
        avg_mrr = np.mean(mrr_scores)
        
        return EvaluationResult(
            metric_name="retrieval_accuracy",
            value=avg_precision,
            details={
                "precision@k": float(avg_precision),
                "recall@k": float(avg_recall),
                "mrr": float(avg_mrr),
                "k": k
            }
        )
    
    def evaluate_latency(
        self,
        retrieval_func: Callable,
        queries: List,
        num_runs: int = 10
    ) -> EvaluationResult:
        """Evaluate retrieval latency."""
        latencies = []
        
        for _ in range(num_runs):
            start_time = time.time()
            for query in queries:
                retrieval_func(query)
            end_time = time.time()
            latencies.append((end_time - start_time) / len(queries))
        
        avg_latency = np.mean(latencies)
        std_latency = np.std(latencies)
        
        return EvaluationResult(
            metric_name="latency",
            value=avg_latency,
            details={
                "mean_latency_ms": float(avg_latency * 1000),
                "std_latency_ms": float(std_latency * 1000),
                "num_runs": num_runs
            }
        )
    
    def evaluate_memory_efficiency(
        self,
        num_memories: int,
        embedding_dim: int,
        index_size: Optional[int] = None
    ) -> EvaluationResult:
        """Evaluate memory efficiency."""
        # Estimate memory usage
        embedding_size = num_memories * embedding_dim * 4  # float32 = 4 bytes
        index_size_actual = index_size or embedding_size
        
        total_size_mb = (embedding_size + index_size_actual) / (1024 * 1024)
        size_per_memory = total_size_mb / num_memories if num_memories > 0 else 0
        
        return EvaluationResult(
            metric_name="memory_efficiency",
            value=size_per_memory,
            details={
                "total_size_mb": float(total_size_mb),
                "size_per_memory_mb": float(size_per_memory),
                "num_memories": num_memories,
                "embedding_dim": embedding_dim
            }
        )
    
    def evaluate_scalability(
        self,
        retrieval_func: Callable,
        query: str,
        memory_sizes: List[int]
    ) -> EvaluationResult:
        """Evaluate scalability with different memory sizes."""
        scalability_results = []
        
        for size in memory_sizes:
            start_time = time.time()
            retrieval_func(query)
            latency = time.time() - start_time
            scalability_results.append({
                "memory_size": size,
                "latency_ms": float(latency * 1000)
            })
        
        # Compute scalability factor (how latency grows with size)
        if len(scalability_results) > 1:
            size_ratio = memory_sizes[-1] / memory_sizes[0]
            latency_ratio = scalability_results[-1]["latency_ms"] / scalability_results[0]["latency_ms"]
            scalability_factor = latency_ratio / size_ratio
        else:
            scalability_factor = 1.0
        
        return EvaluationResult(
            metric_name="scalability",
            value=scalability_factor,
            details={
                "scalability_factor": float(scalability_factor),
                "results": scalability_results
            }
        )
    
    def run_comprehensive_evaluation(
        self,
        query_embeddings: np.ndarray,
        memory_embeddings: np.ndarray,
        ground_truth: List[List[int]],
        retrieval_func: Callable,
        queries: List
    ) -> Dict[str, EvaluationResult]:
        """Run comprehensive evaluation suite."""
        results = {}
        
        # Retrieval accuracy
        results["accuracy"] = self.evaluate_retrieval_accuracy(
            query_embeddings, memory_embeddings, ground_truth
        )
        
        # Latency
        results["latency"] = self.evaluate_latency(retrieval_func, queries)
        
        # Memory efficiency
        results["efficiency"] = self.evaluate_memory_efficiency(
            len(memory_embeddings),
            memory_embeddings.shape[1]
        )
        
        # Scalability
        results["scalability"] = self.evaluate_scalability(
            retrieval_func,
            queries[0] if queries else "",
            [1000, 5000, 10000]
        )
        
        self.evaluation_results = results
        return results
    
    def save_results(self, path: Path):
        """Save evaluation results."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        results_data = {
            name: {
                "metric_name": result.metric_name,
                "value": result.value,
                "details": result.details
            }
            for name, result in self.evaluation_results.items()
        }
        
        with open(path / "evaluation_results.json", "w") as f:
            json.dump(results_data, f, indent=2)
