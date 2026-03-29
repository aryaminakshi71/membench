"""
Step 4: Iterative Refinement
Applies selective compression strategies based on learned importance scores:
- Different compression levels for different importance categories
- Iterative optimization of compression ratios
- Performance monitoring and adjustment
"""

import torch
import numpy as np
from pathlib import Path
import json
from typing import Dict, List, Tuple, Optional
import sys
from tqdm import tqdm

sys.path.append(str(Path(__file__).parent.parent))

from models.forgetting_model import ContrastiveForgettingModel
from models.compression_model import FidelityGuaranteedCompressor
from utils.logger import setup_logger
from utils.encoder import EmbeddingEncoder
from utils.data_loader import prepare_memories


class SelectiveCompressor:
    """Applies selective compression based on importance scores."""
    
    def __init__(
        self,
        model: ContrastiveForgettingModel,
        important_threshold: float = 0.7,
        forgettable_threshold: float = 0.3,
        important_compression_ratio: float = 0.7,  # Less compression
        forgettable_compression_ratio: float = 0.2,  # More compression
        neutral_compression_ratio: float = 0.5,  # Medium compression
        fidelity_threshold: float = 0.95
    ):
        self.model = model
        self.important_threshold = important_threshold
        self.forgettable_threshold = forgettable_threshold
        self.important_compression_ratio = important_compression_ratio
        self.forgettable_compression_ratio = forgettable_compression_ratio
        self.neutral_compression_ratio = neutral_compression_ratio
        self.fidelity_threshold = fidelity_threshold
    
    def compress_selectively(
        self,
        memories: Dict[str, Dict],
        embeddings: np.ndarray,
        memory_to_index: Dict[str, int]
    ) -> Dict:
        """Apply selective compression based on importance scores."""
        # Get importance scores
        embeddings_tensor = torch.FloatTensor(embeddings)
        with torch.no_grad():
            importance_scores = self.model(embeddings_tensor).squeeze().cpu().numpy()
        
        # Categorize memories
        important_indices = np.where(importance_scores >= self.important_threshold)[0]
        forgettable_indices = np.where(importance_scores <= self.forgettable_threshold)[0]
        neutral_indices = np.where(
            (importance_scores > self.forgettable_threshold) & 
            (importance_scores < self.important_threshold)
        )[0]
        
        results = {
            "important": {
                "indices": important_indices.tolist(),
                "count": len(important_indices),
                "compressed_embeddings": None,
                "metadata": {}
            },
            "forgettable": {
                "indices": forgettable_indices.tolist(),
                "count": len(forgettable_indices),
                "compressed_embeddings": None,
                "metadata": {}
            },
            "neutral": {
                "indices": neutral_indices.tolist(),
                "count": len(neutral_indices),
                "compressed_embeddings": None,
                "metadata": {}
            },
            "overall": {
                "total_memories": len(embeddings),
                "compression_ratio": 0.0,
                "fidelity": 0.0,
                "storage_reduction": 0.0
            }
        }
        
        # Compress each category
        for category, indices, ratio in [
            ("important", important_indices, self.important_compression_ratio),
            ("forgettable", forgettable_indices, self.forgettable_compression_ratio),
            ("neutral", neutral_indices, self.neutral_compression_ratio)
        ]:
            if len(indices) > 0:
                category_emb = embeddings[indices]
                compressor = FidelityGuaranteedCompressor(
                    compression_ratio=ratio,
                    fidelity_threshold=self.fidelity_threshold
                )
                compressed, metadata = compressor.compress_with_fidelity(category_emb)
                
                results[category]["compressed_embeddings"] = compressed.tolist()
                results[category]["metadata"] = {
                    "compression_ratio": float(metadata.get("compression_ratio", 0.0)),
                    "fidelity": float(metadata.get("fidelity", 0.0))
                }
        
        # Compute overall statistics
        total_original_size = len(embeddings) * embeddings[0].nbytes
        total_compressed_size = 0.0
        total_fidelity = 0.0
        total_count = 0
        
        for category in ["important", "forgettable", "neutral"]:
            cat_data = results[category]
            if cat_data["count"] > 0 and cat_data["compressed_embeddings"] is not None:
                compressed_emb = np.array(cat_data["compressed_embeddings"])
                compressed_size = len(compressed_emb) * compressed_emb[0].nbytes
                total_compressed_size += compressed_size
                total_fidelity += cat_data["metadata"]["fidelity"] * cat_data["count"]
                total_count += cat_data["count"]
        
        if total_original_size > 0:
            results["overall"]["compression_ratio"] = total_original_size / total_compressed_size if total_compressed_size > 0 else 0.0
            results["overall"]["storage_reduction"] = 1.0 - (total_compressed_size / total_original_size) if total_original_size > 0 else 0.0
        
        if total_count > 0:
            results["overall"]["fidelity"] = total_fidelity / total_count
        
        return results
    
    def optimize_compression_ratios(
        self,
        memories: Dict[str, Dict],
        embeddings: np.ndarray,
        memory_to_index: Dict[str, int],
        target_fidelity: float = 0.95,
        min_compression_ratio: float = 0.1,
        max_compression_ratio: float = 0.9,
        max_iterations: int = 10
    ) -> Dict:
        """Iteratively optimize compression ratios to achieve target fidelity."""
        best_ratios = {
            "important": self.important_compression_ratio,
            "forgettable": self.forgettable_compression_ratio,
            "neutral": self.neutral_compression_ratio
        }
        
        best_fidelity = 0.0
        best_results = None
        
        for iteration in range(max_iterations):
            # Try different ratios
            for category in ["important", "forgettable", "neutral"]:
                # Binary search for optimal ratio
                low = min_compression_ratio
                high = max_compression_ratio
                
                for _ in range(5):  # 5 binary search steps
                    mid = (low + high) / 2
                    best_ratios[category] = mid
                    
                    # Test compression
                    self.important_compression_ratio = best_ratios["important"]
                    self.forgettable_compression_ratio = best_ratios["forgettable"]
                    self.neutral_compression_ratio = best_ratios["neutral"]
                    
                    results = self.compress_selectively(memories, embeddings, memory_to_index)
                    fidelity = results["overall"]["fidelity"]
                    
                    if fidelity >= target_fidelity:
                        # Can compress more
                        high = mid
                    else:
                        # Need less compression
                        low = mid
            
            # Update best
            if results["overall"]["fidelity"] > best_fidelity:
                best_fidelity = results["overall"]["fidelity"]
                best_results = results
        
        return {
            "optimized_ratios": best_ratios,
            "results": best_results,
            "fidelity": best_fidelity
        }


def main():
    """Main iterative refinement script."""
    import argparse
    from utils.config_loader import load_config
    
    parser = argparse.ArgumentParser(description="Apply selective compression")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--model", type=str, required=True,
                       help="Path to trained model directory")
    parser.add_argument("--output", type=str, default="results/selective_compression.json")
    parser.add_argument("--optimize", action="store_true",
                       help="Optimize compression ratios iteratively")
    
    args = parser.parse_args()
    
    # Setup
    logger = setup_logger("refinement", log_file="refinement.log")
    config = load_config(args.config)
    
    # Load model
    logger.info(f"Loading model from {args.model}")
    embedding_model = config.get("models", {}).get("embedding", "BAAI/bge-large-en-v1.5")
    encoder = EmbeddingEncoder(model_name=embedding_model)
    embedding_dim = encoder.get_embedding_dim()
    
    model = ContrastiveForgettingModel(
        embedding_dim=embedding_dim,
        hidden_dim=config.get("models", {}).get("hidden_dim", 512)
    )
    
    model_path = Path(args.model) / "trained_model.pt"
    checkpoint = torch.load(model_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    
    # Load memories
    logger.info("Loading memories...")
    dataset_paths = config.get("datasets", {})
    all_memories = []
    
    for dataset_name, dataset_path in dataset_paths.items():
        memories = prepare_memories(dataset_path)
        all_memories.extend(memories)
        logger.info(f"Loaded {len(memories)} memories from {dataset_name}")
    
    # Encode
    logger.info(f"Encoding {len(all_memories)} memories...")
    texts = [text for _, text in all_memories]
    embeddings = encoder.encode(texts, batch_size=config.get("experiment", {}).get("batch_size", 32))
    
    # Create memory mapping
    memory_to_index = {mem_id: idx for idx, (mem_id, _) in enumerate(all_memories)}
    memories_dict = {mem_id: {"text": text} for mem_id, text in all_memories}
    
    # Initialize selective compressor
    compressor = SelectiveCompressor(
        model=model,
        important_threshold=config.get("experiment", {}).get("importance_threshold", 0.7),
        forgettable_threshold=config.get("experiment", {}).get("forgettable_threshold", 0.3)
    )
    
    # Apply selective compression
    if args.optimize:
        logger.info("Optimizing compression ratios...")
        results = compressor.optimize_compression_ratios(
            memories_dict, embeddings, memory_to_index
        )
        logger.info(f"Optimized ratios: {results['optimized_ratios']}")
        logger.info(f"Final fidelity: {results['fidelity']:.4f}")
        output_data = results
    else:
        logger.info("Applying selective compression...")
        results = compressor.compress_selectively(
            memories_dict, embeddings, memory_to_index
        )
        output_data = results
    
    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=2)
    
    logger.info("✅ Selective compression completed!")
    logger.info(f"Overall compression ratio: {results['overall']['compression_ratio']:.2f}x")
    logger.info(f"Storage reduction: {results['overall']['storage_reduction']*100:.2f}%")
    logger.info(f"Overall fidelity: {results['overall']['fidelity']:.4f}")


if __name__ == "__main__":
    main()
