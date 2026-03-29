"""
Step 3: Evaluation
Evaluates the trained importance classification model:
- Importance score distributions
- Classification accuracy (important vs. forgettable)
- Selective compression performance
- End-to-end retrieval quality with compressed memories
"""

import torch
import numpy as np
from pathlib import Path
import json
from typing import Dict, List, Tuple, Optional
import sys
from collections import defaultdict
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import matplotlib.pyplot as plt

sys.path.append(str(Path(__file__).parent.parent))

from models.forgetting_model import ContrastiveForgettingModel
from models.compression_model import FidelityGuaranteedCompressor
from training.data_preparation import TrainingSample
from utils.device import default_device
from utils.logger import setup_logger


class ModelEvaluator:
    """Evaluates the trained importance classification model."""
    
    def __init__(
        self,
        model: ContrastiveForgettingModel,
        device: str = default_device()
    ):
        self.model = model.to(device)
        self.device = device
        self.model.eval()
    
    def evaluate_classification(
        self,
        test_samples: List[TrainingSample],
        important_threshold: float = 0.7,
        forgettable_threshold: float = 0.3
    ) -> Dict:
        """Evaluate classification performance."""
        embeddings = torch.FloatTensor(
            np.array([sample.embedding for sample in test_samples])
        ).to(self.device)
        
        true_labels = np.array([sample.importance_label for sample in test_samples])
        
        # Get predictions
        with torch.no_grad():
            predictions = self.model(embeddings).squeeze().cpu().numpy()
        
        # Binary classification: important vs. forgettable
        true_binary = []
        pred_binary = []
        
        for true_label, pred_label in zip(true_labels, predictions):
            if true_label >= important_threshold:
                true_binary.append(1)  # Important
            elif true_label <= forgettable_threshold:
                true_binary.append(0)  # Forgettable
            else:
                continue  # Skip neutral for binary classification
            
            if pred_label >= important_threshold:
                pred_binary.append(1)
            elif pred_label <= forgettable_threshold:
                pred_binary.append(0)
            else:
                # Use closest threshold
                if abs(pred_label - important_threshold) < abs(pred_label - forgettable_threshold):
                    pred_binary.append(1)
                else:
                    pred_binary.append(0)
        
        if len(true_binary) == 0:
            return {"error": "No valid samples for binary classification"}
        
        # Compute metrics
        accuracy = accuracy_score(true_binary, pred_binary)
        precision = precision_score(true_binary, pred_binary, zero_division=0)
        recall = recall_score(true_binary, pred_binary, zero_division=0)
        f1 = f1_score(true_binary, pred_binary, zero_division=0)
        
        # ROC AUC (using continuous predictions)
        try:
            roc_auc = roc_auc_score(true_binary, [p for p, t in zip(predictions, true_labels) 
                                                  if t >= important_threshold or t <= forgettable_threshold])
        except (ValueError, IndexError):
            roc_auc = 0.0
        
        return {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "roc_auc": float(roc_auc),
            "num_samples": len(true_binary)
        }
    
    def analyze_importance_distribution(
        self,
        test_samples: List[TrainingSample],
        important_threshold: float = 0.7,
        forgettable_threshold: float = 0.3
    ) -> Dict:
        """Analyze importance score distribution."""
        embeddings = torch.FloatTensor(
            np.array([sample.embedding for sample in test_samples])
        ).to(self.device)
        
        true_labels = np.array([sample.importance_label for sample in test_samples])
        
        # Get predictions
        with torch.no_grad():
            predictions = self.model(embeddings).squeeze().cpu().numpy()
        
        # Categorize
        true_important = np.sum(true_labels >= important_threshold)
        true_forgettable = np.sum(true_labels <= forgettable_threshold)
        true_neutral = len(true_labels) - true_important - true_forgettable
        
        pred_important = np.sum(predictions >= important_threshold)
        pred_forgettable = np.sum(predictions <= forgettable_threshold)
        pred_neutral = len(predictions) - pred_important - pred_forgettable
        
        # Statistics
        stats = {
            "true_distribution": {
                "important": int(true_important),
                "forgettable": int(true_forgettable),
                "neutral": int(true_neutral),
                "total": len(true_labels)
            },
            "predicted_distribution": {
                "important": int(pred_important),
                "forgettable": int(pred_forgettable),
                "neutral": int(pred_neutral),
                "total": len(predictions)
            },
            "score_statistics": {
                "mean": float(np.mean(predictions)),
                "std": float(np.std(predictions)),
                "min": float(np.min(predictions)),
                "max": float(np.max(predictions)),
                "median": float(np.median(predictions))
            }
        }
        
        return stats
    
    def evaluate_selective_compression(
        self,
        test_samples: List[TrainingSample],
        compressor: FidelityGuaranteedCompressor,
        important_threshold: float = 0.7,
        forgettable_threshold: float = 0.3,
        important_compression_ratio: float = 0.7,  # Less compression for important
        forgettable_compression_ratio: float = 0.2  # More compression for forgettable
    ) -> Dict:
        """Evaluate selective compression based on importance."""
        embeddings = torch.FloatTensor(
            np.array([sample.embedding for sample in test_samples])
        ).to(self.device)
        
        # Get importance predictions
        with torch.no_grad():
            importance_scores = self.model(embeddings).squeeze().cpu().numpy()
        
        # Categorize memories
        important_indices = np.where(importance_scores >= important_threshold)[0]
        forgettable_indices = np.where(importance_scores <= forgettable_threshold)[0]
        neutral_indices = np.where(
            (importance_scores > forgettable_threshold) & 
            (importance_scores < important_threshold)
        )[0]
        
        embeddings_np = np.array([sample.embedding for sample in test_samples])
        
        results = {
            "important": {"count": 0, "compression_ratio": 0.0, "fidelity": 0.0},
            "forgettable": {"count": 0, "compression_ratio": 0.0, "fidelity": 0.0},
            "neutral": {"count": 0, "compression_ratio": 0.0, "fidelity": 0.0},
            "overall": {"compression_ratio": 0.0, "fidelity": 0.0}
        }
        
        # Compress important memories (less compression)
        if len(important_indices) > 0:
            important_emb = embeddings_np[important_indices]
            comp = FidelityGuaranteedCompressor(
                compression_ratio=important_compression_ratio,
                fidelity_threshold=0.95
            )
            compressed, metadata = comp.compress_with_fidelity(important_emb)
            results["important"] = {
                "count": len(important_indices),
                "compression_ratio": metadata.get("compression_ratio", 0.0),
                "fidelity": metadata.get("fidelity", 0.0)
            }
        
        # Compress forgettable memories (more compression)
        if len(forgettable_indices) > 0:
            forgettable_emb = embeddings_np[forgettable_indices]
            comp = FidelityGuaranteedCompressor(
                compression_ratio=forgettable_compression_ratio,
                fidelity_threshold=0.95
            )
            compressed, metadata = comp.compress_with_fidelity(forgettable_emb)
            results["forgettable"] = {
                "count": len(forgettable_indices),
                "compression_ratio": metadata.get("compression_ratio", 0.0),
                "fidelity": metadata.get("fidelity", 0.0)
            }
        
        # Compress neutral memories (medium compression)
        if len(neutral_indices) > 0:
            neutral_emb = embeddings_np[neutral_indices]
            comp = FidelityGuaranteedCompressor(
                compression_ratio=0.5,
                fidelity_threshold=0.95
            )
            compressed, metadata = comp.compress_with_fidelity(neutral_emb)
            results["neutral"] = {
                "count": len(neutral_indices),
                "compression_ratio": metadata.get("compression_ratio", 0.0),
                "fidelity": metadata.get("fidelity", 0.0)
            }
        
        # Overall compression (weighted average)
        total_size = len(embeddings_np) * embeddings_np[0].nbytes
        compressed_size = 0.0
        total_fidelity = 0.0
        total_count = 0
        
        for category in ["important", "forgettable", "neutral"]:
            cat_data = results[category]
            if cat_data["count"] > 0:
                # Estimate compressed size
                cat_emb = embeddings_np[
                    important_indices if category == "important" else
                    (forgettable_indices if category == "forgettable" else neutral_indices)
                ]
                original_size = len(cat_emb) * cat_emb[0].nbytes
                compressed_size += original_size / cat_data["compression_ratio"]
                total_fidelity += cat_data["fidelity"] * cat_data["count"]
                total_count += cat_data["count"]
        
        if total_size > 0:
            results["overall"]["compression_ratio"] = total_size / compressed_size if compressed_size > 0 else 0.0
        if total_count > 0:
            results["overall"]["fidelity"] = total_fidelity / total_count
        
        return results
    
    def save_evaluation_results(
        self,
        results: Dict,
        output_path: Path
    ):
        """Save evaluation results to disk."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)
        
        print(f"✅ Evaluation results saved to {output_path}")


def main():
    """Main evaluation script."""
    import argparse
    from utils.config_loader import load_config
    
    parser = argparse.ArgumentParser(description="Evaluate trained importance model")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--model", type=str, required=True,
                       help="Path to trained model directory")
    parser.add_argument("--test-data", type=str, required=True,
                       help="Path to test data JSON file")
    parser.add_argument("--output", type=str, default="results/evaluation.json")
    parser.add_argument("--important-threshold", type=float, default=0.7)
    parser.add_argument("--forgettable-threshold", type=float, default=0.3)
    
    args = parser.parse_args()
    
    # Setup
    logger = setup_logger("evaluation", log_file="evaluation.log")
    config = load_config(args.config)
    
    # Load test data
    logger.info(f"Loading test data from {args.test_data}")
    with open(args.test_data, "r") as f:
        data = json.load(f)
    
    test_samples = [
        TrainingSample(
            memory_id=s["memory_id"],
            embedding=np.array(s["embedding"]),
            text=s["text"],
            importance_label=s["importance_label"],
            features=s["features"]
        )
        for s in data["samples"]
    ]
    
    logger.info(f"Loaded {len(test_samples)} test samples")
    
    # Load model
    logger.info(f"Loading model from {args.model}")
    embedding_dim = len(test_samples[0].embedding)
    model = ContrastiveForgettingModel(
        embedding_dim=embedding_dim,
        hidden_dim=config.get("models", {}).get("hidden_dim", 512)
    )
    
    model_path = Path(args.model) / "trained_model.pt"
    checkpoint = torch.load(model_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    
    # Initialize compressor
    compressor = FidelityGuaranteedCompressor(
        compression_ratio=config.get("compression", {}).get("ratio", 0.5),
        fidelity_threshold=config.get("compression", {}).get("fidelity_threshold", 0.95)
    )
    
    # Evaluate
    evaluator = ModelEvaluator(model)
    
    logger.info("Evaluating classification performance...")
    classification_results = evaluator.evaluate_classification(
        test_samples,
        args.important_threshold,
        args.forgettable_threshold
    )
    
    logger.info("Analyzing importance distribution...")
    distribution_results = evaluator.analyze_importance_distribution(
        test_samples,
        args.important_threshold,
        args.forgettable_threshold
    )
    
    logger.info("Evaluating selective compression...")
    compression_results = evaluator.evaluate_selective_compression(
        test_samples,
        compressor,
        args.important_threshold,
        args.forgettable_threshold
    )
    
    # Combine results
    all_results = {
        "classification": classification_results,
        "distribution": distribution_results,
        "selective_compression": compression_results
    }
    
    # Save
    evaluator.save_evaluation_results(all_results, args.output)
    
    # Print summary
    logger.info("\n" + "="*50)
    logger.info("EVALUATION SUMMARY")
    logger.info("="*50)
    logger.info(f"Classification Accuracy: {classification_results.get('accuracy', 0):.4f}")
    logger.info(f"F1 Score: {classification_results.get('f1_score', 0):.4f}")
    logger.info(f"\nDistribution:")
    logger.info(f"  Important: {distribution_results['predicted_distribution']['important']}")
    logger.info(f"  Forgettable: {distribution_results['predicted_distribution']['forgettable']}")
    logger.info(f"  Neutral: {distribution_results['predicted_distribution']['neutral']}")
    logger.info(f"\nSelective Compression:")
    logger.info(f"  Overall Ratio: {compression_results['overall']['compression_ratio']:.2f}x")
    logger.info(f"  Overall Fidelity: {compression_results['overall']['fidelity']:.4f}")


if __name__ == "__main__":
    main()
