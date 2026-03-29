"""
Step 3: Evaluation
Evaluates the trained model
"""

import torch
import numpy as np
from pathlib import Path
import json
import sys
from typing import List, Dict, Optional, Tuple

sys.path.append(str(Path(__file__).parent.parent))

from utils.config_loader import load_config
from utils.logger import setup_logger


class ModelEvaluator:
    """Evaluates the trained model."""
    
    def __init__(self, model, device: str = "cpu"):
        self.model = model.to(device)
        self.device = device
        self.model.eval()
    
    def evaluate(self, test_samples: List[Dict]) -> Dict:
        """Evaluate model performance."""
        embeddings = torch.FloatTensor(
            np.array([s["embedding"] for s in test_samples])
        ).to(self.device)
        
        true_labels = np.array([s.get("label", 0.5) for s in test_samples])
        
        with torch.no_grad():
            predictions = self.model(embeddings).squeeze().cpu().numpy()
        
        # Compute metrics
        mse = np.mean((predictions - true_labels) ** 2)
        mae = np.mean(np.abs(predictions - true_labels))
        
        return {
            "mse": float(mse),
            "mae": float(mae),
            "num_samples": len(test_samples)
        }


def main():
    """Main evaluation script."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate model")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--test-data", type=str, required=True)
    parser.add_argument("--output", type=str, default="evaluation.json")
    args = parser.parse_args()
    
    logger = setup_logger("evaluation")
    config = load_config(args.config)
    
    # Load test data
    with open(args.test_data, "r") as f:
        data = json.load(f)
    
    # Load model
    embedding_dim = len(data["samples"][0]["embedding"])
    model = torch.nn.Sequential(
        torch.nn.Linear(embedding_dim, 512),
        torch.nn.ReLU(),
        torch.nn.Linear(512, 1),
        torch.nn.Sigmoid()
    )
    
    checkpoint = torch.load(args.model, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    
    # Evaluate
    evaluator = ModelEvaluator(model)
    results = evaluator.evaluate(data["samples"])
    
    # Save
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    
    logger.info("✅ Evaluation complete!")
    logger.info(f"MSE: {results['mse']:.4f}, MAE: {results['mae']:.4f}")


if __name__ == "__main__":
    main()
