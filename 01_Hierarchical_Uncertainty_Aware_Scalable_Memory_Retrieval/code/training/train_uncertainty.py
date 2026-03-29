"""
Training script for uncertainty estimation.
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
import sys
from typing import Optional

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from models.uncertainty_estimator import UncertaintyEstimator
from models.encoder import EmbeddingEncoder
from utils.config_loader import load_config
from utils.logger import setup_logger


def train_uncertainty_estimator(
    embeddings: np.ndarray,
    config: dict,
    output_path: Optional[str] = None
):
    """
    Train uncertainty estimator on embeddings.
    
    Args:
        embeddings: Training embeddings (n_samples, embedding_dim)
        config: Configuration dictionary
        output_path: Optional path to save model
    """
    logger = setup_logger("train_uncertainty")
    logger.info("Training uncertainty estimator...")
    
    embedding_dim = embeddings.shape[1]
    method = config.get("uncertainty_method", "ensemble")
    
    # Initialize uncertainty estimator
    estimator = UncertaintyEstimator(
        embedding_dim=embedding_dim,
        method=method,
        n_components=config.get("uncertainty_n_components", 5)
    )
    
    if method == "gmm":
        # Fit GMM
        logger.info("Fitting GMM for uncertainty estimation...")
        estimator.fit_gmm(embeddings)
        logger.info("GMM fitted successfully")
    elif method == "ensemble":
        # Train ensemble projections
        logger.info("Training ensemble projections...")
        estimator.train()
        
        # Convert to tensor
        embeddings_tensor = torch.from_numpy(embeddings).float()
        
        # Simple training: minimize variance across projections
        optimizer = torch.optim.Adam(estimator.parameters(), lr=1e-4)
        criterion = nn.MSELoss()
        
        n_epochs = config.get("uncertainty_epochs", 10)
        batch_size = config.get("uncertainty_batch_size", 32)
        
        for epoch in range(n_epochs):
            total_loss = 0
            n_batches = 0
            
            for i in range(0, len(embeddings_tensor), batch_size):
                batch = embeddings_tensor[i:i+batch_size]
                
                optimizer.zero_grad()
                
                # Get projections
                projections = [proj(batch) for proj in estimator.projections]
                
                # Loss: encourage diversity (variance) across projections
                stacked = torch.stack(projections, dim=0)
                mean_proj = torch.mean(stacked, dim=0)
                
                # Variance loss: maximize variance
                variance = torch.var(stacked, dim=0)
                loss = -torch.mean(variance)  # Negative because we want to maximize
                
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                n_batches += 1
            
            avg_loss = total_loss / n_batches if n_batches > 0 else 0
            logger.info(f"Epoch {epoch+1}/{n_epochs}, Loss: {avg_loss:.4f}")
        
        estimator.eval()
        logger.info("Ensemble training completed")
    
    # Save model if path provided
    if output_path:
        torch.save(estimator.state_dict(), output_path)
        logger.info(f"Model saved to {output_path}")
    
    return estimator


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train uncertainty estimator")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--embeddings", type=str, required=True, help="Path to embeddings file (.npy)")
    parser.add_argument("--output", type=str, help="Output path for trained model")
    
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Load embeddings
    embeddings = np.load(args.embeddings)
    
    # Train
    estimator = train_uncertainty_estimator(embeddings, config, args.output)
