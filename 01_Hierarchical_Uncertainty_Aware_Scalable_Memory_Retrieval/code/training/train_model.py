"""
Step 2: Training
Trains the model for uncertainty calibration and hierarchical index optimization
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
import json
import sys
from tqdm import tqdm
from typing import List, Dict, Optional, Tuple

sys.path.append(str(Path(__file__).parent.parent))

from utils.config_loader import load_config
from utils.logger import setup_logger
# Import project-specific model
# from models.memory_model import HierarchicalUncertaintyMemoryModel


class TrainingDataset(Dataset):
    """Dataset for training."""
    
    def __init__(self, training_samples: List[Dict]):
        self.samples = training_samples
        self.embeddings = torch.FloatTensor(
            np.array([s["embedding"] for s in training_samples])
        )
        self.labels = torch.FloatTensor(
            [s.get("label", 0.5) for s in training_samples]
        )
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        return {
            "embedding": self.embeddings[idx],
            "label": self.labels[idx]
        }


class ModelTrainer:
    """Trains the model."""
    
    def __init__(self, model, config: dict, device: str = "cpu"):
        self.model = model.to(device)
        self.device = device
        self.config = config
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=config.get("experiment", {}).get("learning_rate", 1e-4)
        )
        self.criterion = nn.MSELoss()
    
    def train_epoch(self, dataloader: DataLoader) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        
        for batch in tqdm(dataloader, desc="Training"):
            embeddings = batch["embedding"].to(self.device)
            labels = batch["label"].to(self.device)
            
            self.optimizer.zero_grad()
            predictions = self.model(embeddings).squeeze()
            loss = self.criterion(predictions, labels)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(dataloader)
    
    def train(self, train_loader: DataLoader, num_epochs: int, save_path: Path):
        """Train the model."""
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            loss = self.train_epoch(train_loader)
            print(f"Train Loss: {loss:.4f}")
        
        # Save model
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict()
        }, save_path)
        print(f"✅ Model saved to {save_path}")


def main():
    """Main training script."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Train model")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--training-data", type=str, required=True)
    parser.add_argument("--output", type=str, default="trained_model.pt")
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    
    logger = setup_logger("training")
    config = load_config(args.config)
    
    # Load training data
    with open(args.training_data, "r") as f:
        data = json.load(f)
    
    # Create dataset
    dataset = TrainingDataset(data["samples"])
    train_loader = DataLoader(dataset, batch_size=config.get("experiment", {}).get("batch_size", 32), shuffle=True)
    
    # Initialize model (project-specific)
    # model = ModelClass(...)
    # For now, create placeholder
    embedding_dim = len(data["samples"][0]["embedding"])
    model = nn.Sequential(
        nn.Linear(embedding_dim, 512),
        nn.ReLU(),
        nn.Linear(512, 1),
        nn.Sigmoid()
    )
    
    # Train
    trainer = ModelTrainer(model, config)
    trainer.train(train_loader, args.epochs, Path(args.output))
    
    logger.info("✅ Training complete!")


if __name__ == "__main__":
    main()
