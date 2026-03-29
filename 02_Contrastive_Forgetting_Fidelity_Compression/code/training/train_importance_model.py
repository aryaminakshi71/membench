"""
Step 2: Contrastive Learning
Trains the importance classification model using contrastive loss with:
- Positive pairs: Similar important memories
- Negative pairs: Important vs. forgettable memories
- Hard negative mining for challenging examples
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import List, Tuple, Optional, Dict
from pathlib import Path
import json
from tqdm import tqdm
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from models.forgetting_model import ContrastiveForgettingModel
from training.data_preparation import TrainingSample, ImportanceDataPreparator
from utils.device import default_device
from utils.logger import setup_logger


class ImportanceDataset(Dataset):
    """Dataset for importance classification training."""
    
    def __init__(self, training_samples: List[TrainingSample]):
        self.samples = training_samples
        self.embeddings = torch.FloatTensor(
            np.array([sample.embedding for sample in training_samples])
        )
        self.labels = torch.FloatTensor(
            [sample.importance_label for sample in training_samples]
        )
        self.memory_ids = [sample.memory_id for sample in training_samples]
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        return {
            "embedding": self.embeddings[idx],
            "label": self.labels[idx],
            "memory_id": self.memory_ids[idx]
        }


class ContrastiveLoss(nn.Module):
    """Contrastive loss for importance learning."""
    
    def __init__(self, margin: float = 1.0, temperature: float = 0.1):
        super().__init__()
        self.margin = margin
        self.temperature = temperature
    
    def forward(
        self,
        anchor_emb: torch.Tensor,
        positive_emb: torch.Tensor,
        negative_emb: torch.Tensor
    ) -> torch.Tensor:
        """Compute contrastive loss."""
        # Project embeddings
        anchor_proj = anchor_emb
        positive_proj = positive_emb
        negative_proj = negative_emb
        
        # Compute similarities
        pos_sim = torch.cosine_similarity(anchor_proj, positive_proj, dim=1)
        neg_sim = torch.cosine_similarity(anchor_proj, negative_proj, dim=1)
        
        # Contrastive loss: maximize positive similarity, minimize negative
        loss = torch.mean(
            torch.clamp(self.margin - pos_sim + neg_sim, min=0.0)
        )
        
        return loss


class ImportanceLoss(nn.Module):
    """Supervised loss for importance prediction."""
    
    def __init__(self):
        super().__init__()
        self.mse_loss = nn.MSELoss()
        self.bce_loss = nn.BCELoss()
    
    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """Compute importance prediction loss."""
        # Combined MSE and BCE loss
        mse = self.mse_loss(predictions, targets)
        bce = self.bce_loss(predictions, targets)
        return mse + bce


class ImportanceTrainer:
    """Trains the importance classification model."""
    
    def __init__(
        self,
        model: ContrastiveForgettingModel,
        device: str = default_device(),
        learning_rate: float = 1e-4,
        batch_size: int = 32,
        num_epochs: int = 10
    ):
        self.model = model.to(device)
        self.device = device
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        
        # Optimizer
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=1e-5
        )
        
        # Loss functions
        self.importance_loss = ImportanceLoss()
        self.contrastive_loss = ContrastiveLoss()
        
        # Training history
        self.history = {
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": []
        }
    
    def create_contrastive_pairs(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
        important_threshold: float = 0.7,
        forgettable_threshold: float = 0.3
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Create positive and negative pairs for contrastive learning."""
        # Find important and forgettable memories
        important_mask = labels >= important_threshold
        forgettable_mask = labels <= forgettable_threshold
        
        important_indices = torch.where(important_mask)[0]
        forgettable_indices = torch.where(forgettable_mask)[0]
        
        if len(important_indices) == 0 or len(forgettable_indices) == 0:
            # Fallback: use top and bottom by label
            sorted_indices = torch.argsort(labels, descending=True)
            important_indices = sorted_indices[:len(sorted_indices)//3]
            forgettable_indices = sorted_indices[-len(sorted_indices)//3:]
        
        # Create pairs
        anchors = []
        positives = []
        negatives = []
        
        for idx in range(len(embeddings)):
            anchor_emb = embeddings[idx]
            anchor_label = labels[idx]
            
            if anchor_label >= important_threshold:
                # Important memory: positive = similar important, negative = forgettable
                if len(important_indices) > 1:
                    pos_idx = important_indices[
                        torch.randint(0, len(important_indices), (1,))
                    ].item()
                    if pos_idx != idx:
                        positives.append(embeddings[pos_idx])
                    else:
                        positives.append(anchor_emb)
                else:
                    positives.append(anchor_emb)
                
                if len(forgettable_indices) > 0:
                    neg_idx = forgettable_indices[
                        torch.randint(0, len(forgettable_indices), (1,))
                    ].item()
                    negatives.append(embeddings[neg_idx])
                else:
                    negatives.append(anchor_emb)
            else:
                # Forgettable memory: positive = similar forgettable, negative = important
                if len(forgettable_indices) > 1:
                    pos_idx = forgettable_indices[
                        torch.randint(0, len(forgettable_indices), (1,))
                    ].item()
                    if pos_idx != idx:
                        positives.append(embeddings[pos_idx])
                    else:
                        positives.append(anchor_emb)
                else:
                    positives.append(anchor_emb)
                
                if len(important_indices) > 0:
                    neg_idx = important_indices[
                        torch.randint(0, len(important_indices), (1,))
                    ].item()
                    negatives.append(embeddings[neg_idx])
                else:
                    negatives.append(anchor_emb)
            
            anchors.append(anchor_emb)
        
        return (
            torch.stack(anchors),
            torch.stack(positives),
            torch.stack(negatives)
        )
    
    def train_epoch(
        self,
        dataloader: DataLoader,
        use_contrastive: bool = True
    ) -> Tuple[float, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        for batch in tqdm(dataloader, desc="Training"):
            embeddings = batch["embedding"].to(self.device)
            labels = batch["label"].to(self.device)
            
            self.optimizer.zero_grad()
            
            # Forward pass
            predictions = self.model(embeddings).squeeze()
            
            # Supervised loss
            loss = self.importance_loss(predictions, labels)
            
            # Contrastive loss (if enabled)
            if use_contrastive:
                anchors, positives, negatives = self.create_contrastive_pairs(
                    embeddings, labels
                )
                anchors = anchors.to(self.device)
                positives = positives.to(self.device)
                negatives = negatives.to(self.device)
                
                # Project for contrastive learning
                anchor_proj = self.model.projection(anchors)
                positive_proj = self.model.projection(positives)
                negative_proj = self.model.projection(negatives)
                
                contrastive = self.contrastive_loss(
                    anchor_proj, positive_proj, negative_proj
                )
                loss = loss + 0.5 * contrastive
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Metrics
            total_loss += loss.item()
            predictions_binary = (predictions > 0.5).float()
            labels_binary = (labels > 0.5).float()
            total_correct += (predictions_binary == labels_binary).sum().item()
            total_samples += len(labels)
        
        avg_loss = total_loss / len(dataloader)
        accuracy = total_correct / total_samples if total_samples > 0 else 0.0
        
        return avg_loss, accuracy
    
    def validate(
        self,
        dataloader: DataLoader
    ) -> Tuple[float, float]:
        """Validate the model."""
        self.model.eval()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        with torch.no_grad():
            for batch in dataloader:
                embeddings = batch["embedding"].to(self.device)
                labels = batch["label"].to(self.device)
                
                predictions = self.model(embeddings).squeeze()
                loss = self.importance_loss(predictions, labels)
                
                total_loss += loss.item()
                predictions_binary = (predictions > 0.5).float()
                labels_binary = (labels > 0.5).float()
                total_correct += (predictions_binary == labels_binary).sum().item()
                total_samples += len(labels)
        
        avg_loss = total_loss / len(dataloader)
        accuracy = total_correct / total_samples if total_samples > 0 else 0.0
        
        return avg_loss, accuracy
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        use_contrastive: bool = True,
        save_path: Optional[Path] = None
    ):
        """Train the model."""
        best_val_loss = float('inf')
        
        for epoch in range(self.num_epochs):
            print(f"\nEpoch {epoch+1}/{self.num_epochs}")
            
            # Train
            train_loss, train_acc = self.train_epoch(train_loader, use_contrastive)
            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)
            
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            
            # Validate
            if val_loader:
                val_loss, val_acc = self.validate(val_loader)
                self.history["val_loss"].append(val_loss)
                self.history["val_acc"].append(val_acc)
                print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
                
                # Save best model
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    if save_path:
                        self.save_model(save_path)
                        print(f"✅ Saved best model (val_loss: {val_loss:.4f})")
        
        return self.history
    
    def save_model(self, path: Path):
        """Save trained model."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "history": self.history
        }, path / "trained_model.pt")
        
        print(f"✅ Model saved to {path / 'trained_model.pt'}")


def main():
    """Main training script."""
    import argparse
    from utils.config_loader import load_config
    
    parser = argparse.ArgumentParser(description="Train importance classification model")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--training-data", type=str, required=True,
                       help="Path to training data JSON file")
    parser.add_argument("--output", type=str, default="results/trained_model")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--use-contrastive", action="store_true", default=True)
    parser.add_argument("--val-split", type=float, default=0.2)
    
    args = parser.parse_args()
    
    # Setup
    logger = setup_logger("training", log_file="training.log")
    config = load_config(args.config)
    
    # Load training data
    logger.info(f"Loading training data from {args.training_data}")
    with open(args.training_data, "r") as f:
        data = json.load(f)
    
    samples = [
        TrainingSample(
            memory_id=s["memory_id"],
            embedding=np.array(s["embedding"]),
            text=s["text"],
            importance_label=s["importance_label"],
            features=s["features"]
        )
        for s in data["samples"]
    ]
    
    logger.info(f"Loaded {len(samples)} training samples")
    
    # Split train/val
    split_idx = int(len(samples) * (1 - args.val_split))
    train_samples = samples[:split_idx]
    val_samples = samples[split_idx:]
    
    logger.info(f"Train: {len(train_samples)}, Val: {len(val_samples)}")
    
    # Create datasets
    train_dataset = ImportanceDataset(train_samples)
    val_dataset = ImportanceDataset(val_samples)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Initialize model
    embedding_dim = len(samples[0].embedding)
    model = ContrastiveForgettingModel(
        embedding_dim=embedding_dim,
        hidden_dim=config.get("models", {}).get("hidden_dim", 512)
    )
    
    # Train
    trainer = ImportanceTrainer(
        model=model,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        num_epochs=args.epochs
    )
    
    logger.info("Starting training...")
    history = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        use_contrastive=args.use_contrastive,
        save_path=Path(args.output)
    )
    
    logger.info("✅ Training completed!")
    logger.info(f"Final train accuracy: {history['train_acc'][-1]:.4f}")
    if history['val_acc']:
        logger.info(f"Final val accuracy: {history['val_acc'][-1]:.4f}")


if __name__ == "__main__":
    main()
