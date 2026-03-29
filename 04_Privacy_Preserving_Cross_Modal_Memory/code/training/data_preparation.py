"""
Step 1: Data Preparation for Privacy-Preserving Cross-Modal Memory
Creates training data with privacy noise, adversarial examples, and cross-modal features
"""

import os
import numpy as np
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import json
import sys

sys.path.append(str(Path(__file__).parent.parent))

from utils.data_loader import prepare_memories
from utils.encoder import EmbeddingEncoder
from utils.config_loader import load_config
from utils.logger import setup_logger


class TrainingDataPreparator:
    """Prepares training data for privacy-preserving cross-modal adversarial robustness."""
    
    def __init__(self, config: dict):
        self.config = config
        self.epsilon = config.get("privacy", {}).get("epsilon", 1.0)
        self.delta = config.get("privacy", {}).get("delta", 1e-5)
        self.fusion_method = config.get("cross_modal", {}).get("fusion_method", "attention")
    
    def generate_adversarial_examples(self, embedding: np.ndarray, epsilon: float = 0.1) -> np.ndarray:
        """Generate adversarial examples for robustness training."""
        noise = np.random.normal(0, epsilon, embedding.shape)
        adversarial = embedding + noise
        norm = np.linalg.norm(adversarial)
        if norm > 0:
            adversarial = adversarial / norm * np.linalg.norm(embedding)
        return adversarial
    
    def apply_privacy_noise(self, embedding: np.ndarray) -> Tuple[np.ndarray, float]:
        """Apply differential privacy noise."""
        from models.privacy_cross_modal_memory_model import PrivacyPreservingCrossModalMemory
        
        temp_model = PrivacyPreservingCrossModalMemory(
            text_dim=len(embedding),
            image_dim=len(embedding),
            fused_dim=len(embedding),
            epsilon=self.epsilon,
            delta=self.delta
        )
        
        private_embedding = temp_model.add_gaussian_noise(embedding, sensitivity=1.0)
        noise_level = np.linalg.norm(private_embedding - embedding) / (np.linalg.norm(embedding) + 1e-8)
        
        return private_embedding, noise_level
    
    def fuse_embeddings(self, text_emb: np.ndarray, image_emb: Optional[np.ndarray] = None) -> np.ndarray:
        """Fuse text and image embeddings (for cross-modal)."""
        if image_emb is None:
            return text_emb
        
        # Simple fusion (weighted average for now)
        # In practice, would use learned fusion network
        if self.fusion_method == "weighted":
            return 0.6 * text_emb + 0.4 * image_emb
        elif self.fusion_method == "concat":
            return np.concatenate([text_emb, image_emb])
        else:  # attention
            return (text_emb + image_emb) / 2.0
    
    def extract_privacy_features(self, text: str) -> Dict:
        """Extract features that might leak privacy information."""
        has_potential_pii = any(indicator in text.lower() for indicator in [
            "email", "phone", "address", "ssn", "credit card", "password"
        ])
        
        sensitive_topics = ["medical", "health", "financial", "legal", "personal"]
        has_sensitive_topic = any(topic in text.lower() for topic in sensitive_topics)
        
        word_count = len(text.split())
        information_density = word_count / max(len(text), 1)
        
        return {
            "has_potential_pii": int(has_potential_pii),
            "has_sensitive_topic": int(has_sensitive_topic),
            "information_density": information_density,
            "word_count": word_count
        }
    
    def prepare_training_data(
        self,
        memories: List[Tuple[str, str]],
        embeddings: np.ndarray,
        image_embeddings: Optional[np.ndarray] = None
    ) -> Dict:
        """Prepare training data for privacy-preserving cross-modal memory."""
        training_data = {
            "samples": [],
            "adversarial_pairs": [],
            "privacy_pairs": [],
            "cross_modal_pairs": [],
            "stats": {
                "total": len(memories),
                "adversarial_pairs": 0,
                "privacy_pairs": 0,
                "cross_modal_pairs": 0
            }
        }
        
        for idx, (mem_id, text) in enumerate(memories):
            text_emb = embeddings[idx]
            image_emb = image_embeddings[idx] if image_embeddings is not None and idx < len(image_embeddings) else None
            
            # Fuse embeddings
            fused_emb = self.fuse_embeddings(text_emb, image_emb)
            
            # Extract privacy features
            privacy_features = self.extract_privacy_features(text)
            
            # Apply privacy noise
            private_emb, noise_level = self.apply_privacy_noise(fused_emb)
            
            # Generate adversarial example
            adversarial_emb = self.generate_adversarial_examples(fused_emb, epsilon=0.1)
            
            sample = {
                "memory_id": mem_id,
                "text_embedding": text_emb.tolist(),
                "image_embedding": image_emb.tolist() if image_emb is not None else None,
                "fused_embedding": fused_emb.tolist(),
                "private_embedding": private_emb.tolist(),
                "adversarial_embedding": adversarial_emb.tolist(),
                "text": text,
                "privacy_features": privacy_features,
                "noise_level": float(noise_level),
                "requires_privacy": int(privacy_features["has_potential_pii"] or privacy_features["has_sensitive_topic"]),
                "modality": "multimodal" if image_emb is not None else "text"
            }
            training_data["samples"].append(sample)
            
            # Create adversarial pair
            training_data["adversarial_pairs"].append({
                "memory_id": mem_id,
                "original_embedding": fused_emb.tolist(),
                "adversarial_embedding": adversarial_emb.tolist(),
                "perturbation": (adversarial_emb - fused_emb).tolist(),
                "label": 1.0
            })
            training_data["stats"]["adversarial_pairs"] += 1
            
            # Create privacy pair
            training_data["privacy_pairs"].append({
                "memory_id": mem_id,
                "original_embedding": fused_emb.tolist(),
                "private_embedding": private_emb.tolist(),
                "noise_level": float(noise_level),
                "privacy_guarantee": f"({self.epsilon}, {self.delta})-DP",
                "label": 1.0
            })
            training_data["stats"]["privacy_pairs"] += 1
            
            # Create cross-modal pair (if multimodal)
            if image_emb is not None:
                training_data["cross_modal_pairs"].append({
                    "memory_id": mem_id,
                    "text_embedding": text_emb.tolist(),
                    "image_embedding": image_emb.tolist(),
                    "fused_embedding": fused_emb.tolist(),
                    "alignment_score": float(np.dot(text_emb, image_emb) / (np.linalg.norm(text_emb) * np.linalg.norm(image_emb) + 1e-8)),
                    "label": 1.0
                })
                training_data["stats"]["cross_modal_pairs"] += 1
        
        return training_data
    
    def save_training_data(self, data: Dict, output_path: Path):
        """Save training data."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"✅ Saved training data to {output_path}")


def main():
    """Main data preparation script."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Prepare training data for privacy-preserving cross-modal memory")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--output", type=str, default="training_data.json")
    args = parser.parse_args()
    
    logger = setup_logger("data_prep")
    config = load_config(args.config)
    
    # Load memories
    logger.info("Loading memories...")
    dataset_paths = config.get("datasets", {})
    if not dataset_paths:
        _shared = os.environ.get("LLMRESEARCH_SHARED_DATASETS_DIR", "")
        _ds = os.environ.get("DATASET", "")
        if _shared and _ds:
            # Resolve known cluster path aliases
            _DS_ALIAS = {"personachat": "persona_chat", "persona-chat": "persona_chat",
                          "msmarco": "ms_marco", "all_idb": "ALL_IDB Dataset",
                          "blood_cell_all": "Blood cell Cancer [ALL]", "aml": "aml_data",
                          "multi_cancer": "Multi Cancer"}
            _resolved = _DS_ALIAS.get(_ds, _ds)
            _ds_dir = Path(_shared) / (_resolved if (Path(_shared) / _resolved).exists() else _ds)
            dataset_paths = {_ds: str(_ds_dir)}
        elif _shared:
            _defaults = ["ms_marco", "narrativeqa", "natural_questions", "triviaqa", "persona_chat"]
            dataset_paths = {ds: str(Path(_shared) / ds) for ds in _defaults if (Path(_shared) / ds).exists()}
    all_memories = []

    for dataset_name, dataset_path in dataset_paths.items():
        from utils.data_loader import load_dataset_from_path
        memories = load_dataset_from_path(dataset_path)
        all_memories.extend(memories)
        logger.info(f"Loaded {len(memories)} memories from {dataset_name}")
    
    # Encode text
    logger.info("Encoding memories...")
    encoder = EmbeddingEncoder(model_name=config.get("models", {}).get("embedding", "BAAI/bge-large-en-v1.5"))
    texts = [text for _, text in all_memories]
    text_embeddings = encoder.encode(texts, batch_size=config.get("experiment", {}).get("batch_size", 32))
    
    # For cross-modal, we'd also encode images, but for now use text embeddings as placeholder
    image_embeddings = None  # Would load and encode images
    
    # Prepare training data
    preparator = TrainingDataPreparator(config)
    training_data = preparator.prepare_training_data(all_memories, text_embeddings, image_embeddings)
    
    # Save
    preparator.save_training_data(training_data, Path(args.output))
    logger.info("✅ Data preparation complete!")


if __name__ == "__main__":
    main()
