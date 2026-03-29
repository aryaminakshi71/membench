"""
Step 1: Data Preparation
Creates labeled training data for uncertainty calibration and hierarchical index optimization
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
    """Prepares training data for uncertainty calibration and hierarchical index optimization."""
    
    def __init__(self, config: dict):
        self.config = config
    
    def prepare_training_data(
        self,
        memories: List[Tuple[str, str]],
        embeddings: np.ndarray
    ) -> Dict:
        """Prepare training data."""
        # Project-specific data preparation logic
        training_data = {
            "samples": [],
            "stats": {"total": len(memories)}
        }
        
        for idx, (mem_id, text) in enumerate(memories):
            sample = {
                "memory_id": mem_id,
                "embedding": embeddings[idx].tolist(),
                "text": text,
                "label": 0.5  # Placeholder - project-specific
            }
            training_data["samples"].append(sample)
        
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
    
    parser = argparse.ArgumentParser(description="Prepare training data")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--output", type=str, default="training_data.json")
    args = parser.parse_args()
    
    logger = setup_logger("data_prep")
    config = load_config(args.config)
    
    # Load memories
    logger.info("Loading memories...")
    dataset_paths = config.get("datasets", {})
    # Fallback: use LLMRESEARCH_SHARED_DATASETS_DIR env var when config has no datasets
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
        memories = prepare_memories(dataset_path)
        all_memories.extend(memories)
        logger.info(f"Loaded {len(memories)} memories from {dataset_name}")
    
    # Encode
    logger.info("Encoding memories...")
    encoder = EmbeddingEncoder(model_name=config.get("models", {}).get("embedding", "BAAI/bge-large-en-v1.5"))
    texts = [text for _, text in all_memories]
    embeddings = encoder.encode(texts, batch_size=config.get("experiment", {}).get("batch_size", 32))
    
    # Prepare training data
    preparator = TrainingDataPreparator(config)
    training_data = preparator.prepare_training_data(all_memories, embeddings)
    
    # Save
    preparator.save_training_data(training_data, Path(args.output))
    logger.info("✅ Data preparation complete!")


if __name__ == "__main__":
    main()
