"""
Step 1: Data Preparation for Continual Temporal-Relational Memory
Creates labeled training data combining temporal relationships, relational structure, and continual learning
"""

import os
import numpy as np
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import json
import sys
from datetime import datetime

sys.path.append(str(Path(__file__).parent.parent))

from utils.data_loader import prepare_memories
from utils.encoder import EmbeddingEncoder
from utils.config_loader import load_config
from utils.logger import setup_logger


class TrainingDataPreparator:
    """Prepares training data for continual temporal-relational memory learning."""
    
    def __init__(self, config: dict):
        self.config = config
        self.temporal_window = config.get("temporal", {}).get("time_window_size", 86400)
        self.max_relation_depth = config.get("relational", {}).get("max_relation_depth", 2)
        self.importance_threshold = config.get("continual", {}).get("importance_threshold", 0.5)
    
    def extract_temporal_features(self, text: str, timestamp: float, all_memories: List[Tuple[str, str, float]]) -> Dict:
        """Extract temporal features for relationship learning."""
        window_memories = [
            (mem_id, mem_text, mem_ts) 
            for mem_id, mem_text, mem_ts in all_memories
            if abs(mem_ts - timestamp) <= self.temporal_window
        ]
        
        has_temporal_markers = any(marker in text.lower() for marker in [
            "after", "before", "then", "next", "later", "earlier", "during", "while"
        ])
        
        num_related = len(window_memories)
        
        return {
            "has_temporal_markers": int(has_temporal_markers),
            "num_related_in_window": num_related,
            "temporal_density": num_related / max(self.temporal_window, 1)
        }
    
    def extract_relation_features(self, text: str, all_memories: List[Tuple[str, str]]) -> Dict:
        """Extract relational features for typed relationship learning."""
        relation_indicators = {
            "causes": ["causes", "leads to", "results in"],
            "part_of": ["part of", "belongs to", "contains"],
            "similar_to": ["similar", "like", "resembles"],
            "opposite_of": ["opposite", "contrary", "unlike"]
        }
        
        relation_types = []
        for rel_type, indicators in relation_indicators.items():
            if any(ind in text.lower() for ind in indicators):
                relation_types.append(rel_type)
        
        text_words = set(text.lower().split())
        entity_overlap = sum(
            1 for _, other_text in all_memories[:100]
            if len(text_words & set(other_text.lower().split())) > 3
        )
        
        return {
            "relation_types": relation_types,
            "num_relation_types": len(relation_types),
            "entity_overlap_count": entity_overlap
        }
    
    def compute_importance_score(self, text: str, temporal_features: Dict, relational_features: Dict) -> float:
        """Compute importance score for continual learning."""
        # Importance based on temporal density, relation richness, and content quality
        temporal_score = min(temporal_features["temporal_density"] * 10, 1.0)
        relational_score = min(relational_features["num_relation_types"] / 4.0, 1.0)
        content_score = min(len(text.split()) / 50.0, 1.0)  # Longer = more important
        
        importance = (temporal_score + relational_score + content_score) / 3.0
        return max(0.0, min(1.0, importance))
    
    def prepare_training_data(
        self,
        memories: List[Tuple[str, str]],
        embeddings: np.ndarray,
        timestamps: Optional[List[float]] = None
    ) -> Dict:
        """Prepare training data for continual temporal-relational memory learning."""
        # Generate timestamps if not provided
        if timestamps is None:
            base_time = datetime.now().timestamp()
            timestamps = [base_time + i * 3600 for i in range(len(memories))]
        
        memories_with_time = [
            (mem_id, text, ts) 
            for (mem_id, text), ts in zip(memories, timestamps)
        ]
        
        training_data = {
            "samples": [],
            "temporal_pairs": [],
            "relational_pairs": [],
            "task_assignments": [],
            "stats": {
                "total": len(memories),
                "temporal_pairs": 0,
                "relational_pairs": 0,
                "important_memories": 0
            }
        }
        
        # Prepare individual memory samples
        for idx, (mem_id, text) in enumerate(memories):
            timestamp = timestamps[idx]
            
            temporal_features = self.extract_temporal_features(
                text, timestamp, memories_with_time
            )
            relational_features = self.extract_relation_features(text, memories)
            importance = self.compute_importance_score(text, temporal_features, relational_features)
            
            # Assign task ID (simplified - would use actual task detection)
            task_id = idx // 100  # Every 100 memories = new task
            
            sample = {
                "memory_id": mem_id,
                "embedding": embeddings[idx].tolist(),
                "text": text,
                "timestamp": timestamp,
                "temporal_features": temporal_features,
                "relational_features": relational_features,
                "importance": float(importance),
                "task_id": task_id,
                "memory_type": "episodic"
            }
            training_data["samples"].append(sample)
            
            if importance >= self.importance_threshold:
                training_data["stats"]["important_memories"] += 1
        
        # Create temporal relationship pairs
        for i, (mem_id1, text1, ts1) in enumerate(memories_with_time):
            for j, (mem_id2, text2, ts2) in enumerate(memories_with_time[i+1:], i+1):
                time_diff = abs(ts2 - ts1)
                if time_diff <= self.temporal_window:
                    relation = "before" if ts1 < ts2 else "after" if ts1 > ts2 else "simultaneous"
                    
                    training_data["temporal_pairs"].append({
                        "memory_id1": mem_id1,
                        "memory_id2": mem_id2,
                        "time_diff": time_diff,
                        "relation": relation,
                        "label": 1.0
                    })
                    training_data["stats"]["temporal_pairs"] += 1
        
        # Create relational pairs
        for i, (mem_id1, text1, _) in enumerate(memories_with_time):
            for j, (mem_id2, text2, _) in enumerate(memories_with_time[i+1:], i+1):
                text1_words = set(text1.lower().split())
                text2_words = set(text2.lower().split())
                overlap = len(text1_words & text2_words)
                
                if overlap > 3:
                    relation_type = "related"
                    
                    training_data["relational_pairs"].append({
                        "memory_id1": mem_id1,
                        "memory_id2": mem_id2,
                        "overlap": overlap,
                        "relation_type": relation_type,
                        "label": 1.0
                    })
                    training_data["stats"]["relational_pairs"] += 1
        
        # Create task assignments for continual learning
        for sample in training_data["samples"]:
            training_data["task_assignments"].append({
                "memory_id": sample["memory_id"],
                "task_id": sample["task_id"],
                "importance": sample["importance"],
                "should_replay": sample["importance"] >= self.importance_threshold
            })
        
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
    
    parser = argparse.ArgumentParser(description="Prepare training data for continual temporal-relational memory")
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
