"""
Step 1: Data Preparation for Explainable Human-AI Collaborative Memory
Creates training data with explanations, CoT reasoning traces, and human feedback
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
    """Prepares training data for explainable human-AI collaborative memory learning."""
    
    def __init__(self, config: dict):
        self.config = config
        self.max_cot_steps = config.get("cot", {}).get("max_reasoning_steps", 5)
        self.feedback_threshold = config.get("collaboration", {}).get("feedback_threshold", 0.7)
    
    def generate_explanation(self, text: str, query: Optional[str] = None) -> str:
        """Generate explanation for why memory is relevant."""
        # Simple heuristic-based explanation (would use actual explanation model)
        if query:
            return f"Memory is relevant to query '{query}' based on semantic similarity"
        return f"Memory contains information about: {text[:50]}..."
    
    def generate_cot_steps(self, text: str, query: Optional[str] = None) -> List[Dict]:
        """Generate chain of thought reasoning steps."""
        steps = []
        
        # Step 1: Understand query
        steps.append({
            "step_id": 1,
            "reasoning": f"Query asks about: {query if query else 'general information'}",
            "memory_ids": [],
            "explanation": "Initial query understanding",
            "confidence": 0.8
        })
        
        # Step 2: Identify relevant concepts
        key_words = text.split()[:5]
        steps.append({
            "step_id": 2,
            "reasoning": f"Memory contains concepts: {', '.join(key_words)}",
            "memory_ids": [],
            "explanation": "Concept extraction from memory",
            "confidence": 0.7
        })
        
        # Step 3: Match to query
        if query:
            steps.append({
                "step_id": 3,
                "reasoning": f"Concepts match query requirements",
                "memory_ids": [],
                "explanation": "Semantic matching",
                "confidence": 0.9
            })
        
        return steps
    
    def extract_collaboration_features(self, text: str) -> Dict:
        """Extract features for human-AI collaboration."""
        # Features that indicate need for human input
        has_uncertainty = any(word in text.lower() for word in ["maybe", "perhaps", "uncertain", "unclear"])
        has_question = "?" in text
        has_opinion = any(word in text.lower() for word in ["think", "believe", "opinion", "view"])
        
        collaboration_score = (
            (1.0 if has_uncertainty else 0.0) * 0.3 +
            (1.0 if has_question else 0.0) * 0.3 +
            (1.0 if has_opinion else 0.0) * 0.4
        )
        
        return {
            "has_uncertainty": int(has_uncertainty),
            "has_question": int(has_question),
            "has_opinion": int(has_opinion),
            "collaboration_score": float(collaboration_score),
            "needs_human_feedback": int(collaboration_score > self.feedback_threshold)
        }
    
    def prepare_training_data(
        self,
        memories: List[Tuple[str, str]],
        embeddings: np.ndarray,
        queries: Optional[List[str]] = None
    ) -> Dict:
        """Prepare training data for explainable human-AI collaborative memory."""
        if queries is None:
            queries = ["What is this about?"] * len(memories)
        
        training_data = {
            "samples": [],
            "explanation_pairs": [],
            "cot_traces": [],
            "collaboration_pairs": [],
            "stats": {
                "total": len(memories),
                "with_explanations": 0,
                "with_cot": 0,
                "needs_collaboration": 0
            }
        }
        
        for idx, (mem_id, text) in enumerate(memories):
            embedding = embeddings[idx]
            query = queries[idx % len(queries)]
            
            # Generate explanation
            explanation = self.generate_explanation(text, query)
            
            # Generate CoT steps
            cot_steps = self.generate_cot_steps(text, query)
            
            # Extract collaboration features
            collaboration_features = self.extract_collaboration_features(text)
            
            sample = {
                "memory_id": mem_id,
                "embedding": embedding.tolist(),
                "text": text,
                "explanation": explanation,
                "cot_steps": cot_steps,
                "collaboration_features": collaboration_features,
                "source": "ai",  # Would be determined by actual source
                "relevance_score": 0.8  # Would be computed
            }
            training_data["samples"].append(sample)
            
            if explanation:
                training_data["stats"]["with_explanations"] += 1
            if cot_steps:
                training_data["stats"]["with_cot"] += 1
            if collaboration_features["needs_human_feedback"]:
                training_data["stats"]["needs_collaboration"] += 1
            
            # Create explanation pair
            training_data["explanation_pairs"].append({
                "memory_id": mem_id,
                "text": text,
                "explanation": explanation,
                "relevance_score": sample["relevance_score"],
                "label": 1.0
            })
            
            # Create CoT trace
            training_data["cot_traces"].append({
                "memory_id": mem_id,
                "query": query,
                "steps": cot_steps,
                "final_confidence": cot_steps[-1]["confidence"] if cot_steps else 0.0
            })
            
            # Create collaboration pair
            if collaboration_features["needs_human_feedback"]:
                training_data["collaboration_pairs"].append({
                    "memory_id": mem_id,
                    "text": text,
                    "collaboration_score": collaboration_features["collaboration_score"],
                    "human_feedback_needed": True,
                    "label": 1.0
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
    
    parser = argparse.ArgumentParser(description="Prepare training data for explainable human-AI collaborative memory")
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
