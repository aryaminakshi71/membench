"""
Training pipeline for importance classification model.

This module provides:
- Data preparation with importance labeling
- Contrastive learning training
- Model evaluation
- Iterative refinement with selective compression
"""

from .data_preparation import (
    ImportanceDataPreparator,
    TrainingSample,
    simulate_access_patterns
)

from .train_importance_model import (
    ImportanceTrainer,
    ImportanceDataset,
    ContrastiveLoss,
    ImportanceLoss
)

from .evaluate_model import ModelEvaluator

from .iterative_refinement import SelectiveCompressor

__all__ = [
    "ImportanceDataPreparator",
    "TrainingSample",
    "simulate_access_patterns",
    "ImportanceTrainer",
    "ImportanceDataset",
    "ContrastiveLoss",
    "ImportanceLoss",
    "ModelEvaluator",
    "SelectiveCompressor"
]
