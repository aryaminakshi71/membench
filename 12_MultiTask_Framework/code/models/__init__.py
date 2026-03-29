"""Models package"""
from .unified_multitask import (
    UnifiedMultiTaskModel,
    SharedEncoder,
    VisionLanguageModule,
    CausalModule,
    ContinualLearningModule,
    MAML,
    ActiveLearningStrategy,
    MultiTaskHead,
    TemporalModule,
    EWC,
    create_multitask_model
)

__all__ = [
    'UnifiedMultiTaskModel',
    'SharedEncoder',
    'VisionLanguageModule',
    'CausalModule',
    'ContinualLearningModule',
    'MAML',
    'ActiveLearningStrategy',
    'MultiTaskHead',
    'TemporalModule',
    'EWC',
    'create_multitask_model'
]
