"""
Analysis package for experiment management and publication-ready figures.
"""

from .experiment_manager import ExperimentManager, create_experiment_from_config
from .publication_analysis import PublicationAnalyzer

__all__ = [
    "ExperimentManager",
    "create_experiment_from_config",
    "PublicationAnalyzer"
]
