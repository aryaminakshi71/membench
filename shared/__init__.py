"""
Unified Shared Framework for All Medical Papers (08-12)
Provides data loading, cross-validation, evaluation utilities, and statistical analysis.
"""

# Data loading
from .data_loader import UnifiedDataLoader, get_train_transforms, get_test_transforms

# Bloom filter (single canonical copy)
from .bloom_filter import BloomFilter

# Cross-validation
from .cross_validation import (
    k_fold_cross_validation_medical,
    stratified_k_fold_cross_validation_medical,
    leave_one_out_cross_validation_medical,
    bootstrap_confidence_intervals_medical,
    CrossValidator,
)

# Statistical analysis
from .statistical_analysis import (
    paired_t_test,
    independent_t_test,
    mann_whitney_u_test,
    wilcoxon_signed_rank_test,
    effect_size_cohens_d,
    multiple_comparison_correction,
    anova_test,
    power_analysis,
    compare_methods_statistically,
    format_statistical_report,
)

# Evaluation utilities
from .evaluation_utils import (
    compute_all_metrics,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_precision_recall_curve,
    generate_latex_table,
    save_evaluation_report,
)

__all__ = [
    # Data loading
    "UnifiedDataLoader",
    "get_train_transforms",
    "get_test_transforms",
    # Bloom filter
    "BloomFilter",
    # Cross-validation
    "k_fold_cross_validation_medical",
    "stratified_k_fold_cross_validation_medical",
    "leave_one_out_cross_validation_medical",
    "bootstrap_confidence_intervals_medical",
    "CrossValidator",
    # Statistical analysis
    "paired_t_test",
    "independent_t_test",
    "mann_whitney_u_test",
    "wilcoxon_signed_rank_test",
    "effect_size_cohens_d",
    "multiple_comparison_correction",
    "anova_test",
    "power_analysis",
    "compare_methods_statistically",
    "format_statistical_report",
    # Evaluation utilities
    "compute_all_metrics",
    "plot_confusion_matrix",
    "plot_roc_curve",
    "plot_precision_recall_curve",
    "generate_latex_table",
    "save_evaluation_report",
]
