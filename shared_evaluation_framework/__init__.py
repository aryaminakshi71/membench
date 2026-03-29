"""
Shared evaluation framework for all memory retrieval projects.
"""

from .evaluation_metrics import (
    precision_at_k,
    recall_at_k,
    mean_reciprocal_rank,
    ndcg_at_k,
    mean_average_precision,
    evaluate_retrieval_metrics,
    evaluate_latency,
    statistical_significance_test
)

from .baseline_comparisons import (
    BaselineRetriever,
    FAISSFlatRetriever,
    FAISSIVFRetriever,
    FAISSIVFPQRetriever,
    HNSWRetriever,
    compare_baselines
)

from .ablation_studies import AblationStudy
from .scale_analysis import ScaleAnalysis
from .dataset_aware_evaluation import (
    DatasetAwareEvaluator,
    create_dataset_configurations,
    analyze_dataset_contribution
)

from .cross_validation import (
    k_fold_cross_validation,
    stratified_k_fold_cross_validation,
    time_series_cross_validation,
    bootstrap_confidence_intervals,
    format_cv_report
)

from .generalization_evaluation import (
    leave_one_dataset_out_evaluation,
    cross_dataset_generalization_analysis,
    dataset_balanced_sampling,
    stratified_cross_validation_by_dataset,
    format_generalization_report
)

from shared.statistical_analysis import (
    paired_t_test,
    independent_t_test,
    mann_whitney_u_test,
    wilcoxon_signed_rank_test,
    effect_size_cohens_d,
    multiple_comparison_correction,
    anova_test,
    power_analysis,
    compare_methods_statistically,
    format_statistical_report
)

from .error_analysis import (
    FailureCaseIdentifier,
    ErrorPatternAnalyzer,
    visualize_failure_cases,
    generate_error_analysis_report
)

from .train_test_split import (
    train_test_split_memories,
    prepare_evaluation_split,
    generate_ground_truth_without_leakage
)

__all__ = [
    # Metrics
    "precision_at_k",
    "recall_at_k",
    "mean_reciprocal_rank",
    "ndcg_at_k",
    "mean_average_precision",
    "evaluate_retrieval_metrics",
    "evaluate_latency",
    "statistical_significance_test",
    # Baselines
    "BaselineRetriever",
    "FAISSFlatRetriever",
    "FAISSIVFRetriever",
    "FAISSIVFPQRetriever",
    "HNSWRetriever",
    "compare_baselines",
    # Ablation
    "AblationStudy",
    # Scale analysis
    "ScaleAnalysis",
    # Dataset-aware evaluation
    "DatasetAwareEvaluator",
    "create_dataset_configurations",
    "analyze_dataset_contribution",
    # Cross-validation
    "k_fold_cross_validation",
    "stratified_k_fold_cross_validation",
    "time_series_cross_validation",
    "bootstrap_confidence_intervals",
    "format_cv_report",
    # Generalization
    "leave_one_dataset_out_evaluation",
    "cross_dataset_generalization_analysis",
    "dataset_balanced_sampling",
    "stratified_cross_validation_by_dataset",
    "format_generalization_report",
    # Statistical Analysis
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
    # Error Analysis
    "FailureCaseIdentifier",
    "ErrorPatternAnalyzer",
    "visualize_failure_cases",
    "generate_error_analysis_report"
]
