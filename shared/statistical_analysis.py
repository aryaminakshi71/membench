"""
Statistical analysis framework for medical imaging experiments.
Provides statistical significance testing, effect sizes, and multiple comparison correction.
"""

import numpy as np
from typing import List, Dict, Any
from scipy import stats
from scipy.stats import ttest_rel, ttest_ind, mannwhitneyu, wilcoxon
import warnings
warnings.filterwarnings('ignore')


def paired_t_test(
    group1: np.ndarray,
    group2: np.ndarray,
    alpha: float = 0.05
) -> Dict[str, Any]:
    """
    Paired t-test for comparing two groups (e.g., before/after, method1/method2).
    
    Args:
        group1: First group of measurements
        group2: Second group of measurements (paired with group1)
        alpha: Significance level
    
    Returns:
        Dictionary with test results
    """
    if len(group1) != len(group2):
        raise ValueError("Groups must have same length for paired test")
    
    statistic, p_value = ttest_rel(group1, group2)
    
    # Effect size (Cohen's d for paired samples)
    differences = group1 - group2
    d = np.mean(differences) / (np.std(differences, ddof=1) + 1e-10)
    
    return {
        "test": "paired_t_test",
        "statistic": float(statistic),
        "p_value": float(p_value),
        "significant": p_value < alpha,
        "alpha": alpha,
        "effect_size_cohens_d": float(d),
        "mean_diff": float(np.mean(differences)),
        "std_diff": float(np.std(differences, ddof=1)),
        "group1_mean": float(np.mean(group1)),
        "group2_mean": float(np.mean(group2))
    }


def independent_t_test(
    group1: np.ndarray,
    group2: np.ndarray,
    alpha: float = 0.05,
    equal_var: bool = False
) -> Dict[str, Any]:
    """
    Independent t-test for comparing two unpaired groups.
    
    Args:
        group1: First group
        group2: Second group
        alpha: Significance level
        equal_var: Whether to assume equal variances
    
    Returns:
        Dictionary with test results
    """
    statistic, p_value = ttest_ind(group1, group2, equal_var=equal_var)
    
    # Effect size (Cohen's d for independent samples)
    pooled_std = np.sqrt(
        ((len(group1) - 1) * np.var(group1, ddof=1) + 
         (len(group2) - 1) * np.var(group2, ddof=1)) / 
        (len(group1) + len(group2) - 2)
    )
    d = (np.mean(group1) - np.mean(group2)) / (pooled_std + 1e-10)
    
    return {
        "test": "independent_t_test",
        "statistic": float(statistic),
        "p_value": float(p_value),
        "significant": p_value < alpha,
        "alpha": alpha,
        "effect_size_cohens_d": float(d),
        "group1_mean": float(np.mean(group1)),
        "group1_std": float(np.std(group1, ddof=1)),
        "group2_mean": float(np.mean(group2)),
        "group2_std": float(np.std(group2, ddof=1))
    }


def mann_whitney_u_test(
    group1: np.ndarray,
    group2: np.ndarray,
    alpha: float = 0.05,
    alternative: str = 'two-sided'
) -> Dict[str, Any]:
    """
    Mann-Whitney U test (non-parametric alternative to independent t-test).
    
    Args:
        group1: First group
        group2: Second group
        alpha: Significance level
        alternative: 'two-sided', 'less', or 'greater'
    
    Returns:
        Dictionary with test results
    """
    statistic, p_value = mannwhitneyu(group1, group2, alternative=alternative)
    
    # Effect size (rank-biserial correlation)
    n1, n2 = len(group1), len(group2)
    r = 1 - (2 * statistic) / (n1 * n2)
    
    return {
        "test": "mann_whitney_u",
        "statistic": float(statistic),
        "p_value": float(p_value),
        "significant": p_value < alpha,
        "alpha": alpha,
        "effect_size_r": float(r),
        "group1_median": float(np.median(group1)),
        "group2_median": float(np.median(group2))
    }


def wilcoxon_signed_rank_test(
    group1: np.ndarray,
    group2: np.ndarray,
    alpha: float = 0.05,
    alternative: str = 'two-sided'
) -> Dict[str, Any]:
    """
    Wilcoxon signed-rank test (non-parametric alternative to paired t-test).
    
    Args:
        group1: First group
        group2: Second group (paired)
        alpha: Significance level
        alternative: 'two-sided', 'less', or 'greater'
    
    Returns:
        Dictionary with test results
    """
    if len(group1) != len(group2):
        raise ValueError("Groups must have same length for paired test")
    
    statistic, p_value = wilcoxon(group1, group2, alternative=alternative)
    
    # Effect size (rank-biserial correlation)
    n = len(group1)
    r = 1 - (2 * abs(statistic)) / (n * (n + 1))
    
    return {
        "test": "wilcoxon_signed_rank",
        "statistic": float(statistic),
        "p_value": float(p_value),
        "significant": p_value < alpha,
        "alpha": alpha,
        "effect_size_r": float(r),
        "median_diff": float(np.median(group1 - group2))
    }


def effect_size_cohens_d(
    group1: np.ndarray,
    group2: np.ndarray,
    paired: bool = False
) -> float:
    """
    Calculate Cohen's d effect size.
    
    Args:
        group1: First group
        group2: Second group
        paired: Whether groups are paired
    
    Returns:
        Cohen's d (small: 0.2, medium: 0.5, large: 0.8)
    """
    if paired:
        differences = group1 - group2
        d = np.mean(differences) / (np.std(differences, ddof=1) + 1e-10)
    else:
        pooled_std = np.sqrt(
            ((len(group1) - 1) * np.var(group1, ddof=1) + 
             (len(group2) - 1) * np.var(group2, ddof=1)) / 
            (len(group1) + len(group2) - 2)
        )
        d = (np.mean(group1) - np.mean(group2)) / (pooled_std + 1e-10)
    
    return float(d)


def multiple_comparison_correction(
    p_values: List[float],
    method: str = 'bonferroni',
    alpha: float = 0.05
) -> Dict[str, Any]:
    """
    Apply multiple comparison correction to p-values.
    
    Args:
        p_values: List of p-values
        method: 'bonferroni', 'fdr_bh' (Benjamini-Hochberg), 'holm'
        alpha: Significance level
    
    Returns:
        Dictionary with corrected p-values and significance
    """
    from statsmodels.stats.multitest import multipletests
    
    p_array = np.array(p_values)
    
    if method == 'bonferroni':
        corrected = multipletests(p_array, alpha=alpha, method='bonferroni')
    elif method == 'fdr_bh':
        corrected = multipletests(p_array, alpha=alpha, method='fdr_bh')
    elif method == 'holm':
        corrected = multipletests(p_array, alpha=alpha, method='holm')
    else:
        raise ValueError(f"Unknown method: {method}")
    
    return {
        "method": method,
        "original_p_values": p_values,
        "corrected_p_values": corrected[1].tolist(),
        "significant": corrected[0].tolist(),
        "alpha": alpha,
        "n_comparisons": len(p_values)
    }


def anova_test(
    groups: List[np.ndarray],
    alpha: float = 0.05
) -> Dict[str, Any]:
    """
    One-way ANOVA test for comparing multiple groups.
    
    Args:
        groups: List of groups to compare
        alpha: Significance level
    
    Returns:
        Dictionary with ANOVA results
    """
    statistic, p_value = stats.f_oneway(*groups)
    
    # Effect size (eta-squared)
    all_data = np.concatenate(groups)
    grand_mean = np.mean(all_data)
    
    ss_between = sum(len(g) * (np.mean(g) - grand_mean)**2 for g in groups)
    ss_total = np.sum((all_data - grand_mean)**2)
    eta_squared = ss_between / (ss_total + 1e-10)
    
    return {
        "test": "one_way_anova",
        "statistic": float(statistic),
        "p_value": float(p_value),
        "significant": p_value < alpha,
        "alpha": alpha,
        "effect_size_eta_squared": float(eta_squared),
        "n_groups": len(groups),
        "group_means": [float(np.mean(g)) for g in groups]
    }


def power_analysis(
    effect_size: float,
    sample_size: int,
    alpha: float = 0.05,
    test_type: str = 'two_sample'
) -> Dict[str, Any]:
    """
    Calculate statistical power for a given effect size and sample size.
    
    Args:
        effect_size: Cohen's d effect size
        sample_size: Sample size per group
        alpha: Significance level
        test_type: 'two_sample' or 'paired'
    
    Returns:
        Dictionary with power analysis results
    """
    from statsmodels.stats.power import TTestPower
    
    power_analysis = TTestPower()
    
    if test_type == 'two_sample':
        power = power_analysis.power(effect_size, sample_size, alpha, nobs2=sample_size)
    else:  # paired
        power = power_analysis.power(effect_size, sample_size, alpha, ratio=1.0)
    
    return {
        "effect_size": effect_size,
        "sample_size_per_group": sample_size,
        "alpha": alpha,
        "power": float(power),
        "adequate_power": power >= 0.80,  # Standard threshold
        "test_type": test_type
    }


def compare_methods_statistically(
    results_dict: Dict[str, List[float]],
    baseline_method: str,
    alpha: float = 0.05,
    correction_method: str = 'bonferroni'
) -> Dict[str, Any]:
    """
    Compare multiple methods against a baseline with statistical testing.
    
    Args:
        results_dict: Dictionary mapping method names to result lists
        baseline_method: Name of baseline method
        alpha: Significance level
        correction_method: Multiple comparison correction method
    
    Returns:
        Dictionary with comparison results
    """
    if baseline_method not in results_dict:
        raise ValueError(f"Baseline method '{baseline_method}' not found")
    
    baseline_results = np.array(results_dict[baseline_method])
    comparisons = {}
    p_values = []
    
    for method, results in results_dict.items():
        if method == baseline_method:
            continue
        
        method_results = np.array(results)
        
        # Use paired test if same length, independent otherwise
        if len(baseline_results) == len(method_results):
            test_result = paired_t_test(baseline_results, method_results, alpha)
        else:
            test_result = independent_t_test(baseline_results, method_results, alpha)
        
        comparisons[method] = test_result
        p_values.append(test_result['p_value'])
    
    # Apply multiple comparison correction
    if len(p_values) > 1:
        correction = multiple_comparison_correction(p_values, correction_method, alpha)
        for i, method in enumerate(comparisons.keys()):
            comparisons[method]['corrected_p_value'] = correction['corrected_p_values'][i]
            comparisons[method]['corrected_significant'] = correction['significant'][i]
    
    return {
        "baseline": baseline_method,
        "comparisons": comparisons,
        "correction_method": correction_method,
        "alpha": alpha
    }


def format_statistical_report(
    test_results: Dict[str, Any],
    metric_name: str = "Metric"
) -> str:
    """
    Format statistical test results as a publication-ready report.
    
    Args:
        test_results: Results from statistical test
        metric_name: Name of the metric being tested
    
    Returns:
        Formatted report string
    """
    report = []
    report.append(f"Statistical Test: {test_results.get('test', 'unknown')}")
    report.append(f"Metric: {metric_name}")
    
    if 'group1_mean' in test_results:
        report.append(f"Group 1: {test_results['group1_mean']:.4f} ± {test_results.get('group1_std', 0):.4f}")
    if 'group2_mean' in test_results:
        report.append(f"Group 2: {test_results['group2_mean']:.4f} ± {test_results.get('group2_std', 0):.4f}")
    
    report.append(f"Test Statistic: {test_results['statistic']:.4f}")
    report.append(f"p-value: {test_results['p_value']:.6f}")
    
    if 'corrected_p_value' in test_results:
        report.append(f"Corrected p-value ({test_results.get('correction_method', 'unknown')}): "
                     f"{test_results['corrected_p_value']:.6f}")
    
    significance = test_results.get('corrected_significant', test_results.get('significant', False))
    report.append(f"Significant (α={test_results.get('alpha', 0.05)}): {'Yes' if significance else 'No'}")
    
    if 'effect_size_cohens_d' in test_results:
        d = test_results['effect_size_cohens_d']
        effect_size = "large" if abs(d) >= 0.8 else "medium" if abs(d) >= 0.5 else "small"
        report.append(f"Effect Size (Cohen's d): {d:.4f} ({effect_size})")
    
    return "\n".join(report)
