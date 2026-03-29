"""
Publication-ready analysis and visualization for experimental results.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Set publication-quality style
try:
    plt.style.use('seaborn-v0_8-paper')
except OSError:
    try:
        plt.style.use('seaborn-paper')
    except OSError:
        plt.style.use('seaborn')
sns.set_palette("husl")


class PublicationAnalyzer:
    """Generate publication-ready analysis and figures."""
    
    def __init__(self, results_dir: str):
        self.results_dir = Path(results_dir)
        self.figures_dir = self.results_dir / "figures"
        self.figures_dir.mkdir(exist_ok=True)
        self.tables_dir = self.results_dir / "tables"
        self.tables_dir.mkdir(exist_ok=True)
    
    def load_experiment_results(self, experiment_id: str) -> Dict:
        """Load results from an experiment."""
        exp_dir = self.results_dir / experiment_id
        results = {}
        
        # Load statistics
        stats_file = exp_dir / "statistics.json"
        if stats_file.exists():
            with open(stats_file, "r") as f:
                results["statistics"] = json.load(f)
        
        # Load retrieval results
        retrieval_file = exp_dir / "retrieval_results.json"
        if retrieval_file.exists():
            with open(retrieval_file, "r") as f:
                results["retrieval"] = json.load(f)
        
        # Load metadata
        metadata_file = exp_dir / "experiment_metadata.json"
        if metadata_file.exists():
            with open(metadata_file, "r") as f:
                results["metadata"] = json.load(f)
        
        return results
    
    def plot_retrieval_performance(self, experiment_ids: List[str], save_name: str = "retrieval_performance"):
        """Plot retrieval performance comparison across experiments."""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Retrieval Performance Analysis', fontsize=16, fontweight='bold')
        
        similarities = []
        uncertainties = []
        experiment_labels = []
        
        for exp_id in experiment_ids:
            results = self.load_experiment_results(exp_id)
            if "retrieval" not in results:
                continue
            
            exp_similarities = []
            exp_uncertainties = []
            
            for query_result in results["retrieval"]:
                for result in query_result["results"]:
                    exp_similarities.append(result["similarity"])
                    exp_uncertainties.append(result["uncertainty"])
            
            similarities.append(exp_similarities)
            uncertainties.append(exp_uncertainties)
            metadata = results.get("metadata", {})
            model_config = metadata.get("model_config", {})
            label = f"{model_config.get('embedding_model', exp_id).split('/')[-1]}\n{model_config.get('uncertainty_method', 'N/A')}"
            experiment_labels.append(label)
        
        # Similarity distribution
        axes[0, 0].boxplot(similarities, labels=experiment_labels)
        axes[0, 0].set_title('Similarity Score Distribution', fontweight='bold')
        axes[0, 0].set_ylabel('Similarity Score')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Uncertainty distribution
        axes[0, 1].boxplot(uncertainties, labels=experiment_labels)
        axes[0, 1].set_title('Uncertainty Score Distribution', fontweight='bold')
        axes[0, 1].set_ylabel('Uncertainty Score')
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Similarity vs Uncertainty scatter
        for i, (sim, unc) in enumerate(zip(similarities, uncertainties)):
            axes[1, 0].scatter(unc, sim, alpha=0.5, label=experiment_labels[i], s=20)
        axes[1, 0].set_xlabel('Uncertainty')
        axes[1, 0].set_ylabel('Similarity')
        axes[1, 0].set_title('Similarity vs Uncertainty', fontweight='bold')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Top-k performance
        k_values = [1, 3, 5, 10]
        for i, exp_id in enumerate(experiment_ids):
            results = self.load_experiment_results(exp_id)
            if "retrieval" not in results:
                continue
            
            avg_similarities = []
            for k in k_values:
                k_sims = []
                for query_result in results["retrieval"]:
                    top_k = query_result["results"][:k]
                    if top_k:
                        k_sims.append(np.mean([r["similarity"] for r in top_k]))
                avg_similarities.append(np.mean(k_sims) if k_sims else 0)
            
            axes[1, 1].plot(k_values, avg_similarities, marker='o', label=experiment_labels[i], linewidth=2)
        
        axes[1, 1].set_xlabel('Top-K')
        axes[1, 1].set_ylabel('Average Similarity')
        axes[1, 1].set_title('Top-K Retrieval Performance', fontweight='bold')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.figures_dir / f"{save_name}.pdf", dpi=300, bbox_inches='tight')
        plt.savefig(self.figures_dir / f"{save_name}.png", dpi=300, bbox_inches='tight')
        print(f"✅ Saved: {save_name}.pdf and {save_name}.png")
        plt.close()
    
    def plot_uncertainty_analysis(self, experiment_ids: List[str], save_name: str = "uncertainty_analysis"):
        """Plot uncertainty quantification analysis."""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Uncertainty Quantification Analysis', fontsize=16, fontweight='bold')
        
        for exp_id in experiment_ids:
            results = self.load_experiment_results(exp_id)
            if "statistics" not in results:
                continue
            
            stats_data = results["statistics"]
            metadata = results.get("metadata", {})
            model_config = metadata.get("model_config", {})
            label = f"{model_config.get('uncertainty_method', 'N/A')}"
            
            # Load uncertainties if available
            exp_dir = self.results_dir / exp_id / "model"
            uncertainties_file = exp_dir / "uncertainties.npy"
            if uncertainties_file.exists():
                uncertainties = np.load(uncertainties_file)
                
                # Uncertainty distribution
                axes[0, 0].hist(uncertainties, bins=50, alpha=0.6, label=label, density=True)
                
                # Cumulative distribution
                sorted_unc = np.sort(uncertainties)
                axes[0, 1].plot(sorted_unc, np.arange(len(sorted_unc))/len(sorted_unc), 
                                label=label, linewidth=2)
        
        axes[0, 0].set_xlabel('Uncertainty Score')
        axes[0, 0].set_ylabel('Density')
        axes[0, 0].set_title('Uncertainty Distribution', fontweight='bold')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        axes[0, 1].set_xlabel('Uncertainty Score')
        axes[0, 1].set_ylabel('Cumulative Probability')
        axes[0, 1].set_title('Cumulative Uncertainty Distribution', fontweight='bold')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Uncertainty statistics comparison
        uncertainty_stats = []
        labels = []
        for exp_id in experiment_ids:
            results = self.load_experiment_results(exp_id)
            if "statistics" not in results:
                continue
            stats_data = results["statistics"]
            metadata = results.get("metadata", {})
            model_config = metadata.get("model_config", {})
            labels.append(model_config.get('uncertainty_method', exp_id))
            uncertainty_stats.append({
                'mean': stats_data.get('uncertainty_mean', 0),
                'std': stats_data.get('uncertainty_std', 0),
                'min': stats_data.get('uncertainty_mean', 0) - stats_data.get('uncertainty_std', 0),
                'max': stats_data.get('uncertainty_mean', 0) + stats_data.get('uncertainty_std', 0)
            })
        
        if uncertainty_stats:
            means = [s['mean'] for s in uncertainty_stats]
            stds = [s['std'] for s in uncertainty_stats]
            x_pos = np.arange(len(labels))
            axes[1, 0].bar(x_pos, means, yerr=stds, alpha=0.7, capsize=5)
            axes[1, 0].set_xticks(x_pos)
            axes[1, 0].set_xticklabels(labels, rotation=45, ha='right')
            axes[1, 0].set_ylabel('Uncertainty')
            axes[1, 0].set_title('Uncertainty Statistics Comparison', fontweight='bold')
            axes[1, 0].grid(True, alpha=0.3, axis='y')
        
        # Uncertainty calibration (if we have ground truth)
        # This would require evaluation dataset with relevance labels
        axes[1, 1].text(0.5, 0.5, 'Uncertainty Calibration\n(Requires labeled data)', 
                        ha='center', va='center', fontsize=12, 
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        axes[1, 1].set_title('Uncertainty Calibration', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(self.figures_dir / f"{save_name}.pdf", dpi=300, bbox_inches='tight')
        plt.savefig(self.figures_dir / f"{save_name}.png", dpi=300, bbox_inches='tight')
        print(f"✅ Saved: {save_name}.pdf and {save_name}.png")
        plt.close()
    
    def plot_scalability_analysis(self, experiment_ids: List[str], save_name: str = "scalability"):
        """Plot scalability analysis (retrieval time vs dataset size)."""
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle('Scalability Analysis', fontsize=16, fontweight='bold')
        
        dataset_sizes = []
        retrieval_times = []
        labels = []
        
        for exp_id in experiment_ids:
            results = self.load_experiment_results(exp_id)
            if "statistics" not in results:
                continue
            
            stats_data = results["statistics"]
            metadata = results.get("metadata", {})
            model_config = metadata.get("model_config", {})
            label = f"{model_config.get('embedding_model', exp_id).split('/')[-1]}"
            
            n_memories = stats_data.get("n_memories", 0)
            dataset_sizes.append(n_memories)
            labels.append(label)
            
            # Estimate retrieval time (would need actual timing data)
            # For now, use theoretical O(log n)
            theoretical_time = np.log2(n_memories) * 10  # ms
            retrieval_times.append(theoretical_time)
        
        # Dataset size vs retrieval time
        axes[0].scatter(dataset_sizes, retrieval_times, s=100, alpha=0.7)
        for i, label in enumerate(labels):
            axes[0].annotate(label, (dataset_sizes[i], retrieval_times[i]), 
                           fontsize=8, alpha=0.7)
        
        # Fit logarithmic curve
        if len(dataset_sizes) > 1:
            log_sizes = np.log2(np.array(dataset_sizes))
            coeffs = np.polyfit(log_sizes, retrieval_times, 1)
            fit_line = np.poly1d(coeffs)
            x_fit = np.linspace(min(dataset_sizes), max(dataset_sizes), 100)
            y_fit = fit_line(np.log2(x_fit))
            axes[0].plot(x_fit, y_fit, 'r--', alpha=0.5, label=f'O(log n) fit')
        
        axes[0].set_xlabel('Dataset Size (number of memories)')
        axes[0].set_ylabel('Retrieval Time (ms, estimated)')
        axes[0].set_title('Retrieval Time vs Dataset Size', fontweight='bold')
        axes[0].set_xscale('log')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Memory usage
        memory_usage = []
        for exp_id in experiment_ids:
            results = self.load_experiment_results(exp_id)
            if "statistics" not in results:
                continue
            stats_data = results["statistics"]
            n_memories = stats_data.get("n_memories", 0)
            embedding_dim = stats_data.get("embedding_dim", 768)
            # Estimate: embeddings + indices + overhead
            estimated_mb = (n_memories * embedding_dim * 4) / (1024 * 1024)  # float32
            memory_usage.append(estimated_mb)
        
        axes[1].bar(range(len(labels)), memory_usage, alpha=0.7)
        axes[1].set_xticks(range(len(labels)))
        axes[1].set_xticklabels(labels, rotation=45, ha='right')
        axes[1].set_ylabel('Estimated Memory Usage (MB)')
        axes[1].set_title('Memory Usage by Configuration', fontweight='bold')
        axes[1].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(self.figures_dir / f"{save_name}.pdf", dpi=300, bbox_inches='tight')
        plt.savefig(self.figures_dir / f"{save_name}.png", dpi=300, bbox_inches='tight')
        print(f"✅ Saved: {save_name}.pdf and {save_name}.png")
        plt.close()
    
    def create_comparison_table(self, experiment_ids: List[str], save_name: str = "comparison_table"):
        """Create comparison table for publication."""
        rows = []
        
        for exp_id in experiment_ids:
            results = self.load_experiment_results(exp_id)
            if "statistics" not in results or "metadata" not in results:
                continue
            
            stats_data = results["statistics"]
            metadata = results["metadata"]
            model_config = metadata.get("model_config", {})
            
            # Calculate average retrieval metrics
            avg_similarity = 0
            avg_uncertainty = 0
            if "retrieval" in results:
                all_sims = []
                all_uncs = []
                for query_result in results["retrieval"]:
                    for result in query_result["results"]:
                        all_sims.append(result["similarity"])
                        all_uncs.append(result["uncertainty"])
                avg_similarity = np.mean(all_sims) if all_sims else 0
                avg_uncertainty = np.mean(all_uncs) if all_uncs else 0
            
            row = {
                "Experiment": metadata.get("experiment_mode", exp_id),
                "Embedding Model": model_config.get("embedding_model", "N/A").split("/")[-1],
                "Uncertainty Method": model_config.get("uncertainty_method", "N/A"),
                "Pyramid Levels": model_config.get("n_pyramid_levels", "N/A"),
                "LSH": "Yes" if model_config.get("use_lsh", False) else "No",
                "Bloom Filter": "Yes" if model_config.get("use_bloom", False) else "No",
                "N Memories": stats_data.get("n_memories", 0),
                "Avg Similarity": f"{avg_similarity:.4f}",
                "Avg Uncertainty": f"{avg_uncertainty:.4f}",
                "Uncertainty Mean": f"{stats_data.get('uncertainty_mean', 0):.4f}",
                "Uncertainty Std": f"{stats_data.get('uncertainty_std', 0):.4f}",
            }
            rows.append(row)
        
        df = pd.DataFrame(rows)
        
        # Save as CSV
        csv_path = self.tables_dir / f"{save_name}.csv"
        df.to_csv(csv_path, index=False)
        
        # Save as LaTeX table
        latex_path = self.tables_dir / f"{save_name}.tex"
        with open(latex_path, "w") as f:
            f.write(df.to_latex(index=False, float_format="%.4f"))
        
        # Save as formatted text
        txt_path = self.tables_dir / f"{save_name}.txt"
        with open(txt_path, "w") as f:
            f.write(df.to_string(index=False))
        
        print(f"✅ Saved comparison table:")
        print(f"   CSV: {csv_path}")
        print(f"   LaTeX: {latex_path}")
        print(f"   Text: {txt_path}")
        
        return df
    
    def generate_ablation_study(self, experiment_ids: List[str], save_name: str = "ablation_study"):
        """Generate ablation study analysis."""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.suptitle('Ablation Study', fontsize=16, fontweight='bold')
        
        # Organize experiments by component
        baseline_sims = []
        with_uncertainty_sims = []
        with_hierarchical_sims = []
        with_lsh_sims = []
        full_sims = []
        
        for exp_id in experiment_ids:
            results = self.load_experiment_results(exp_id)
            if "retrieval" not in results:
                continue
            
            metadata = results.get("metadata", {})
            model_config = metadata.get("model_config", {})
            
            # Calculate average similarity
            all_sims = []
            for query_result in results["retrieval"]:
                for result in query_result["results"]:
                    all_sims.append(result["similarity"])
            avg_sim = np.mean(all_sims) if all_sims else 0
            
            # Categorize
            has_uncertainty = model_config.get("uncertainty_method", "") != ""
            has_hierarchical = model_config.get("n_pyramid_levels", 0) > 1
            has_lsh = model_config.get("use_lsh", False)
            has_bloom = model_config.get("use_bloom", False)
            
            if not has_uncertainty and not has_hierarchical:
                baseline_sims.append(avg_sim)
            elif has_uncertainty and not has_hierarchical:
                with_uncertainty_sims.append(avg_sim)
            elif has_hierarchical and not has_uncertainty:
                with_hierarchical_sims.append(avg_sim)
            elif has_lsh:
                with_lsh_sims.append(avg_sim)
            elif has_uncertainty and has_hierarchical:
                full_sims.append(avg_sim)
        
        # Plot component contributions
        components = ["Baseline", "+Uncertainty", "+Hierarchical", "+LSH", "Full Model"]
        means = [
            np.mean(baseline_sims) if baseline_sims else 0,
            np.mean(with_uncertainty_sims) if with_uncertainty_sims else 0,
            np.mean(with_hierarchical_sims) if with_hierarchical_sims else 0,
            np.mean(with_lsh_sims) if with_lsh_sims else 0,
            np.mean(full_sims) if full_sims else 0
        ]
        stds = [
            np.std(baseline_sims) if baseline_sims else 0,
            np.std(with_uncertainty_sims) if with_uncertainty_sims else 0,
            np.std(with_hierarchical_sims) if with_hierarchical_sims else 0,
            np.std(with_lsh_sims) if with_lsh_sims else 0,
            np.std(full_sims) if full_sims else 0
        ]
        
        x_pos = np.arange(len(components))
        axes[0].bar(x_pos, means, yerr=stds, alpha=0.7, capsize=5)
        axes[0].set_xticks(x_pos)
        axes[0].set_xticklabels(components, rotation=45, ha='right')
        axes[0].set_ylabel('Average Similarity')
        axes[0].set_title('Component Contribution', fontweight='bold')
        axes[0].grid(True, alpha=0.3, axis='y')
        
        # Improvement over baseline
        if baseline_sims:
            baseline_mean = np.mean(baseline_sims)
            improvements = [(m - baseline_mean) / baseline_mean * 100 for m in means]
            axes[1].bar(x_pos, improvements, alpha=0.7, color='green')
            axes[1].set_xticks(x_pos)
            axes[1].set_xticklabels(components, rotation=45, ha='right')
            axes[1].set_ylabel('Improvement (%)')
            axes[1].set_title('Improvement Over Baseline', fontweight='bold')
            axes[1].axhline(y=0, color='r', linestyle='--', alpha=0.5)
            axes[1].grid(True, alpha=0.3, axis='y')
        
        # Statistical significance (if we have multiple runs)
        # This would require multiple runs per configuration
        axes[2].text(0.5, 0.5, 'Statistical Significance\n(Requires multiple runs)', 
                    ha='center', va='center', fontsize=12,
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        axes[2].set_title('Statistical Significance', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(self.figures_dir / f"{save_name}.pdf", dpi=300, bbox_inches='tight')
        plt.savefig(self.figures_dir / f"{save_name}.png", dpi=300, bbox_inches='tight')
        print(f"✅ Saved: {save_name}.pdf and {save_name}.png")
        plt.close()
    
    def generate_full_report(self, experiment_ids: List[str], save_name: str = "full_report"):
        """Generate comprehensive publication report."""
        report_path = self.results_dir / f"{save_name}.md"
        
        with open(report_path, "w") as f:
            f.write("# Experimental Results Report\n\n")
            f.write(f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write("## Summary\n\n")
            f.write(f"Total experiments analyzed: {len(experiment_ids)}\n\n")
            
            f.write("## Experiments\n\n")
            for exp_id in experiment_ids:
                results = self.load_experiment_results(exp_id)
                if "metadata" not in results:
                    continue
                metadata = results["metadata"]
                f.write(f"### {metadata.get('experiment_mode', exp_id)}\n\n")
                f.write(f"- **Experiment ID**: {exp_id}\n")
                f.write(f"- **Timestamp**: {metadata.get('timestamp', 'N/A')}\n")
                model_config = metadata.get("model_config", {})
                f.write(f"- **Embedding Model**: {model_config.get('embedding_model', 'N/A')}\n")
                f.write(f"- **Uncertainty Method**: {model_config.get('uncertainty_method', 'N/A')}\n")
                f.write(f"- **Pyramid Levels**: {model_config.get('n_pyramid_levels', 'N/A')}\n\n")
            
            f.write("## Figures\n\n")
            f.write("All figures are saved in the `figures/` directory:\n\n")
            f.write("- `retrieval_performance.pdf/png`: Retrieval performance comparison\n")
            f.write("- `uncertainty_analysis.pdf/png`: Uncertainty quantification analysis\n")
            f.write("- `scalability.pdf/png`: Scalability analysis\n")
            f.write("- `ablation_study.pdf/png`: Ablation study results\n\n")
            
            f.write("## Tables\n\n")
            f.write("All tables are saved in the `tables/` directory:\n\n")
            f.write("- `comparison_table.csv/tex/txt`: Comprehensive comparison table\n\n")
        
        print(f"✅ Generated full report: {report_path}")
        return report_path
