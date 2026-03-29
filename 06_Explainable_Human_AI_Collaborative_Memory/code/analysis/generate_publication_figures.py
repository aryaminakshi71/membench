#!/usr/bin/env python3
"""
Generate all publication-ready figures and tables from saved experiments.
"""

import argparse
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))

from analysis.publication_analysis import PublicationAnalyzer
from analysis.experiment_manager import ExperimentManager


def main():
    parser = argparse.ArgumentParser(description='Generate publication figures and tables')
    parser.add_argument('--results', type=str, default='../results',
                       help='Results directory')
    parser.add_argument('--experiments', type=str, nargs='+', default=None,
                       help='Specific experiment IDs to analyze (default: all)')
    parser.add_argument('--all', action='store_true',
                       help='Generate all figures and tables')
    
    args = parser.parse_args()
    
    results_dir = Path(args.results)
    analyzer = PublicationAnalyzer(str(results_dir))
    
    # Get experiment IDs
    if args.experiments:
        experiment_ids = args.experiments
    else:
        manager = ExperimentManager(str(results_dir))
        experiments = manager.list_experiments()
        experiment_ids = [exp["experiment_id"] for exp in experiments if exp["status"] == "completed"]
    
    if not experiment_ids:
        print("❌ No completed experiments found!")
        return
    
    print(f"📊 Analyzing {len(experiment_ids)} experiments...")
    print(f"   Experiments: {', '.join(experiment_ids)}")
    
    if args.all or True:  # Generate all by default
        print("\n" + "=" * 80)
        print("GENERATING PUBLICATION FIGURES AND TABLES")
        print("=" * 80)
        
        # Generate all figures
        print("\n1. Retrieval Performance...")
        analyzer.plot_retrieval_performance(experiment_ids)
        
        print("\n2. Uncertainty Analysis...")
        analyzer.plot_uncertainty_analysis(experiment_ids)
        
        print("\n3. Scalability Analysis...")
        analyzer.plot_scalability_analysis(experiment_ids)
        
        print("\n4. Ablation Study...")
        analyzer.generate_ablation_study(experiment_ids)
        
        print("\n5. Comparison Table...")
        analyzer.create_comparison_table(experiment_ids)
        
        print("\n6. Full Report...")
        analyzer.generate_full_report(experiment_ids)
        
        print("\n" + "=" * 80)
        print("✅ ALL FIGURES AND TABLES GENERATED")
        print("=" * 80)
        print(f"\n📁 Results saved to:")
        print(f"   Figures: {results_dir}/figures/")
        print(f"   Tables: {results_dir}/tables/")
        print(f"   Report: {results_dir}/full_report.md")


if __name__ == "__main__":
    main()
