#!/usr/bin/env python3
"""
Comprehensive Experiment Manager with Incremental Resume, 
Parallel Execution, and Dataset Management

Features:
- Incremental resume: skip completed experiments
- Sequential dataset processing (all experiments for one dataset before next)
- Parallel paper execution
- Dataset validation and auto-download
- Garbage collection
- Status tracking
"""

import json
import subprocess
import shutil
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed

# Auto-detect project directory
if __file__.startswith("/mmfs1"):
    PROJECT_DIR = Path("/mmfs1/scratch/minakshi.arya/LLMResearch")
else:
    PROJECT_DIR = Path(__file__).parent.absolute()
DATASETS = ["cnmc", "blood_cancer", "bmc", "all_idb", "idb", "aml", "multi_cancer", "blood_cell_all"]
PAPERS = [
    "08_Foundation_Model",
    "09_Interpretable_Graphs",
    "10_Generative_Augmentation",
    "11_Clinical_Deployment",
    "12_MultiTask_Framework",
]

STAGES = ["baseline", "ablation", "visualization", "evaluation"]
MIN_DATASET_SIZES = {
    "cnmc": 100,
    "blood_cancer": 100,
    "bmc": 100,
    "all_idb": 50,
    "idb": 50,
    "aml": 100,
    "multi_cancer": 100,
    "blood_cell_all": 100
}

# Auto-detect shared paths
_LLM_RESEARCH = Path("/mmfs1/scratch/minakshi.arya/LLMResearch")
_SCRATCH_BASE = Path("/mmfs1/scratch/minakshi.arya")

SHARED_DATASET_PATHS = [
    str(_LLM_RESEARCH / "dataset"),
    str(_SCRATCH_BASE / "shared/dataset"),
    "/mmfs1/shared/dataset",
    "/shared/dataset",
]

SHARED_VENV_PATHS = [
    "/mmfs1/home/aryaminakshi/venv",
    str(_LLM_RESEARCH / "venv"),
    str(_SCRATCH_BASE / "shared/venv"),
    "/mmfs1/shared/venv",
    "/shared/venv",
]

SHARED_PROJECT_PATHS = [
    str(_LLM_RESEARCH),
    str(_SCRATCH_BASE / "shared"),
]

class ExperimentManager:
    def __init__(self, parallel_papers: int = 5):
        self.parallel_papers = parallel_papers
        self.status_file = PROJECT_DIR / ".experiment_status.json"
        self.status = self.load_status()
        self.start_time = datetime.now()
        
    def load_status(self) -> Dict:
        """Load experiment status from file"""
        if self.status_file.exists():
            with open(self.status_file) as f:
                return json.load(f)
        return {
            "completed": [],
            "failed": [],
            "in_progress": {},
            "skipped": [],
            "last_updated": None
        }
    
    def save_status(self):
        """Save experiment status to file"""
        self.status["last_updated"] = datetime.now().isoformat()
        with open(self.status_file, 'w') as f:
            json.dump(self.status, f, indent=2)
    
    def is_completed(self, paper: str, dataset: str, stage: str = None) -> bool:
        """Check if an experiment is completed"""
        key = f"{paper}/{dataset}"
        if stage:
            return key in self.status.get("completed", []) and stage in self.status.get("completed_stages", {}).get(key, [])
        return key in self.status.get("completed", [])
    
    def mark_completed(self, paper: str, dataset: str, stage: str = None):
        """Mark an experiment as completed"""
        key = f"{paper}/{dataset}"
        if key not in self.status["completed"]:
            self.status["completed"].append(key)
        
        if "completed_stages" not in self.status:
            self.status["completed_stages"] = {}
        if key not in self.status["completed_stages"]:
            self.status["completed_stages"][key] = []
        if stage and stage not in self.status["completed_stages"][key]:
            self.status["completed_stages"][key].append(stage)
        self.save_status()
    
    def mark_failed(self, paper: str, dataset: str, error: str):
        """Mark an experiment as failed"""
        key = f"{paper}/{dataset}"
        if key not in self.status["failed"]:
            self.status["failed"].append(key)
        self.status["in_progress"].pop(key, None)
        self.save_status()
    
    def is_stage_completed(self, paper: str, dataset: str, stage: str) -> bool:
        """Check if a specific stage is completed"""
        key = f"{paper}/{dataset}"
        return self.status.get("completed_stages", {}).get(key, []).count(stage) > 0
    
    def find_shared_dataset(self, dataset_name: str) -> Optional[Path]:
        """Find dataset in shared folders"""
        from shared.data_loader import DATASET_CONFIGS
        
        if dataset_name not in DATASET_CONFIGS:
            return None
            
        config = DATASET_CONFIGS[dataset_name]
        relative_path = config['path']
        
        for shared_path in SHARED_DATASET_PATHS:
            full_path = Path(shared_path) / relative_path
            if full_path.exists() and any(full_path.iterdir()):
                return full_path
            nested_path = Path(shared_path) / relative_path.split('/')[0]
            if nested_path.exists() and any(nested_path.iterdir()):
                return nested_path
        
        return None
    
    def find_shared_venv(self) -> Optional[Path]:
        """Find shared venv"""
        for venv_path in SHARED_VENV_PATHS:
            v = Path(venv_path)
            if v.exists() and (v / "bin" / "python").exists():
                return v
        return None
    
    def find_shared_checkpoints(self) -> Optional[Path]:
        """Find shared checkpoints"""
        for proj_path in SHARED_PROJECT_PATHS:
            p = Path(proj_path) / "08_Foundation_Model" / "checkpoints"
            if p.exists():
                return p
        return None
    
    def validate_dataset(self, dataset_name: str) -> bool:
        """Check if dataset exists and has sufficient samples"""
        from shared.data_loader import UnifiedDataLoader
        
        try:
            UnifiedDataLoader(base_path=str(PROJECT_DIR))
            path = PROJECT_DIR / "dataset" / dataset_name
            
            if not path.exists():
                shared_path = self.find_shared_dataset(dataset_name)
                if shared_path:
                    print(f"  📁 Found {dataset_name} in shared folder: {shared_path}")
                    return True
                print(f"  ⚠️ Dataset {dataset_name} not found")
                return False
            
            file_count = sum(1 for _ in path.rglob('*.jpg')) + \
                        sum(1 for _ in path.rglob('*.png')) + \
                        sum(1 for _ in path.rglob('*.bmp')) + \
                        sum(1 for _ in path.rglob('*.tiff')) + \
                        sum(1 for _ in path.rglob('*.tif'))
            
            min_size = MIN_DATASET_SIZES.get(dataset_name, 100)
            if file_count < min_size:
                print(f"  ⚠️ Dataset {dataset_name} too small: {file_count} < {min_size} samples")
                return False
            
            print(f"  ✓ Dataset {dataset_name}: {file_count} samples")
            return True
            
        except Exception as e:
            print(f"  ⚠️ Error validating {dataset_name}: {e}")
            return False
    
    def get_checkpoint(self, paper: str, dataset: str) -> Optional[Path]:
        """Get checkpoint for paper/dataset combination"""
        # First check local paper directory
        paper_dir = PROJECT_DIR / paper / "checkpoints"
        
        checkpoints = [
            paper_dir / f"best_model_{dataset}.pt",
            paper_dir / "best_model.pt",
            paper_dir / f"foundation_model_{dataset}.pt",
            paper_dir / "foundation_model.pt"
        ]
        
        for cp in checkpoints:
            if cp.exists():
                return cp
        
        # Check shared checkpoints
        shared_cp_dir = self.find_shared_checkpoints()
        if shared_cp_dir:
            shared_checkpoints = [
                shared_cp_dir / f"best_model_{dataset}.pt",
                shared_cp_dir / "best_model.pt",
                shared_cp_dir / f"foundation_model_{dataset}.pt",
                shared_cp_dir / "foundation_model.pt"
            ]
            for cp in shared_checkpoints:
                if cp.exists():
                    # Copy to local for faster access
                    local_cp = paper_dir / cp.name
                    if not local_cp.exists():
                        paper_dir.mkdir(parents=True, exist_ok=True)
                        import shutil
                        shutil.copy2(cp, local_cp)
                        print(f"  📥 Copied checkpoint from shared: {cp.name}")
                    return local_cp
        
        return None
    
    def run_stage(self, paper: str, dataset: str, stage: str) -> bool:
        """Run a single experiment stage"""
        paper_dir = PROJECT_DIR / paper
        code_dir = paper_dir / "code"
        eval_dir = code_dir / "evaluation"
        
        checkpoint = self.get_checkpoint(paper, dataset)
        
        output_dir = paper_dir / "results" / dataset / stage
        output_dir.mkdir(parents=True, exist_ok=True)
        output_log = output_dir / "output.log"
        
        stage_file = output_dir / "completed.txt"
        
        if stage_file.exists():
            print(f"    ✓ {stage} already completed")
            return True
        
        print(f"    → Running {stage}...")
        
        try:
            if stage == "baseline":
                script = eval_dir / "run_baseline_comparisons.py"
                if not script.exists():
                    print(f"    ⚠ {stage}: script not found")
                    return False
                cmd = [
                    "python3", str(script),
                    "--dataset", dataset,
                    "--data_path", str(PROJECT_DIR),
                    "--output_dir", str(output_dir),
                    "--save_results"
                ]
            elif stage == "ablation":
                if not checkpoint:
                    print(f"    ⚠ {stage}: no checkpoint")
                    return False
                script = eval_dir / "run_ablation_study.py"
                if not script.exists():
                    print(f"    ⚠ {stage}: script not found")
                    return False
                cmd = [
                    "python3", str(script),
                    "--dataset", dataset,
                    "--data_path", str(PROJECT_DIR),
                    "--checkpoint", str(checkpoint),
                    "--output_dir", str(output_dir),
                    "--save_results"
                ]
            elif stage == "visualization":
                if not checkpoint:
                    print(f"    ⚠ {stage}: no checkpoint")
                    return False
                script = eval_dir / "visualize_predictions.py"
                if not script.exists():
                    print(f"    ⚠ {stage}: script not found")
                    return False
                cmd = [
                    "python3", str(script),
                    "--dataset", dataset,
                    "--data_path", str(PROJECT_DIR),
                    "--checkpoint", str(checkpoint),
                    "--output_dir", str(output_dir),
                    "--num_samples", "20"
                ]
            elif stage == "evaluation":
                if not checkpoint:
                    print(f"    ⚠ {stage}: no checkpoint")
                    return False
                script = eval_dir / "evaluate.py"
                if not script.exists():
                    print(f"    ⚠ {stage}: script not found")
                    return False
                cmd = [
                    "python3", str(script),
                    "--model_path", str(checkpoint),
                    "--dataset", dataset,
                    "--data_path", str(PROJECT_DIR),
                    "--output_dir", str(output_dir)
                ]
            else:
                return False
            
            result = subprocess.run(
                cmd,
                cwd=str(code_dir),
                capture_output=True,
                text=True,
                timeout=3600 * 4
            )
            
            with open(output_log, 'w') as f:
                f.write(f"Command: {' '.join(cmd)}\n\n")
                f.write(f"STDOUT:\n{result.stdout}\n\n")
                f.write(f"STDERR:\n{result.stderr}\n")
                f.write(f"\nReturn code: {result.returncode}\n")
            
            if result.returncode == 0:
                stage_file.touch()
                return True
            else:
                print(f"    ✗ {stage} failed (code {result.returncode})")
                return False
                
        except subprocess.TimeoutExpired:
            print(f"    ✗ {stage} timed out")
            return False
        except Exception as e:
            print(f"    ✗ {stage} error: {e}")
            return False
    
    def run_paper_dataset(self, paper: str, dataset: str) -> bool:
        """Run all stages for a paper/dataset combination"""
        key = f"{paper}/{dataset}"
        
        if key in self.status.get("completed", []):
            print(f"  ✓ {paper}/{dataset} fully completed, skipping")
            return True
        
        if key in self.status.get("skipped", []):
            print(f"  ⊘ {paper}/{dataset} skipped")
            return False
        
        print(f"\n{'='*60}")
        print(f"Running: {paper} on {dataset}")
        print(f"{'='*60}")
        
        all_stages_completed = True
        
        for stage in STAGES:
            if self.is_stage_completed(paper, dataset, stage):
                print(f"  ✓ {stage} already done")
                continue
            
            print(f"  Stage: {stage}")
            success = self.run_stage(paper, dataset, stage)
            
            if success:
                self.mark_completed(paper, dataset, stage)
            else:
                all_stages_completed = False
                break
        
        if all_stages_completed:
            self.mark_completed(paper, dataset)
            print(f"\n✓ COMPLETED: {paper}/{dataset}")
            return True
        else:
            self.mark_failed(paper, dataset, "Stage failed")
            print(f"\n✗ FAILED: {paper}/{dataset}")
            return False
    
    def garbage_collect(self):
        """Clean up redundant and duplicate files"""
        print("\n🗑️  Running garbage collection...")
        
        cleaned = 0
        
        for paper in PAPERS:
            paper_dir = PROJECT_DIR / paper
            
            if not paper_dir.exists():
                continue
            
            results_dir = paper_dir / "results"
            if results_dir.exists():
                for ds_dir in results_dir.iterdir():
                    if ds_dir.is_dir():
                        for stage_dir in ds_dir.iterdir():
                            if stage_dir.is_dir():
                                log_file = stage_dir / "output.log"
                                if log_file.exists() and log_file.stat().st_size == 0:
                                    log_file.unlink()
                                    cleaned += 1
                                
                                error_files = list(stage_dir.glob("error*.txt"))
                                for ef in error_files:
                                    if ef.stat().st_size < 100:
                                        ef.unlink()
                                        cleaned += 1
        
        print(f"  Cleaned {cleaned} files")
    
    def pretrain_foundation(self):
        """Pre-train foundation model if needed"""
        print("\n🔧 Pre-training Foundation Model...")
        
        paper_dir = PROJECT_DIR / "08_Foundation_Model"
        checkpoint = paper_dir / "checkpoints" / "best_model.pt"
        
        if checkpoint.exists():
            print("  ✓ Foundation model exists, skipping pretraining")
            return True
        
        code_dir = paper_dir / "code" / "training"
        
        if not code_dir.exists():
            print("  ⚠ Training code not found")
            return False
        
        cmd = [
            "python3", str(code_dir / "train.py"),
            "--pretrain",
            "--pretrain_datasets", "aml,bmc,cnmc,blood_cell_all",
            "--epochs", "50",
            "--batch_size", "32",
            "--enhanced",
            "--save_dir", str(paper_dir / "checkpoints"),
            "--data_path", str(PROJECT_DIR)
        ]
        
        print(f"  Running: {' '.join(cmd[:5])}...")
        
        try:
            result = subprocess.run(
                cmd,
                cwd=str(code_dir),
                capture_output=True,
                text=True,
                timeout=3600 * 48
            )
            
            log_file = paper_dir / "checkpoints" / "pretrain.log"
            with open(log_file, 'w') as f:
                f.write(result.stdout + "\n" + result.stderr)
            
            if result.returncode == 0:
                checkpoint.touch()
                print("  ✓ Pretraining completed")
                return True
            else:
                print(f"  ✗ Pretraining failed: {result.returncode}")
                return False
                
        except Exception as e:
            print(f"  ✗ Pretraining error: {e}")
            return False
    
    def distribute_checkpoints(self):
        """Copy foundation model to all papers"""
        print("\n📦 Distributing checkpoints...")
        
        src_dir = PROJECT_DIR / "08_Foundation_Model" / "checkpoints"

        for paper in PAPERS:
            if paper == "08_Foundation_Model":
                continue
            
            dst_dir = PROJECT_DIR / paper / "checkpoints"
            dst_dir.mkdir(parents=True, exist_ok=True)
            
            for src_cp in src_dir.glob("*.pt"):
                dst_cp = dst_dir / src_cp.name
                if not dst_cp.exists():
                    shutil.copy2(src_cp, dst_cp)
                    print(f"  Copied {src_cp.name} → {paper}")
        
        print("  ✓ Checkpoints distributed")
    
    def run_sequential(self):
        """Run experiments sequentially: one dataset completes all papers/stages before next dataset"""
        print("\n🚀 Running SEQUENTIAL mode (one dataset → all papers → next dataset)")
        
        available_datasets = []
        for ds in DATASETS:
            if self.validate_dataset(ds):
                available_datasets.append(ds)
            else:
                print(f"⊘ Skipping dataset {ds} (not available or too small)")
                self.status["skipped"].append(ds)
        self.save_status()
        
        if not available_datasets:
            print("❌ No valid datasets found!")
            return
        
        print(f"\n📊 Valid datasets: {available_datasets}")
        
        self.pretrain_foundation()
        self.distribute_checkpoints()
        
        total_runs = len(available_datasets) * len(PAPERS)
        completed_runs = 0
        
        for dataset in available_datasets:
            print(f"\n{'#'*70}")
            print(f"📌 DATASET: {dataset}")
            print(f"{'#'*70}")
            
            for paper in PAPERS:
                key = f"{paper}/{dataset}"
                
                if key in self.status.get("completed", []):
                    print(f"  ✓ {paper} already done")
                    completed_runs += 1
                    continue
                
                self.run_paper_dataset(paper, dataset)
                completed_runs += 1
                
                progress = (completed_runs / total_runs) * 100
                print(f"\n📈 Progress: {completed_runs}/{total_runs} ({progress:.1f}%)")
        
        self.garbage_collect()
        self.print_summary()
    
    def run_parallel(self):
        """Run experiments in parallel across datasets"""
        print("\n🚀 Running PARALLEL mode")
        
        available_datasets = []
        for ds in DATASETS:
            if self.validate_dataset(ds):
                available_datasets.append(ds)
            else:
                self.status["skipped"].append(ds)
        self.save_status()
        
        if not available_datasets:
            print("❌ No valid datasets found!")
            return
        
        self.pretrain_foundation()
        self.distribute_checkpoints()
        
        futures = {}
        with ThreadPoolExecutor(max_workers=self.parallel_papers) as executor:
            for dataset in available_datasets:
                for paper in PAPERS:
                    key = f"{paper}/{dataset}"
                    if key in self.status.get("completed", []):
                        continue
                    future = executor.submit(self.run_paper_dataset, paper, dataset)
                    futures[future] = key
            
            for future in as_completed(futures):
                key = futures[future]
                try:
                    future.result()
                except Exception as e:
                    print(f"✗ Worker crashed for {key}: {e}")
                    self.mark_failed(*key.split("/", 1), str(e))
        
        self.garbage_collect()
        self.print_summary()
    
    def print_summary(self):
        """Print experiment summary"""
        completed = len(self.status.get("completed", []))
        failed = len(self.status.get("failed", []))
        skipped = len(self.status.get("skipped", []))
        
        elapsed = datetime.now() - self.start_time
        
        print(f"\n{'='*70}")
        print("📊 EXPERIMENT SUMMARY")
        print(f"{'='*70}")
        print(f"  Completed: {completed}")
        print(f"  Failed: {failed}")
        print(f"  Skipped: {skipped}")
        print(f"  Elapsed: {elapsed}")
        print(f"{'='*70}")
        
        if failed > 0:
            print("\n⚠️  Failed experiments:")
            for f in self.status.get("failed", []):
                print(f"    - {f}")
    
    def reset_status(self):
        """Reset experiment status"""
        self.status = {
            "completed": [],
            "failed": [],
            "in_progress": {},
            "skipped": [],
            "last_updated": None
        }
        self.save_status()
        print("✓ Status reset")
    
    def show_status(self):
        """Show current experiment status"""
        print("\n📊 Current Status:")
        print(f"  Completed: {len(self.status.get('completed', []))}")
        print(f"  Failed: {len(self.status.get('failed', []))}")
        print(f"  Skipped: {len(self.status.get('skipped', []))}")
        
        if self.status.get("completed"):
            print("\n✓ Completed experiments:")
            for c in sorted(self.status["completed"]):
                print(f"    - {c}")
        
        if self.status.get("failed"):
            print("\n✗ Failed experiments:")
            for f in sorted(self.status["failed"]):
                print(f"    - {f}")


def main():
    parser = argparse.ArgumentParser(description="Experiment Manager")
    parser.add_argument("--mode", choices=["sequential", "parallel", "status", "reset", "validate"], 
                       default="sequential", help="Execution mode")
    parser.add_argument("--parallel-papers", type=int, default=5, 
                       help="Number of parallel paper executions")
    parser.add_argument("--collect-garbage", action="store_true",
                       help="Run garbage collection")
    
    args = parser.parse_args()
    
    manager = ExperimentManager(parallel_papers=args.parallel_papers)
    
    if args.mode == "status":
        manager.show_status()
    elif args.mode == "reset":
        manager.reset_status()
    elif args.mode == "validate":
        print("Validating datasets...")
        for ds in DATASETS:
            manager.validate_dataset(ds)
    elif args.mode == "sequential":
        manager.run_sequential()
    elif args.mode == "parallel":
        manager.run_parallel()
    
    if args.collect_garbage:
        manager.garbage_collect()


if __name__ == "__main__":
    main()
