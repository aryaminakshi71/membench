#!/bin/bash
# =============================================================================
# MASTER ORCHESTRATION SCRIPT
# Submit all 12 research paper jobs to CCAST HPC cluster via PBS
#
# Usage:
#   bash submit_all_12_ccast.sh                        # submit all 12, one job per paper
#   bash submit_all_12_ccast.sh --parallel-datasets    # submit one job PER DATASET per paper (parallel)
#   bash submit_all_12_ccast.sh --dry-run              # print qsub commands without submitting
#   bash submit_all_12_ccast.sh --parallel-datasets --dry-run
#
# Run this script FROM the cluster login node after uploading the project:
#   cd /mmfs1/scratch/minakshi.arya/LLMResearch
#   bash submit_all_12_ccast.sh --parallel-datasets
# =============================================================================

set -uo pipefail

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------
SCRATCH="/mmfs1/scratch/minakshi.arya"
LLM_BASE="${SCRATCH}/LLMResearch"
LOG_DIR="${LLM_BASE}/logs"
SUBMITTED_JOBS_FILE="${LLM_BASE}/SUBMITTED_JOBS.txt"
SUBMISSION_TIMESTAMP=$(date +%Y%m%d_%H%M%S)

DRY_RUN=0
PARALLEL_DATASETS=0
for _arg in "${@:-}"; do
    case "${_arg}" in
        --dry-run)            DRY_RUN=1 ;;
        --parallel-datasets)  PARALLEL_DATASETS=1 ;;
    esac
done

# Datasets per paper type (use registry key names — PBS scripts resolve via DATASET_REGISTRY)
LLM_DATASETS=(ms_marco narrativeqa natural_questions triviaqa persona_chat)
MED_DATASETS_ALL=(bmc blood_cell_all cnmc idb all_idb aml multi_cancer)
# MED_DATASETS_P11 merged into MED_DATASETS_ALL
# MED_DATASETS_P12 merged into MED_DATASETS_ALL

# ---------------------------------------------------------------------------
# BANNER
# ---------------------------------------------------------------------------
cat <<'BANNER'

  ================================================================
   CCAST HPC - FULL PIPELINE SUBMISSION: ALL 12 RESEARCH PAPERS
  ================================================================

  LLM Papers (7):
    01  Hierarchical Uncertainty-Aware Scalable Memory Retrieval
    02  Contrastive Forgetting with Fidelity-Guaranteed Compression
    03  Continual Temporal-Relational Memory
    04  Privacy-Preserving Cross-Modal Memory
    05  MemBench: Comprehensive Memory Evaluation Framework
    06  Explainable Human-AI Collaborative Memory
    07  Multi-Agent Collaborative Memory Architecture

  Medical Papers (5):
    08  Foundation Model for Blood Cell Analysis
    09  Interpretable Graph-Based Medical Image Analysis
    10  Generative Data Augmentation for Medical Imaging
    11  Clinical Deployment Framework (Federated Learning)
    12  Multi-Task Learning Framework for Medical Image Analysis

  Each job runs:
    Phase 1: Full training pipeline (train_model.py or run_training_pipeline.py)
    Phase 2: run_full_publication_evaluation.py (all relevant datasets)
    Archiving: Results timestamped + archived
    Email:     PBS mail on job start/end/abort

  PBS resources per job:
    Queue:    gpu
    GPUs:     1x A100 (preferred)
    CPUs:     4
    Memory:   128 GB
    Walltime: 168:00:00 (7 days)

  ================================================================

BANNER

if [ "${DRY_RUN}" -eq 1 ]; then
    echo "  [DRY RUN MODE] - No jobs will actually be submitted."
    echo ""
fi

# ---------------------------------------------------------------------------
# PRE-FLIGHT CHECKS
# ---------------------------------------------------------------------------
echo "INFO: Running pre-flight checks..."

# Verify we can reach qsub
if [ "${DRY_RUN}" -eq 0 ]; then
    if ! command -v qsub &>/dev/null; then
        echo "ERROR: qsub not found. Are you on the CCAST login node?"
        echo "       Run this script on the cluster, not locally."
        exit 1
    fi
    echo "INFO: qsub found at $(which qsub)"
fi

# Create log directory
mkdir -p "${LOG_DIR}"
echo "INFO: Log directory: ${LOG_DIR}"

# Initialise or append to SUBMITTED_JOBS_FILE
if [ ! -f "${SUBMITTED_JOBS_FILE}" ]; then
    printf "%-20s  %-55s  %-25s\n" "JOB_ID" "PAPER_NAME" "SUBMITTED_AT" > "${SUBMITTED_JOBS_FILE}"
    printf "%s\n" "$(printf '%.0s-' {1..105})" >> "${SUBMITTED_JOBS_FILE}"
fi

echo "INFO: Job manifest file: ${SUBMITTED_JOBS_FILE}"
echo ""

# ---------------------------------------------------------------------------
# HELPER: submit one job (all datasets in one PBS job)
# ---------------------------------------------------------------------------
submit_job() {
    local paper_dir="$1"
    local paper_name="$2"
    local pbs_script="${paper_dir}/submit_full_rerun.pbs"

    if [ ! -f "${pbs_script}" ]; then
        echo "ERROR: PBS script not found: ${pbs_script}"
        printf "%-20s  %-55s  %-25s\n" \
            "NOT_SUBMITTED" "${paper_name}" "$(date '+%Y-%m-%d %H:%M:%S') [MISSING SCRIPT]" \
            >> "${SUBMITTED_JOBS_FILE}"
        return 1
    fi

    if [ "${DRY_RUN}" -eq 1 ]; then
        echo "  [DRY RUN] qsub -W block=false ${pbs_script}"
        printf "%-20s  %-55s  %-25s\n" \
            "DRY_RUN" "${paper_name}" "$(date '+%Y-%m-%d %H:%M:%S')" \
            >> "${SUBMITTED_JOBS_FILE}"
        return 0
    fi

    local job_id
    job_id=$(qsub -W block=false "${pbs_script}" 2>&1)
    local qsub_exit=$?

    if [ "${qsub_exit}" -ne 0 ]; then
        echo "  ERROR: qsub failed for ${paper_name}: ${job_id}"
        printf "%-20s  %-55s  %-25s\n" \
            "SUBMIT_FAILED" "${paper_name}" "$(date '+%Y-%m-%d %H:%M:%S')" \
            >> "${SUBMITTED_JOBS_FILE}"
        return 1
    fi

    echo "  Submitted: ${job_id}  <--  ${paper_name}"
    printf "%-20s  %-55s  %-25s\n" \
        "${job_id}" "${paper_name}" "$(date '+%Y-%m-%d %H:%M:%S')" \
        >> "${SUBMITTED_JOBS_FILE}"
}

# ---------------------------------------------------------------------------
# HELPER: submit one job PER DATASET in parallel
#   Each job runs: qsub -v DATASET=<ds> submit_full_rerun.pbs
#   The PBS script overrides EVAL_DATASETS to just that one dataset.
# ---------------------------------------------------------------------------
submit_paper_parallel() {
    local paper_dir="$1"
    local paper_name="$2"
    shift 2
    local datasets=("$@")          # remaining args are dataset names
    local pbs_script="${paper_dir}/submit_full_rerun.pbs"

    if [ ! -f "${pbs_script}" ]; then
        echo "ERROR: PBS script not found: ${pbs_script}"
        return 1
    fi

    echo "  Submitting ${#datasets[@]} dataset jobs for ${paper_name}:"
    for ds in "${datasets[@]}"; do
        if [ "${DRY_RUN}" -eq 1 ]; then
            echo "    [DRY RUN] qsub -W block=false -v DATASET=${ds} ${pbs_script}"
            printf "%-20s  %-55s  %-25s\n" \
                "DRY_RUN" "${paper_name}[${ds}]" "$(date '+%Y-%m-%d %H:%M:%S')" \
                >> "${SUBMITTED_JOBS_FILE}"
            continue
        fi
        local job_id
        job_id=$(qsub -W block=false -v DATASET="${ds}" "${pbs_script}" 2>&1)
        local qsub_exit=$?
        if [ "${qsub_exit}" -ne 0 ]; then
            echo "    ERROR: ${ds}: ${job_id}"
            printf "%-20s  %-55s  %-25s\n" \
                "SUBMIT_FAILED" "${paper_name}[${ds}]" "$(date '+%Y-%m-%d %H:%M:%S')" \
                >> "${SUBMITTED_JOBS_FILE}"
        else
            echo "    Submitted: ${job_id}  <-- ${ds}"
            printf "%-20s  %-55s  %-25s\n" \
                "${job_id}" "${paper_name}[${ds}]" "$(date '+%Y-%m-%d %H:%M:%S')" \
                >> "${SUBMITTED_JOBS_FILE}"
        fi
    done
}

# ---------------------------------------------------------------------------
# SUBMIT ALL 12 JOBS
# ---------------------------------------------------------------------------
if [ "${PARALLEL_DATASETS}" -eq 1 ]; then
    echo "MODE: per-dataset parallel (one PBS job per dataset per paper)"
else
    echo "MODE: one PBS job per paper (all datasets in a single job)"
fi
echo ""

_submit_llm() {
    local dir="$1" name="$2"
    if [ "${PARALLEL_DATASETS}" -eq 1 ]; then
        submit_paper_parallel "${dir}" "${name}" "${LLM_DATASETS[@]}"
    else
        submit_job "${dir}" "${name}"
    fi
}

_submit_med() {
    local dir="$1" name="$2"; shift 2
    local datasets=("$@")
    if [ "${PARALLEL_DATASETS}" -eq 1 ]; then
        submit_paper_parallel "${dir}" "${name}" "${datasets[@]}"
    else
        submit_job "${dir}" "${name}"
    fi
}

echo "================================================================"
echo "  SUBMITTING LLM PAPERS (01 - 07)"
echo "================================================================"

_submit_llm "${LLM_BASE}/01_Hierarchical_Uncertainty_Aware_Scalable_Memory_Retrieval" "01_Hierarchical_Uncertainty_Aware_Scalable_Memory_Retrieval"
_submit_llm "${LLM_BASE}/02_Contrastive_Forgetting_Fidelity_Compression"              "02_Contrastive_Forgetting_Fidelity_Compression"
_submit_llm "${LLM_BASE}/03_Continual_Temporal_Relational_Memory"                     "03_Continual_Temporal_Relational_Memory"
_submit_llm "${LLM_BASE}/04_Privacy_Preserving_Cross_Modal_Memory"                    "04_Privacy_Preserving_Cross_Modal_Memory"
_submit_llm "${LLM_BASE}/05_MemBench_Comprehensive_Memory_Evaluation"                 "05_MemBench_Comprehensive_Memory_Evaluation"
_submit_llm "${LLM_BASE}/06_Explainable_Human_AI_Collaborative_Memory"                "06_Explainable_Human_AI_Collaborative_Memory"
_submit_llm "${LLM_BASE}/07_Multi_Agent_Collaborative_Memory"                         "07_Multi_Agent_Collaborative_Memory"

echo ""
echo "================================================================"
echo "  SUBMITTING MEDICAL PAPERS (08 - 12)"
echo "================================================================"

_submit_med "${LLM_BASE}/08_Foundation_Model"    "08_Foundation_Model"    "${MED_DATASETS_ALL[@]}"
_submit_med "${LLM_BASE}/09_Interpretable_Graphs" "09_Interpretable_Graphs" "${MED_DATASETS_ALL[@]}"
_submit_med "${LLM_BASE}/10_Generative_Augmentation" "10_Generative_Augmentation" "${MED_DATASETS_ALL[@]}"
_submit_med "${LLM_BASE}/11_Clinical_Deployment"  "11_Clinical_Deployment"  "${MED_DATASETS_ALL[@]}"
_submit_med "${LLM_BASE}/12_MultiTask_Framework"  "12_MultiTask_Framework"  "${MED_DATASETS_ALL[@]}"

# ---------------------------------------------------------------------------
# POST-SUBMISSION REPORT
# ---------------------------------------------------------------------------
echo ""
echo "================================================================"
echo "  SUBMISSION COMPLETE"
echo "================================================================"
echo ""
echo "  Submitted jobs manifest:"
echo ""
cat "${SUBMITTED_JOBS_FILE}"
echo ""

# ---------------------------------------------------------------------------
# MONITORING INSTRUCTIONS
# ---------------------------------------------------------------------------
cat <<'INSTRUCTIONS'
================================================================
  HOW TO MONITOR YOUR JOBS
================================================================

1. CHECK ALL YOUR RUNNING JOBS:
   qstat -u $USER

2. CHECK A SPECIFIC JOB (replace <JOBID>):
   qstat -f <JOBID>

3. WATCH THE QUEUE (refresh every 30 seconds):
   watch -n 30 "qstat -u $USER"

4. TAIL LIVE OUTPUT LOGS:

   LLM Papers (logs go to /mmfs1/scratch/minakshi.arya/LLMResearch/logs/):
     tail -f /mmfs1/scratch/minakshi.arya/LLMResearch/logs/01_Hierarchical_Uncertainty.o
     tail -f /mmfs1/scratch/minakshi.arya/LLMResearch/logs/02_Contrastive_Forgetting.o
     tail -f /mmfs1/scratch/minakshi.arya/LLMResearch/logs/03_Continual_Temporal.o
     tail -f /mmfs1/scratch/minakshi.arya/LLMResearch/logs/04_Privacy_CrossModal.o
     tail -f /mmfs1/scratch/minakshi.arya/LLMResearch/logs/05_MemBench.o
     tail -f /mmfs1/scratch/minakshi.arya/LLMResearch/logs/06_Explainable_HumanAI.o
     tail -f /mmfs1/scratch/minakshi.arya/LLMResearch/logs/07_MultiAgent_Memory.o

   Medical Papers (logs go to /mmfs1/scratch/minakshi.arya/LLMResearch/logs/):
     tail -f /mmfs1/scratch/minakshi.arya/LLMResearch/logs/08_Foundation_Model.o
     tail -f /mmfs1/scratch/minakshi.arya/LLMResearch/logs/09_Interpretable_Graphs.o
     tail -f /mmfs1/scratch/minakshi.arya/LLMResearch/logs/10_Generative_Augmentation.o
     tail -f /mmfs1/scratch/minakshi.arya/LLMResearch/logs/11_Clinical_Deployment.o
     tail -f /mmfs1/scratch/minakshi.arya/LLMResearch/logs/12_MultiTask_Framework.o

5. CHECK PER-PAPER TRAINING LOGS (after job starts):
   LLM example:
     tail -f /mmfs1/scratch/minakshi.arya/LLMResearch/01_Hierarchical_Uncertainty_Aware_Scalable_Memory_Retrieval/result/logs/training_*.log
     tail -f /mmfs1/scratch/minakshi.arya/LLMResearch/01_Hierarchical_Uncertainty_Aware_Scalable_Memory_Retrieval/result/logs/full_eval_*.log

   Medical example:
     tail -f /mmfs1/scratch/minakshi.arya/LLMResearch/08_Foundation_Model/results/logs/training_*.log
     tail -f /mmfs1/scratch/minakshi.arya/LLMResearch/08_Foundation_Model/results/logs/full_eval_*.log

6. CHECK JOB SUMMARY AFTER COMPLETION:
   cat /mmfs1/scratch/minakshi.arya/LLMResearch/01_Hierarchical_Uncertainty_Aware_Scalable_Memory_Retrieval/result/job_summary_*.txt
   cat /mmfs1/scratch/minakshi.arya/LLMResearch/08_Foundation_Model/results/job_summary_*.txt

7. DELETE A JOB (if needed):
   qdel <JOBID>

8. DELETE ALL YOUR JOBS:
   qstat -u $USER | awk 'NR>5 {print $1}' | xargs qdel

9. CHECK DISK USAGE ON SCRATCH:
   du -sh /mmfs1/scratch/minakshi.arya/

10. EMAIL NOTIFICATIONS:
    You will automatically receive emails at minakshi.arya@ndsu.edu when:
      - Each job begins (PBS -m b)
      - Each job ends   (PBS -m e)
      - Each job aborts (PBS -m a)

================================================================
  SUBMITTED JOBS FILE:
  /mmfs1/scratch/minakshi.arya/LLMResearch/SUBMITTED_JOBS.txt
================================================================
INSTRUCTIONS

echo ""
echo "INFO: All submissions processed at ${SUBMISSION_TIMESTAMP}"
echo "INFO: Manifest saved to: ${SUBMITTED_JOBS_FILE}"
echo ""
exit 0
