#!/bin/bash
# =============================================================================
# PARALLEL DATASET SUBMISSION SCRIPT
# Submits one PBS job per (paper × dataset) for maximum parallelism.
#
# Usage:
#   bash submit_parallel_datasets_ccast.sh            # submit all ~63 jobs
#   bash submit_parallel_datasets_ccast.sh --dry-run  # preview without submitting
#
# Total jobs: 35 LLM + 28 Medical = 63 jobs
# Each job: 1 paper + 1 dataset (training + evaluation on that dataset only)
# =============================================================================

set -uo pipefail

SCRATCH="/mmfs1/scratch/minakshi.arya"
BASE="${SCRATCH}/LLMResearch"
LOG_DIR="${BASE}/logs"
MANIFEST="${BASE}/PARALLEL_JOBS.txt"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

DRY_RUN=0
[ "${1:-}" = "--dry-run" ] && DRY_RUN=1

mkdir -p "${LOG_DIR}"

# Initialise manifest
printf "%-25s  %-40s  %-20s  %s\n" "JOB_ID" "PAPER" "DATASET" "SUBMITTED_AT" > "${MANIFEST}"
printf '%s\n' "$(printf '%.0s-' {1..100})" >> "${MANIFEST}"

echo "================================================================"
echo "  PARALLEL DATASET SUBMISSION — ALL 12 PAPERS"
echo "  One job per (paper × dataset)"
echo "================================================================"
[ "${DRY_RUN}" -eq 1 ] && echo "  [DRY RUN — no jobs submitted]"
echo ""

# ---------------------------------------------------------------------------
# Dataset definitions
# ---------------------------------------------------------------------------
LLM_DATASETS=(ms_marco narrativeqa natural_questions triviaqa persona_chat)

P08_DATASETS=(bmc blood_cell_all cnmc idb all_idb)
P09_DATASETS=(bmc blood_cell_all cnmc idb all_idb)
P10_DATASETS=(bmc blood_cell_all cnmc idb all_idb)
P11_DATASETS=(bmc blood_cell_all cnmc idb all_idb aml)
P12_DATASETS=(bmc blood_cell_all cnmc idb all_idb aml multi_cancer)

# ---------------------------------------------------------------------------
# Helper: submit one (paper, dataset) job
# ---------------------------------------------------------------------------
submit_one() {
    local paper_dir="$1"
    local paper_name="$2"
    local dataset="$3"
    local pbs="${paper_dir}/submit_full_rerun.pbs"

    if [ ! -f "${pbs}" ]; then
        echo "  SKIP (no PBS script): ${paper_name} / ${dataset}"
        return 1
    fi

    # Truncate job name to 15 chars (PBS limit)
    local short="${paper_name:0:12}_${dataset:0:8}"

    if [ "${DRY_RUN}" -eq 1 ]; then
        echo "  [DRY] qsub -N ${short} -v DATASET=${dataset} ${pbs}"
        printf "%-25s  %-40s  %-20s  %s\n" "DRY_RUN" "${paper_name}" "${dataset}" \
            "$(date '+%Y-%m-%d %H:%M:%S')" >> "${MANIFEST}"
        return 0
    fi

    local job_id
    job_id=$(qsub -N "${short}" -v "DATASET=${dataset}" "${pbs}" 2>&1)
    local rc=$?

    if [ "${rc}" -ne 0 ]; then
        echo "  ERROR: ${paper_name} / ${dataset}: ${job_id}"
        printf "%-25s  %-40s  %-20s  %s\n" "FAILED" "${paper_name}" "${dataset}" \
            "$(date '+%Y-%m-%d %H:%M:%S')" >> "${MANIFEST}"
    else
        echo "  ${job_id}  ${paper_name} / ${dataset}"
        printf "%-25s  %-40s  %-20s  %s\n" "${job_id}" "${paper_name}" "${dataset}" \
            "$(date '+%Y-%m-%d %H:%M:%S')" >> "${MANIFEST}"
    fi
}

# ---------------------------------------------------------------------------
# LLM Papers (01-07) — 7 × 5 = 35 jobs
# ---------------------------------------------------------------------------
echo "--- LLM Papers (01-07) × 5 datasets each ---"

for ds in "${LLM_DATASETS[@]}"; do
    submit_one "${BASE}/01_Hierarchical_Uncertainty_Aware_Scalable_Memory_Retrieval" "01_Hierarchical" "${ds}"
done
for ds in "${LLM_DATASETS[@]}"; do
    submit_one "${BASE}/02_Contrastive_Forgetting_Fidelity_Compression" "02_Contrastive" "${ds}"
done
for ds in "${LLM_DATASETS[@]}"; do
    submit_one "${BASE}/03_Continual_Temporal_Relational_Memory" "03_Continual" "${ds}"
done
for ds in "${LLM_DATASETS[@]}"; do
    submit_one "${BASE}/04_Privacy_Preserving_Cross_Modal_Memory" "04_Privacy" "${ds}"
done
for ds in "${LLM_DATASETS[@]}"; do
    submit_one "${BASE}/05_MemBench_Comprehensive_Memory_Evaluation" "05_MemBench" "${ds}"
done
for ds in "${LLM_DATASETS[@]}"; do
    submit_one "${BASE}/06_Explainable_Human_AI_Collaborative_Memory" "06_Explainable" "${ds}"
done
for ds in "${LLM_DATASETS[@]}"; do
    submit_one "${BASE}/07_Multi_Agent_Collaborative_Memory" "07_MultiAgent" "${ds}"
done

echo ""
echo "--- Medical Papers (08-12) ---"

for ds in "${P08_DATASETS[@]}"; do
    submit_one "${BASE}/08_Foundation_Model" "08_Foundation" "${ds}"
done
for ds in "${P09_DATASETS[@]}"; do
    submit_one "${BASE}/09_Interpretable_Graphs" "09_Interpretable" "${ds}"
done
for ds in "${P10_DATASETS[@]}"; do
    submit_one "${BASE}/10_Generative_Augmentation" "10_Generative" "${ds}"
done
for ds in "${P11_DATASETS[@]}"; do
    submit_one "${BASE}/11_Clinical_Deployment" "11_Clinical" "${ds}"
done
for ds in "${P12_DATASETS[@]}"; do
    submit_one "${BASE}/12_MultiTask_Framework" "12_MultiTask" "${ds}"
done

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
echo ""
echo "================================================================"
echo "  SUBMISSION COMPLETE"
echo "  Manifest: ${MANIFEST}"
echo "================================================================"
echo ""
cat "${MANIFEST}"
echo ""
echo "Monitor: watch -n 30 'qstat -u \$USER | tail -20'"
echo "Count running: qstat -u \$USER | grep ' R ' | wc -l"
