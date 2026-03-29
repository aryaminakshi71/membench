#!/bin/bash
# =============================================================================
# SUBMIT ALL PAPERS (02 & 07) - ALL DATASETS IN PARALLEL
# =============================================================================

set -uo pipefail

SCRATCH="/mmfs1/scratch/minakshi.arya"
BASE="${SCRATCH}/LLMResearch"

echo "================================================================"
echo "  SUBMITTING: Paper 02 & 07 - All Datasets in Parallel"
echo "================================================================"
echo ""

# All datasets
DATASETS=("ms_marco" "narrativeqa" "natural_questions" "triviaqa" "persona_chat")

JOB_IDS=()

# Submit Paper 02 - All Datasets
echo "--- Paper 02: Contrastive Forgetting ---"
for ds in "${DATASETS[@]}"; do
    job_id=$(qsub -N "02_${ds}" -v "DATASET=${ds}" "${BASE}/02_Contrastive_Forgetting_Fidelity_Compression/submit_full_rerun.pbs" 2>&1)
    if [ $? -eq 0 ]; then
        echo "  ✓ ${job_id}  02_${ds}"
        JOB_IDS+=("02_${ds}:${job_id}")
    else
        echo "  ✗ ERROR: 02_${ds}: ${job_id}"
    fi
    sleep 1
done

echo ""

# Submit Paper 07 - All Datasets
echo "--- Paper 07: Multi-Agent Collaborative Memory ---"
for ds in "${DATASETS[@]}"; do
    job_id=$(qsub -N "07_${ds}" -v "DATASET=${ds}" "${BASE}/07_Multi_Agent_Collaborative_Memory/submit_full_rerun.pbs" 2>&1)
    if [ $? -eq 0 ]; then
        echo "  ✓ ${job_id}  07_${ds}"
        JOB_IDS+=("07_${ds}:${job_id}")
    else
        echo "  ✗ ERROR: 07_${ds}: ${job_id}"
    fi
    sleep 1
done

echo ""
echo "================================================================"
echo "  SUBMISSION COMPLETE"
echo "================================================================"
echo ""
echo "Submitted ${#JOB_IDS[@]} jobs total:"
printf '  %s\n' "${JOB_IDS[@]}"
echo ""
echo "Monitor with:"
echo "  qstat -u \$USER | grep -E '02_|07_'"
echo "  watch -n 30 'qstat -u \$USER | grep -E \"02_|07_\"'"
echo ""
echo "Check .o files:"
echo "  ls -la ${BASE}/logs/02_*.o*"
echo "  ls -la ${BASE}/logs/07_*.o*"
