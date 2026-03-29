#!/bin/bash
# Submit Paper 02 & 07 - All 5 datasets each
# Total: 10 jobs in parallel

BASE="/mmfs1/scratch/minakshi.arya/LLMResearch"

echo "=================================================="
echo "Submitting Paper 02 & 07 - All Datasets"
echo "=================================================="
echo ""

# Paper 02 - 5 datasets
echo "--- Paper 02: Contrastive Forgetting ---"
for ds in ms_marco narrativeqa natural_questions triviaqa persona_chat; do
    qsub -N "02_${ds}" -v "DATASET=${ds}" "${BASE}/02_Contrastive_Forgetting_Fidelity_Compression/submit_full_rerun.pbs"
    echo "  Submitted: 02_${ds}"
done

echo ""

# Paper 07 - 5 datasets  
echo "--- Paper 07: Multi-Agent Collaborative Memory ---"
for ds in ms_marco narrativeqa natural_questions triviaqa persona_chat; do
    qsub -N "07_${ds}" -v "DATASET=${ds}" "${BASE}/07_Multi_Agent_Collaborative_Memory/submit_full_rerun.pbs"
    echo "  Submitted: 07_${ds}"
done

echo ""
echo "=================================================="
echo "Done! Submitted 10 jobs total."
echo "=================================================="
echo ""
echo "Monitor: qstat -u \$USER | grep -E '02_|07_'"
echo "Logs: ls -la ${BASE}/logs/02_*.o*"
echo "Logs: ls -la ${BASE}/logs/07_*.o*"
