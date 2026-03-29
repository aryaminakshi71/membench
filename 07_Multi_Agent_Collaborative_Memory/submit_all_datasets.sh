#!/bin/bash
# ============================================================
# Master Submission Script for Paper 07
# Submit all datasets as separate PBS jobs
# ============================================================

echo "============================================================"
echo "  Paper 07: Submitting All Datasets"
echo "============================================================"
echo ""

PAPER_DIR="/mmfs1/scratch/minakshi.arya/LLMResearch/07_Multi_Agent_Collaborative_Memory"
cd "$PAPER_DIR"

echo "Submitting MS MARCO (12 hours, 48GB, 1 GPU)..."
qsub submit_msmarco.sh

echo "Submitting NarrativeQA (8 hours, 24GB, 1 GPU)..."
qsub submit_narrativeqa.sh

echo "Submitting Natural Questions (8 hours, 24GB, 1 GPU)..."
qsub submit_natural_questions.sh

echo "Submitting TriviaQA (8 hours, 24GB, 1 GPU)..."
qsub submit_triviaqa.sh

echo "Submitting PersonaChat (6 hours, 16GB, 1 GPU)..."
qsub submit_personachat.sh

echo ""
echo "============================================================"
echo "  All datasets submitted!"
echo "============================================================"
echo ""
echo "Monitor jobs with:"
echo "  qstat -u \$USER | grep Paper07"
echo ""
echo "Check logs in:"
echo "  $PAPER_DIR/logs/"
echo "============================================================"
