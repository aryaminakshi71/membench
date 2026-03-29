#!/bin/bash
# ============================================================
# UNIFIED MASTER SUBMISSION SCRIPT
# Papers 02 & 07 - All Datasets
# ============================================================

set -e  # Exit on error

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo "============================================================"
echo "  UNIFIED SUBMISSION: Papers 02 & 07 - All Datasets"
echo "============================================================"
echo ""

# Configuration
PAPER02_DIR="/mmfs1/scratch/minakshi.arya/LLMResearch/02_Contrastive_Forgetting_Fidelity_Compression"
PAPER07_DIR="/mmfs1/scratch/minakshi.arya/LLMResearch/07_Multi_Agent_Collaborative_Memory"

# Parse command line arguments
DRY_RUN=false
SUBMIT_PAPER02=false
SUBMIT_PAPER07=false
PRIORITY_ONLY=false

usage() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  --paper02          Submit only Paper 02 (Contrastive Forgetting)"
    echo "  --paper07          Submit only Paper 07 (Multi-Agent)"
    echo "  --both             Submit both papers (default)"
    echo "  --priority         Submit only priority datasets (TriviaQA, MS MARCO)"
    echo "  --all              Submit all datasets for selected papers"
    echo "  --dry-run          Show what would be submitted without actually submitting"
    echo "  --help             Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0 --both --priority       # Submit priority datasets for both papers"
    echo "  $0 --paper02 --all        # Submit all 5 datasets for Paper 02"
    echo "  $0 --paper07 --priority    # Submit MS MARCO only for Paper 07"
    echo "  $0 --both --all --dry-run # Preview all submissions without submitting"
    exit 1
}

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --paper02)
            SUBMIT_PAPER02=true
            shift
            ;;
        --paper07)
            SUBMIT_PAPER07=true
            shift
            ;;
        --both)
            SUBMIT_PAPER02=true
            SUBMIT_PAPER07=true
            shift
            ;;
        --priority)
            PRIORITY_ONLY=true
            shift
            ;;
        --all)
            PRIORITY_ONLY=false
            shift
            ;;
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        --help)
            usage
            ;;
        *)
            echo "Unknown option: $1"
            usage
            ;;
    esac
done

# Default to both papers if none specified
if [[ "$SUBMIT_PAPER02" == "false" && "$SUBMIT_PAPER07" == "false" ]]; then
    SUBMIT_PAPER02=true
    SUBMIT_PAPER07=true
fi

# Function to submit a job
submit_job() {
    local script_path=$1
    local job_name=$2
    
    if [[ "$DRY_RUN" == "true" ]]; then
        echo -e "${BLUE}[DRY-RUN] Would submit: $job_name${NC}"
        echo "  Script: $script_path"
        return 0
    fi
    
    if [[ -f "$script_path" ]]; then
        echo -e "${GREEN}Submitting: $job_name${NC}"
        qsub "$script_path"
        if [[ $? -eq 0 ]]; then
            echo -e "${GREEN}  ✓ Submitted successfully${NC}"
        else
            echo -e "${RED}  ✗ Failed to submit${NC}"
            return 1
        fi
    else
        echo -e "${RED}Script not found: $script_path${NC}"
        return 1
    fi
}

# Track submitted jobs
SUBMITTED_JOBS=()
TOTAL_JOBS=0

# Submit Paper 02 jobs
if [[ "$SUBMIT_PAPER02" == "true" ]]; then
    echo -e "${YELLOW}Paper 02: Contrastive Forgetting Fidelity Compression${NC}"
    echo "============================================================"
    
    cd "$PAPER02_DIR"
    
    # Priority datasets (were in original .o files)
    if [[ "$PRIORITY_ONLY" == "true" ]]; then
        echo -e "${YELLOW}Submitting priority datasets only...${NC}"
        
        submit_job "$PAPER02_DIR/submit_triviaqa.sh" "Paper02 - TriviaQA"
        if [[ $? -eq 0 ]]; then
            SUBMITTED_JOBS+=("Paper02_TriviaQA")
            ((TOTAL_JOBS++))
        fi
        
        submit_job "$PAPER02_DIR/submit_msmarco.sh" "Paper02 - MS MARCO"
        if [[ $? -eq 0 ]]; then
            SUBMITTED_JOBS+=("Paper02_MSMARCO")
            ((TOTAL_JOBS++))
        fi
    else
        echo -e "${YELLOW}Submitting all 5 datasets...${NC}"
        
        submit_job "$PAPER02_DIR/submit_triviaqa.sh" "Paper02 - TriviaQA"
        if [[ $? -eq 0 ]]; then
            SUBMITTED_JOBS+=("Paper02_TriviaQA")
            ((TOTAL_JOBS++))
        fi
        
        submit_job "$PAPER02_DIR/submit_msmarco.sh" "Paper02 - MS MARCO"
        if [[ $? -eq 0 ]]; then
            SUBMITTED_JOBS+=("Paper02_MSMARCO")
            ((TOTAL_JOBS++))
        fi
        
        submit_job "$PAPER02_DIR/submit_narrativeqa.sh" "Paper02 - NarrativeQA"
        if [[ $? -eq 0 ]]; then
            SUBMITTED_JOBS+=("Paper02_NarrativeQA")
            ((TOTAL_JOBS++))
        fi
        
        submit_job "$PAPER02_DIR/submit_natural_questions.sh" "Paper02 - Natural Questions"
        if [[ $? -eq 0 ]]; then
            SUBMITTED_JOBS+=("Paper02_NaturalQ")
            ((TOTAL_JOBS++))
        fi
        
        submit_job "$PAPER02_DIR/submit_personachat.sh" "Paper02 - PersonaChat"
        if [[ $? -eq 0 ]]; then
            SUBMITTED_JOBS+=("Paper02_PersonaChat")
            ((TOTAL_JOBS++))
        fi
    fi
    echo ""
fi

# Submit Paper 07 jobs
if [[ "$SUBMIT_PAPER07" == "true" ]]; then
    echo -e "${YELLOW}Paper 07: Multi-Agent Collaborative Memory${NC}"
    echo "============================================================"
    
    cd "$PAPER07_DIR"
    
    # Priority dataset (was in original .o file)
    if [[ "$PRIORITY_ONLY" == "true" ]]; then
        echo -e "${YELLOW}Submitting priority dataset only...${NC}"
        
        submit_job "$PAPER07_DIR/submit_msmarco.sh" "Paper07 - MS MARCO"
        if [[ $? -eq 0 ]]; then
            SUBMITTED_JOBS+=("Paper07_MSMARCO")
            ((TOTAL_JOBS++))
        fi
    else
        echo -e "${YELLOW}Submitting all 5 datasets...${NC}"
        
        submit_job "$PAPER07_DIR/submit_msmarco.sh" "Paper07 - MS MARCO"
        if [[ $? -eq 0 ]]; then
            SUBMITTED_JOBS+=("Paper07_MSMARCO")
            ((TOTAL_JOBS++))
        fi
        
        submit_job "$PAPER07_DIR/submit_narrativeqa.sh" "Paper07 - NarrativeQA"
        if [[ $? -eq 0 ]]; then
            SUBMITTED_JOBS+=("Paper07_NarrativeQA")
            ((TOTAL_JOBS++))
        fi
        
        submit_job "$PAPER07_DIR/submit_natural_questions.sh" "Paper07 - Natural Questions"
        if [[ $? -eq 0 ]]; then
            SUBMITTED_JOBS+=("Paper07_NaturalQ")
            ((TOTAL_JOBS++))
        fi
        
        submit_job "$PAPER07_DIR/submit_triviaqa.sh" "Paper07 - TriviaQA"
        if [[ $? -eq 0 ]]; then
            SUBMITTED_JOBS+=("Paper07_TriviaQA")
            ((TOTAL_JOBS++))
        fi
        
        submit_job "$PAPER07_DIR/submit_personachat.sh" "Paper07 - PersonaChat"
        if [[ $? -eq 0 ]]; then
            SUBMITTED_JOBS+=("Paper07_PersonaChat")
            ((TOTAL_JOBS++))
        fi
    fi
    echo ""
fi

# Summary
echo "============================================================"
echo "  SUBMISSION SUMMARY"
echo "============================================================"

if [[ "$DRY_RUN" == "true" ]]; then
    echo -e "${BLUE}DRY RUN COMPLETE - No jobs were actually submitted${NC}"
    echo "Would have submitted $TOTAL_JOBS jobs"
else
    echo -e "${GREEN}Successfully submitted $TOTAL_JOBS jobs${NC}"
fi

echo ""
echo "Submitted jobs:"
for job in "${SUBMITTED_JOBS[@]}"; do
    echo "  ✓ $job"
done

echo ""
echo "============================================================"
echo "  MONITORING COMMANDS"
echo "============================================================"
echo ""
echo "Check all your jobs:"
echo "  qstat -u \$USER"
echo ""
echo "Check Paper 02 jobs:"
echo "  qstat -u \$USER | grep Paper02"
echo ""
echo "Check Paper 07 jobs:"
echo "  qstat -u \$USER | grep Paper07"
echo ""
echo "View job logs (replace JOBID):"
echo "  tail -f $PAPER02_DIR/logs/*.o<JOBID>"
echo "  tail -f $PAPER07_DIR/logs/*.o<JOBID>"
echo ""
echo "Cancel all jobs:"
echo "  qselect -u \$USER -N 'Paper02_*|Paper07_*' | xargs qdel"
echo "============================================================"
