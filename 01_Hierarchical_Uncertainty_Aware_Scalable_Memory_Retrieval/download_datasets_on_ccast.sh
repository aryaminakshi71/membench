#!/bin/bash
# Script to download datasets on CCAST before running experiments
# This should be run once before submitting the main experiment job

set -e  # Exit on error

echo "=========================================="
echo "Downloading Datasets for Hierarchical Uncertainty-Aware Memory Retrieval"
echo "=========================================="
echo ""

# Get the directory where this script is located
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "Project directory: $SCRIPT_DIR"
echo ""

# Load required modules
module load anaconda3/2022.05 || {
    echo "ERROR: Failed to load anaconda3 module" >&2
    exit 1
}
echo "✅ Loaded anaconda3 module"

# Source conda
CONDA_BASE="/mmfs1/apps/pyenvs/anaconda3-2022.05"
echo "📦 Sourcing conda.sh from $CONDA_BASE"
source "$CONDA_BASE/etc/profile.d/conda.sh"

# Activate environment if venv exists, otherwise use base
if [ -d "venv" ]; then
    echo "📦 Activating local venv..."
    source venv/bin/activate
elif [ -d ".venv" ]; then
    echo "📦 Activating local .venv..."
    source .venv/bin/activate
else
    echo "⚠️  No local venv found, using conda base"
    conda activate base || echo "Using system Python"
    
    # Install required packages if not available
    echo "📦 Installing required packages for dataset download..."
    pip install --user \
        datasets>=2.14.0 \
        huggingface_hub>=0.16.0 \
        tqdm>=4.65.0 \
        --quiet
fi

# Check if shared_datasets directory exists at root level
SHARED_DATASETS_DIR="../../shared_datasets"
if [ ! -d "$SHARED_DATASETS_DIR" ]; then
    echo "⚠️  shared_datasets directory not found at root level"
    echo "   Creating it and downloading datasets there..."
    mkdir -p "$SHARED_DATASETS_DIR"
fi

echo ""
echo "=========================================="
echo "Starting Shared Dataset Download"
echo "=========================================="
echo ""

# Change to shared_datasets directory and run download script
cd "$SHARED_DATASETS_DIR" || {
    echo "ERROR: Cannot cd to shared_datasets directory" >&2
    exit 1
}

# Try the focused download script first (only required datasets)
if [ -f "download_required_datasets.py" ]; then
    echo "Running download_required_datasets.py (focused on required datasets)..."
    python download_required_datasets.py
    DOWNLOAD_EXIT_CODE=$?
    
    if [ $DOWNLOAD_EXIT_CODE -eq 0 ]; then
        echo ""
        echo "=========================================="
        echo "✅ Required datasets download completed!"
        echo "=========================================="
        echo ""
        echo "Next steps:"
        echo "  1. Verify datasets are in the dataset/ directory"
        echo "  2. Submit the main experiment job: qsub ../submit_ccast.pbs"
        echo ""
        exit 0
    else
        echo ""
        echo "⚠️  Some datasets may have failed. Trying fallback method..."
        echo ""
    fi
fi

# Fallback to original download script if focused one doesn't exist
if [ -f "download_datasets.py" ]; then
    echo "Running download_datasets.py (fallback)..."
    python download_datasets.py
    DOWNLOAD_EXIT_CODE=$?
    
    if [ $DOWNLOAD_EXIT_CODE -eq 0 ]; then
        echo ""
        echo "=========================================="
        echo "✅ Dataset download completed successfully!"
        echo "=========================================="
        echo ""
        echo "Next steps:"
        echo "  1. Verify datasets are in the dataset/ directory"
        echo "  2. Submit the main experiment job: qsub ../submit_ccast.pbs"
        echo ""
    else
        echo ""
        echo "=========================================="
        echo "⚠️  Dataset download completed with warnings"
        echo "=========================================="
        echo ""
        echo "Some datasets may require manual download."
        echo "Check the output above for details."
        echo ""
        exit 0  # Don't fail - some datasets may be optional
    fi
else
    echo "❌ ERROR: Neither download script found!" >&2
    echo "   Expected: download_required_datasets.py or download_datasets.py" >&2
    exit 1
fi
