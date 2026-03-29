#!/bin/bash
# =============================================================================
# CCAST Cluster Venv Setup Script
# Run this ONCE on the LOGIN NODE before submitting any PBS jobs.
#
# Usage:
#   bash setup_cluster_venv.sh
#
# Creates: /mmfs1/scratch/minakshi.arya/LLMResearch/venv
# =============================================================================

set -uo pipefail

SCRATCH="/mmfs1/scratch/minakshi.arya"
BASE="${SCRATCH}/LLMResearch"
VENV="${BASE}/venv"

echo "============================================================"
echo "  CCAST Venv Setup for All 12 Papers"
echo "  Target: ${VENV}"
echo "============================================================"

# ---------------------------------------------------------------------------
# 1. Load anaconda module and get Python 3.9
# ---------------------------------------------------------------------------
module load anaconda3/2022.05 || { echo "ERROR: Failed to load anaconda3"; exit 1; }
CONDA_BASE="/mmfs1/apps/pyenvs/anaconda3-2022.05"
source "${CONDA_BASE}/etc/profile.d/conda.sh"
PYTHON="${CONDA_BASE}/bin/python"
echo "INFO: Using Python: ${PYTHON} ($(${PYTHON} --version))"

# ---------------------------------------------------------------------------
# 2. Remove old broken venv if present
# ---------------------------------------------------------------------------
if [ -d "${VENV}" ]; then
    echo "INFO: Removing existing venv at ${VENV}..."
    rm -rf "${VENV}"
fi

# ---------------------------------------------------------------------------
# 3. Create fresh venv
# ---------------------------------------------------------------------------
echo "INFO: Creating venv at ${VENV}..."
"${PYTHON}" -m venv "${VENV}"
source "${VENV}/bin/activate"
echo "INFO: Activated: $(which python) ($(python --version))"

# ---------------------------------------------------------------------------
# 4. Use /tmp for pip temp files to avoid GPFS atomic-write failures
# ---------------------------------------------------------------------------
export TMPDIR="/tmp"
mkdir -p "${SCRATCH}/tmp"

# ---------------------------------------------------------------------------
# 5. Upgrade pip
# ---------------------------------------------------------------------------
echo "INFO: Upgrading pip..."
pip install --upgrade pip --quiet

# ---------------------------------------------------------------------------
# 6. Install numpy<2.0 FIRST (must come before torch/sklearn)
# ---------------------------------------------------------------------------
echo "INFO: Installing numpy<2.0.0..."
pip install "numpy>=1.24.0,<2.0.0" --quiet

# ---------------------------------------------------------------------------
# 7. Install PyTorch with CUDA 12.1 (matches A100/A40 on CCAST)
# ---------------------------------------------------------------------------
echo "INFO: Installing PyTorch with CUDA 12.1..."
pip install "torch>=2.1.0,<2.6.0" torchvision \
    --index-url https://download.pytorch.org/whl/cu121 --quiet

# ---------------------------------------------------------------------------
# 8. Install scikit-learn (after numpy to avoid binary mismatch)
# ---------------------------------------------------------------------------
echo "INFO: Installing scikit-learn..."
pip install "scikit-learn==1.3.2" --quiet

# ---------------------------------------------------------------------------
# 9. Install all remaining packages from requirements.txt
# ---------------------------------------------------------------------------
REQ="${BASE}/requirements.txt"
if [ -f "${REQ}" ]; then
    echo "INFO: Installing from requirements.txt (excluding torch/numpy/sklearn)..."
    pip install -r "${REQ}" \
        --quiet \
        --constraint <(echo -e "numpy<2.0.0\nscikit-learn==1.3.2") \
        || echo "WARNING: Some packages may have failed — check output above"
else
    echo "WARNING: requirements.txt not found at ${REQ}, installing known packages..."
    pip install \
        "transformers>=4.30.0,<4.42.0" \
        "datasets>=2.14.0" \
        "sentence-transformers>=2.2.0,<3.0.0" \
        "faiss-cpu>=1.7.4" \
        "chromadb>=0.4.0" \
        "qdrant-client>=1.6.0" \
        "hnswlib>=0.8.0" \
        "rank-bm25>=0.2.2" \
        "openai>=1.0.0" \
        "anthropic>=0.7.0" \
        "neo4j>=5.0.0" \
        "networkx>=3.1" \
        "rouge-score>=0.1.2" \
        "nltk>=3.8.0" \
        "pyyaml>=6.0" \
        "matplotlib>=3.7.0" \
        "seaborn>=0.12.0" \
        "scipy>=1.10.0" \
        "tqdm>=4.65.0" \
        "pandas>=2.0.0" \
        "pyarrow>=12.0.0" \
        "pillow>=10.0.0" \
        "requests>=2.28.0" \
        "aiohttp>=3.8.0" \
        "psutil>=5.9.0" \
        "huggingface_hub>=0.16.0" \
        "mmh3>=4.0.0" \
        "bitarray>=2.8.0" \
        "httpx" \
        "timm>=0.9.0" \
        "opencv-python-headless>=4.8.0" \
        "scikit-image>=0.21.0" \
        --quiet || echo "WARNING: Some packages may have failed"
fi

# ---------------------------------------------------------------------------
# 10. Verify critical packages
# ---------------------------------------------------------------------------
echo ""
echo "INFO: Verifying critical packages..."
python - <<'PYEOF'
import sys

checks = [
    ("torch",          lambda m: f"torch {m.__version__} | CUDA: {m.cuda.is_available()}"),
    ("numpy",          lambda m: f"numpy {m.__version__}"),
    ("sklearn",        lambda m: f"scikit-learn {m.__version__}"),
    ("transformers",   lambda m: f"transformers {m.__version__}"),
    ("sentence_transformers", lambda m: f"sentence-transformers {m.__version__}"),
    ("faiss",          lambda m: "faiss OK"),
    ("PIL",            lambda m: f"Pillow {m.__version__}"),
    ("cv2",            lambda m: f"opencv {m.__version__}"),
]

ok = True
for name, desc in checks:
    try:
        import importlib
        m = importlib.import_module(name)
        print(f"  OK  {desc(m)}")
    except Exception as e:
        print(f"  FAIL {name}: {e}")
        ok = False

if ok:
    print("\nAll critical packages verified.")
else:
    print("\nWARNING: Some packages failed verification.")
    sys.exit(1)
PYEOF

# ---------------------------------------------------------------------------
# 11. Pre-download HuggingFace models used by all papers
# ---------------------------------------------------------------------------
echo ""
echo "INFO: Pre-caching HuggingFace models (run once to avoid compute-node download)..."
export HF_HOME="${SCRATCH}/.cache/huggingface"
export TRANSFORMERS_CACHE="${HF_HOME}"

python - <<'PYEOF'
from sentence_transformers import SentenceTransformer
import os

models = [
    "BAAI/bge-large-en-v1.5",
    "all-MiniLM-L6-v2",
]
for m in models:
    try:
        SentenceTransformer(m)
        print(f"  Cached: {m}")
    except Exception as e:
        print(f"  WARNING: Could not cache {m}: {e}")
PYEOF

echo ""
echo "============================================================"
echo "  Venv setup complete: ${VENV}"
echo "  Activate with: source ${VENV}/bin/activate"
echo "  Now submit jobs: bash submit_all_12_ccast.sh"
echo "============================================================"
