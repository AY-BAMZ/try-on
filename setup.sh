#!/usr/bin/env bash
# ============================================================
#  Try It On – EC2 Server Setup
#  Target: Ubuntu 22.04 · g4dn.xlarge · NVIDIA T4 · CUDA 12.x
# ============================================================
set -euo pipefail

echo "======================================"
echo "  Try It On – Environment Setup"
echo "======================================"

# ── 1. System packages ───────────────────────────────────────────────────────
echo "[1/7] System packages …"
sudo apt-get update -y && sudo apt-get install -y \
    git wget curl unzip \
    python3.10 python3.10-venv python3-pip \
    libgl1-mesa-glx libglib2.0-0 ffmpeg \
    nodejs npm redis-server

sudo systemctl enable --now redis-server
sudo npm install -g pm2

# ── 2. NVIDIA / CUDA check ───────────────────────────────────────────────────
echo "[2/7] Checking NVIDIA drivers …"
if ! command -v nvidia-smi &>/dev/null; then
    echo "❌ nvidia-smi not found. Install drivers first:"
    echo "   sudo apt install -y nvidia-driver-535"
    exit 1
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "CUDA OK ✓"

# ── 3. Python venv ───────────────────────────────────────────────────────────
echo "[3/7] Creating virtual environment …"
cd "$(dirname "$0")"
PROJECT_DIR="$(pwd)"

python3.10 -m venv venv
source venv/bin/activate
pip install --upgrade pip setuptools wheel

# ── 4. PyTorch CUDA 12.1 ─────────────────────────────────────────────────────
echo "[4/7] Installing PyTorch (CUDA 12.1) …"
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available!'; print(f'PyTorch {torch.__version__} – CUDA ✓')"

# ── 5. Python deps ───────────────────────────────────────────────────────────
echo "[5/7] Installing Python packages …"
pip install -r requirements.txt

# ── 6. Model weights from HuggingFace ────────────────────────────────────────
echo "[6/7] Downloading model weights (~15 GB) …"
python - <<'PYEOF'
import os, sys
from pathlib import Path
from huggingface_hub import snapshot_download

MODELS = Path("models")
MODELS.mkdir(exist_ok=True)

downloads = [
    # IDM-VTON main pipeline
    ("yisol/IDM-VTON",           MODELS / "idm-vton",  None,                               ["*.md","*.txt",".git*"]),
    # Human Parsing (Graphonomy/SCHP)
    ("levihsu/OOTDiffusion",     MODELS / "humanparsing", ["checkpoints/humanparsing/*"],  None),
    # DWPose (OpenPose alternative)
    ("yzd-v/DWPose",             MODELS / "dwpose",    None,                               ["*.md",".git*"]),
    # GroundingDINO  (garment masking)
    ("IDEA-Research/grounding-dino-base", MODELS / "grounding-dino", None,                 ["*.md",".git*"]),
    # SAM ViT-H (segment anything)
    ("facebook/sam-vit-huge",    MODELS / "sam-vit-h",  None,                              ["*.md",".git*"]),
]

for repo_id, local_dir, allow, ignore in downloads:
    print(f"\n→ {repo_id}")
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(local_dir),
        allow_patterns=allow,
        ignore_patterns=ignore,
    )

print("\n✅ All model weights downloaded.")
PYEOF

# ── 7. Verify ────────────────────────────────────────────────────────────────
echo "[7/7] Quick sanity check …"
python -c "
import torch, diffusers, transformers
print(f'diffusers  {diffusers.__version__}')
print(f'transformers {transformers.__version__}')
print(f'GPU: {torch.cuda.get_device_name(0)}')
"

echo ""
echo "============================================"
echo "  ✅ Setup complete!"
echo ""
echo "  Activate:  source venv/bin/activate"
echo "  Run dev:   uvicorn main:app --host 0.0.0.0 --port 8000 --reload"
echo "  Run prod:  pm2 start ecosystem.config.json"
echo "============================================"
