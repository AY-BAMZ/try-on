"""
Try It On – Central Configuration
Loads from environment variables with sensible defaults for EC2 g4dn.xlarge.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
UPLOAD_DIR = BASE_DIR / "uploads"
RESULTS_DIR = BASE_DIR / "results"

for d in (MODELS_DIR, UPLOAD_DIR, RESULTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ── Device ────────────────────────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

# ── Model repos on HuggingFace ────────────────────────────────────────────────
HF_IDM_VTON_REPO = "yisol/IDM-VTON"
HF_HUMAN_PARSING_REPO = "levihsu/OOTDiffusion"           # SCHP/Graphonomy ckpts
HF_DWPOSE_REPO = "yzd-v/DWPose"
HF_GROUNDING_DINO_REPO = "IDEA-Research/grounding-dino-base"
HF_SAM_REPO = "facebook/sam-vit-huge"

# ── Inference settings (1024x768 high-fidelity) ──────────────────────────────
OUTPUT_HEIGHT = 1024
OUTPUT_WIDTH = 768
NUM_INFERENCE_STEPS = int(os.getenv("VTON_STEPS", "30"))
GUIDANCE_SCALE = float(os.getenv("VTON_GUIDANCE", "2.5"))
SEED = 42

# ── S3 (optional – falls back to Base64 if not configured) ───────────────────
AWS_S3_BUCKET = os.getenv("AWS_S3_BUCKET", "")
AWS_S3_REGION = os.getenv("AWS_S3_REGION", "us-east-1")
AWS_S3_PREFIX = os.getenv("AWS_S3_PREFIX", "tryon-results/")

# ── Celery / Redis ────────────────────────────────────────────────────────────
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
USE_CELERY = os.getenv("USE_CELERY", "false").lower() == "true"

# ── Server ────────────────────────────────────────────────────────────────────
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))
WORKERS = int(os.getenv("WORKERS", "1"))       # 1 worker – T4 has 16 GB VRAM
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "*").split(",")
