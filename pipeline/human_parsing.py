"""
Human Parsing – Graphonomy / SCHP segmentation
Produces a per-pixel label map for the person image so we know exactly
where the upper-body garment region is.

Labels (ATR / LIP convention):
  0  Background    5  Upper-clothes   10 Socks
  1  Hat           6  Dress           11 Left-shoe
  2  Hair          7  Coat            12 Right-shoe
  3  Sunglasses    8  Left-arm        13 Face
  4  Pants         9  Right-arm       14 Scarf
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from config import DEVICE, DTYPE, MODELS_DIR, OUTPUT_HEIGHT, OUTPUT_WIDTH

logger = logging.getLogger("tryon.parsing")

PARSE_DIR = MODELS_DIR / "humanparsing" / "checkpoints" / "humanparsing"

# Label ids that correspond to upper-body garments
UPPER_GARMENT_LABELS = {5, 6, 7}  # upper-clothes, dress, coat


class HumanParser:
    """
    Segments a person image into body-part labels.
    Falls back to GrabCut if neural weights are unavailable.
    """

    def __init__(self, model_dir: Path = PARSE_DIR):
        self.model_dir = model_dir
        self.net = None
        self._load()

    # ── Load ──────────────────────────────────────────────────────────────
    def _load(self):
        ckpts = list(self.model_dir.glob("*.pth")) if self.model_dir.exists() else []
        if not ckpts:
            logger.warning("No human-parsing .pth found → using GrabCut fallback.")
            return

        try:
            state = torch.load(ckpts[0], map_location=DEVICE, weights_only=False)
            if isinstance(state, dict) and "state_dict" in state:
                # Some checkpoints wrap inside a dict
                state = state["state_dict"]
            # If the checkpoint is a full model (not just state_dict)
            if hasattr(state, "eval"):
                self.net = state.to(DEVICE).eval()
            else:
                logger.warning("Checkpoint is a state_dict; need model arch. Using fallback.")
        except Exception as exc:
            logger.warning(f"Failed to load parsing model: {exc}. Using fallback.")

    @property
    def ready(self) -> bool:
        return self.net is not None

    # ── Inference ─────────────────────────────────────────────────────────
    @torch.inference_mode()
    def parse(self, person_img: Image.Image) -> np.ndarray:
        """Return an (H, W) label map at OUTPUT resolution."""
        img = person_img.resize((OUTPUT_WIDTH, OUTPUT_HEIGHT), Image.LANCZOS)
        arr = np.array(img).astype(np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(DEVICE, dtype=DTYPE)

        if self.net is not None:
            out = self.net(tensor)
            if isinstance(out, (list, tuple)):
                out = out[0]
            labels = out.argmax(dim=1).squeeze(0).cpu().numpy()
        else:
            # fallback – won't have real labels
            labels = np.zeros((OUTPUT_HEIGHT, OUTPUT_WIDTH), dtype=np.int64)
        return labels

    # ── Mask extraction ───────────────────────────────────────────────────
    def garment_mask(self, person_img: Image.Image) -> Image.Image:
        """Binary mask: white = upper garment region to inpaint."""
        if self.net is not None:
            labels = self.parse(person_img)
            mask = np.isin(labels, list(UPPER_GARMENT_LABELS)).astype(np.uint8) * 255
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (12, 12))
            mask = cv2.dilate(mask, kernel, iterations=2)
            return Image.fromarray(mask).convert("L")

        return self._grabcut_mask(person_img)

    # ── GrabCut fallback ──────────────────────────────────────────────────
    @staticmethod
    def _grabcut_mask(person_img: Image.Image) -> Image.Image:
        """Upper-body segmentation using OpenCV GrabCut."""
        img_np = np.array(person_img.resize((OUTPUT_WIDTH, OUTPUT_HEIGHT)))
        h, w = img_np.shape[:2]

        mask = np.zeros((h, w), np.uint8)
        rect = (int(w * 0.12), int(h * 0.05), int(w * 0.76), int(h * 0.65))
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)

        cv2.grabCut(img_np, mask, rect, bgd, fgd, 7, cv2.GC_INIT_WITH_RECT)
        binary = np.where((mask == 2) | (mask == 0), 0, 255).astype("uint8")

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        binary = cv2.dilate(binary, kernel, iterations=2)
        return Image.fromarray(binary).convert("L")
