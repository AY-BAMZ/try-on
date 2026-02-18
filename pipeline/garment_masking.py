"""
Garment Masking – GroundingDINO + SAM (Segment Anything)

Given a garment product image, isolate the garment from the background
with pixel-accurate borders for clean compositing.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from config import DEVICE, DTYPE, MODELS_DIR, OUTPUT_HEIGHT, OUTPUT_WIDTH

logger = logging.getLogger("tryon.garment_mask")

GDINO_DIR = MODELS_DIR / "grounding-dino"
SAM_DIR = MODELS_DIR / "sam-vit-h"


class GarmentMasker:
    """
    Two-stage garment isolation:
      1. GroundingDINO detects bounding box of "garment" / "shirt" / "clothing".
      2. SAM refines to pixel-perfect alpha mask.
    Falls back to simple background removal if models aren't available.
    """

    def __init__(
        self,
        gdino_dir: Path = GDINO_DIR,
        sam_dir: Path = SAM_DIR,
    ):
        self.gdino = None
        self.sam_predictor = None
        self._load_gdino(gdino_dir)
        self._load_sam(sam_dir)

    # ── Load GroundingDINO ────────────────────────────────────────────────
    def _load_gdino(self, model_dir: Path):
        try:
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

            self.gdino_processor = AutoProcessor.from_pretrained(str(model_dir))
            self.gdino = AutoModelForZeroShotObjectDetection.from_pretrained(
                str(model_dir), torch_dtype=DTYPE
            ).to(DEVICE)
            self.gdino.eval()
            logger.info("GroundingDINO loaded ✓")
        except Exception as exc:
            logger.warning(f"GroundingDINO unavailable: {exc}")

    # ── Load SAM ──────────────────────────────────────────────────────────
    def _load_sam(self, model_dir: Path):
        try:
            from segment_anything import SamPredictor, sam_model_registry

            ckpts = list(model_dir.glob("*.pth"))
            if not ckpts:
                logger.warning("SAM checkpoint not found.")
                return

            sam = sam_model_registry["vit_h"](checkpoint=str(ckpts[0]))
            sam.to(DEVICE)
            self.sam_predictor = SamPredictor(sam)
            logger.info("SAM (ViT-H) loaded ✓")
        except Exception as exc:
            logger.warning(f"SAM unavailable: {exc}")

    # ── Public API ────────────────────────────────────────────────────────
    @torch.inference_mode()
    def extract(self, garment_img: Image.Image) -> tuple[Image.Image, Image.Image]:
        """
        Returns:
            (garment_rgba, garment_mask)
            - garment_rgba: RGBA with background removed
            - garment_mask: L-mode binary mask (white = garment)
        """
        img_rgb = garment_img.convert("RGB").resize(
            (OUTPUT_WIDTH, OUTPUT_HEIGHT), Image.LANCZOS
        )
        img_np = np.array(img_rgb)

        # Stage 1: detect garment bbox
        bbox = self._detect_bbox(img_rgb)

        # Stage 2: segment
        if self.sam_predictor is not None and bbox is not None:
            mask = self._sam_segment(img_np, bbox)
        else:
            mask = self._fallback_mask(img_np)

        # Build RGBA
        mask_pil = Image.fromarray(mask).convert("L")
        rgba = img_rgb.copy()
        rgba.putalpha(mask_pil)

        return rgba, mask_pil

    # ── GroundingDINO detection ───────────────────────────────────────────
    def _detect_bbox(self, img: Image.Image) -> list[float] | None:
        if self.gdino is None:
            return None

        text = "a garment . a shirt . clothing . dress ."
        inputs = self.gdino_processor(images=img, text=text, return_tensors="pt").to(DEVICE)
        outputs = self.gdino(**inputs)

        results = self.gdino_processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            box_threshold=0.25,
            text_threshold=0.20,
            target_sizes=[img.size[::-1]],
        )[0]

        if len(results["boxes"]) == 0:
            return None

        # Largest detection
        areas = (results["boxes"][:, 2] - results["boxes"][:, 0]) * (
            results["boxes"][:, 3] - results["boxes"][:, 1]
        )
        best = results["boxes"][areas.argmax()].cpu().numpy()
        logger.info(f"GroundingDINO → bbox {best.tolist()}")
        return best.tolist()

    # ── SAM segmentation ─────────────────────────────────────────────────
    def _sam_segment(self, img_np: np.ndarray, bbox: list[float]) -> np.ndarray:
        self.sam_predictor.set_image(img_np)
        box_arr = np.array(bbox)[None, :]
        masks, scores, _ = self.sam_predictor.predict(
            box=box_arr,
            multimask_output=True,
        )
        best_mask = masks[scores.argmax()]
        return (best_mask * 255).astype(np.uint8)

    # ── Fallback: Otsu + morphology ───────────────────────────────────────
    @staticmethod
    def _fallback_mask(img_np: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)

        # Largest contour
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            clean = np.zeros_like(mask)
            cv2.drawContours(clean, [largest], -1, 255, -1)
            return clean
        return mask
