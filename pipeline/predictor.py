"""
predictor.py – Main inference orchestrator

Takes a 1024×768 person image and a garment image, runs the full pipeline:
  1. Human Parsing  → garment region mask
  2. Pose Estimation → skeletal keypoints
  3. Garment Masking → isolated garment (GroundingDINO + SAM)
  4. TPS Warp        → geometric pre-alignment
  5. Diffusion UNet  → final "worn" image with shadows & drapes

Optimised for FP16 on NVIDIA T4 / A10G.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from PIL import Image

from config import DEVICE, OUTPUT_HEIGHT, OUTPUT_WIDTH

logger = logging.getLogger("tryon.predictor")


@dataclass
class TryOnResult:
    image: Image.Image
    elapsed: float
    resolution: str
    stages: dict[str, float]


class TryOnPredictor:
    """
    Singleton orchestrator – initialised once at server startup.
    Thread-safe when called from a single worker (GPU serialised).
    """

    def __init__(self):
        self.parser = None
        self.pose = None
        self.garment_masker = None
        self.warper = None
        self.diffusion = None
        self._loaded = False

    # ── Lazy loader (called from FastAPI lifespan) ────────────────────────
    def load(self):
        if self._loaded:
            return

        logger.info("Loading all pipeline components …")

        from pipeline.human_parsing import HumanParser
        from pipeline.pose_estimation import PoseEstimator
        from pipeline.garment_masking import GarmentMasker
        from pipeline.warping import TPSWarper
        from pipeline.diffusion_unet import DiffusionTryOn

        self.parser = HumanParser()
        logger.info("  ✓ Human parser")

        try:
            self.pose = PoseEstimator()
            logger.info("  ✓ Pose estimator")
        except FileNotFoundError as e:
            logger.warning(f"  ⚠ Pose estimator unavailable: {e}")
            self.pose = None

        self.garment_masker = GarmentMasker()
        logger.info("  ✓ Garment masker (GroundingDINO + SAM)")

        self.warper = TPSWarper()
        logger.info("  ✓ TPS warper")

        self.diffusion = DiffusionTryOn()
        logger.info("  ✓ Diffusion UNet")

        self._loaded = True
        logger.info("All pipeline components loaded 🚀")

    # ── Main predict ──────────────────────────────────────────────────────
    @torch.inference_mode()
    def predict(
        self,
        person_img: Image.Image,
        garment_img: Image.Image,
    ) -> TryOnResult:
        """
        End-to-end virtual try-on inference.

        Args:
            person_img: Full-body photo (any size – resized internally to 768×1024)
            garment_img: Product shot of garment (any size)

        Returns:
            TryOnResult with the composited image and timing info
        """
        assert self._loaded, "Call predictor.load() first"

        t0 = time.time()
        timings: dict[str, float] = {}

        # ── 1. Resize inputs ──────────────────────────────────────────────
        person = person_img.convert("RGB").resize(
            (OUTPUT_WIDTH, OUTPUT_HEIGHT), Image.LANCZOS
        )
        garment = garment_img.convert("RGB").resize(
            (OUTPUT_WIDTH, OUTPUT_HEIGHT), Image.LANCZOS
        )

        # ── 2. Human parsing → upper-body garment mask ───────────────────
        t = time.time()
        person_mask = self.parser.garment_mask(person)
        timings["human_parsing"] = round(time.time() - t, 3)
        logger.info(f"  [1] Human parsing: {timings['human_parsing']}s")

        # ── 3. Pose estimation ────────────────────────────────────────────
        pose_data = None
        pose_map = None
        if self.pose is not None:
            t = time.time()
            try:
                person_bgr = cv2.cvtColor(np.array(person), cv2.COLOR_RGB2BGR)
                pose_data = self.pose.estimate(person_bgr)
                pose_canvas = self.pose.render_pose_map(
                    pose_data["keypoints"], pose_data["shape"]
                )
                pose_map = Image.fromarray(pose_canvas).convert("RGB")
            except Exception as exc:
                logger.warning(f"  Pose estimation failed: {exc}")
            timings["pose_estimation"] = round(time.time() - t, 3)
            logger.info(f"  [2] Pose estimation: {timings['pose_estimation']}s")

        # ── 4. Garment masking (GroundingDINO + SAM) ──────────────────────
        t = time.time()
        garment_rgba, garment_alpha = self.garment_masker.extract(garment)
        timings["garment_masking"] = round(time.time() - t, 3)
        logger.info(f"  [3] Garment masking: {timings['garment_masking']}s")

        # ── 5. TPS geometric warp ─────────────────────────────────────────
        t = time.time()
        person_kps = pose_data["keypoints"] if pose_data else None
        warped_garment, warped_mask = self.warper.warp(
            garment_img=garment,
            garment_mask=garment_alpha,
            person_keypoints=person_kps,
            person_mask=person_mask,
        )
        timings["warping"] = round(time.time() - t, 3)
        logger.info(f"  [4] TPS warp: {timings['warping']}s")

        # ── 6. Diffusion inpainting ───────────────────────────────────────
        t = time.time()
        result_img = self.diffusion.generate(
            person_img=person,
            garment_img=garment,
            inpaint_mask=person_mask,
            warped_garment=warped_garment,
            pose_map=pose_map,
        )
        timings["diffusion"] = round(time.time() - t, 3)
        logger.info(f"  [5] Diffusion: {timings['diffusion']}s")

        total = round(time.time() - t0, 2)
        logger.info(f"  Total: {total}s")

        return TryOnResult(
            image=result_img,
            elapsed=total,
            resolution=f"{OUTPUT_WIDTH}x{OUTPUT_HEIGHT}",
            stages=timings,
        )

    # ── Cleanup ───────────────────────────────────────────────────────────
    def unload(self):
        del self.parser, self.pose, self.garment_masker, self.warper, self.diffusion
        torch.cuda.empty_cache()
        self._loaded = False
        logger.info("Pipeline unloaded, GPU memory released.")


# Global singleton
predictor = TryOnPredictor()
