"""
Geometric Warping – TPS (Thin Plate Spline) & Attention-based

Warps the garment image to align with the person's body shape
before the diffusion model refines it.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from config import DEVICE, DTYPE, OUTPUT_HEIGHT, OUTPUT_WIDTH

logger = logging.getLogger("tryon.warp")


class TPSWarper:
    """
    Thin-Plate-Spline warping using keypoint correspondences.
    Maps garment control points → person body control points
    for geometric pre-alignment before diffusion refinement.
    """

    def __init__(self):
        pass

    def warp(
        self,
        garment_img: Image.Image,
        garment_mask: Image.Image,
        person_keypoints: np.ndarray | None,
        person_mask: Image.Image,
    ) -> tuple[Image.Image, Image.Image]:
        """
        Returns (warped_garment, warped_mask) aligned to the person's torso.
        """
        garment_np = np.array(garment_img.resize((OUTPUT_WIDTH, OUTPUT_HEIGHT)))
        mask_np = np.array(garment_mask.resize((OUTPUT_WIDTH, OUTPUT_HEIGHT)))
        person_mask_np = np.array(person_mask.resize((OUTPUT_WIDTH, OUTPUT_HEIGHT)))

        # Derive control points from masks
        src_pts = self._mask_control_points(mask_np)
        dst_pts = self._mask_control_points(person_mask_np)

        if src_pts is None or dst_pts is None or len(src_pts) < 4 or len(dst_pts) < 4:
            logger.warning("Insufficient control points → skipping warp, using affine.")
            return self._affine_fallback(garment_np, mask_np, person_mask_np)

        # Match number of points
        n = min(len(src_pts), len(dst_pts))
        src_pts = src_pts[:n].astype(np.float32)
        dst_pts = dst_pts[:n].astype(np.float32)

        # TPS warp using OpenCV
        tps = cv2.createThinPlateSplineShapeTransformer()
        src_pts_cv = src_pts.reshape(1, -1, 2)
        dst_pts_cv = dst_pts.reshape(1, -1, 2)

        matches = [cv2.DMatch(i, i, 0) for i in range(n)]
        tps.estimateTransformation(dst_pts_cv, src_pts_cv, matches)

        warped = tps.warpImage(garment_np)
        warped_mask = tps.warpImage(mask_np)

        return (
            Image.fromarray(warped).convert("RGB"),
            Image.fromarray(warped_mask).convert("L"),
        )

    # ── Attention-based warp (learned, for future use) ────────────────────
    @staticmethod
    @torch.inference_mode()
    def attention_warp(
        garment_features: torch.Tensor,
        person_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Cross-attention feature warping:
        Q = person features, K/V = garment features.
        Used inside the diffusion UNet for implicit geometric transfer.
        """
        B, C, H, W = garment_features.shape
        q = person_features.view(B, C, -1).permute(0, 2, 1)   # (B, HW, C)
        k = garment_features.view(B, C, -1).permute(0, 2, 1)  # (B, HW, C)
        v = k.clone()

        scale = C ** -0.5
        attn = torch.matmul(q, k.transpose(-1, -2)) * scale
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).permute(0, 2, 1).view(B, C, H, W)
        return out

    # ── Helpers ───────────────────────────────────────────────────────────
    @staticmethod
    def _mask_control_points(mask: np.ndarray, n_points: int = 12) -> np.ndarray | None:
        """Extract N evenly-spaced contour points from a binary mask."""
        if mask.ndim == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_RGB2GRAY)
        _, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return None
        contour = max(contours, key=cv2.contourArea).squeeze()
        if contour.ndim != 2:
            return None
        indices = np.linspace(0, len(contour) - 1, n_points, dtype=int)
        return contour[indices].astype(np.float32)

    @staticmethod
    def _affine_fallback(
        garment_np: np.ndarray,
        mask_np: np.ndarray,
        person_mask_np: np.ndarray,
    ) -> tuple[Image.Image, Image.Image]:
        """Simple affine transform fitting garment bbox → person bbox."""
        def bbox(m):
            pts = cv2.findNonZero(m if m.ndim == 2 else cv2.cvtColor(m, cv2.COLOR_RGB2GRAY))
            if pts is None:
                return (0, 0, m.shape[1], m.shape[0])
            return cv2.boundingRect(pts)

        sx, sy, sw, sh = bbox(mask_np)
        dx, dy, dw, dh = bbox(person_mask_np)

        src_tri = np.float32([[sx, sy], [sx + sw, sy], [sx + sw // 2, sy + sh]])
        dst_tri = np.float32([[dx, dy], [dx + dw, dy], [dx + dw // 2, dy + dh]])

        M = cv2.getAffineTransform(src_tri, dst_tri)
        warped = cv2.warpAffine(garment_np, M, (OUTPUT_WIDTH, OUTPUT_HEIGHT))
        warped_m = cv2.warpAffine(mask_np, M, (OUTPUT_WIDTH, OUTPUT_HEIGHT))

        return (
            Image.fromarray(warped).convert("RGB"),
            Image.fromarray(warped_m).convert("L"),
        )
