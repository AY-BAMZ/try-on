"""
Pose Estimation – DWPose (ONNX Runtime, GPU-accelerated)

Maps the user's skeletal structure (18 body keypoints + 68 face landmarks
+ 42 hand keypoints) used for warp alignment.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from config import MODELS_DIR

logger = logging.getLogger("tryon.pose")

DWPOSE_DIR = MODELS_DIR / "dwpose"


class PoseEstimator:
    """
    DWPose wrapper via ONNX Runtime.
    Two stages: YOLOv8-based person detection → top-down pose regression.
    """

    def __init__(self, model_dir: Path = DWPOSE_DIR):
        import onnxruntime as ort

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        det_files = sorted(model_dir.glob("*det*.onnx"))
        pose_files = sorted(model_dir.glob("*pose*.onnx"))

        if not det_files or not pose_files:
            raise FileNotFoundError(
                f"DWPose ONNX models not found in {model_dir}. "
                "Run setup.sh to download them."
            )

        self.det = ort.InferenceSession(str(det_files[0]), providers=providers)
        self.pose = ort.InferenceSession(str(pose_files[0]), providers=providers)
        logger.info("DWPose estimator loaded ✓")

    # ── Public API ────────────────────────────────────────────────────────
    def estimate(self, img_bgr: np.ndarray) -> dict:
        """
        Returns:
            {
                "keypoints": np.ndarray (N, K, 3),  # x, y, conf
                "bbox": list[float],                 # x1, y1, x2, y2
                "shape": tuple[int, int],            # original H, W
            }
        """
        h, w = img_bgr.shape[:2]

        # ── Stage 1: detect persons ───────────────────────────────────────
        det_in = self._prep_det(img_bgr)
        det_out = self.det.run(None, {self.det.get_inputs()[0].name: det_in})
        bboxes = self._decode_bboxes(det_out, h, w)

        if len(bboxes) == 0:
            return {"keypoints": np.empty((0,)), "bbox": [], "shape": (h, w)}

        # Take person with biggest area
        areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in bboxes]
        best = bboxes[int(np.argmax(areas))]
        x1, y1, x2, y2 = [int(v) for v in best]
        crop = img_bgr[max(y1, 0):y2, max(x1, 0):x2]

        # ── Stage 2: pose on crop ─────────────────────────────────────────
        pose_in = self._prep_pose(crop)
        pose_out = self.pose.run(None, {self.pose.get_inputs()[0].name: pose_in})
        kps = pose_out[0]  # (1, K, 3) or similar

        return {
            "keypoints": kps,
            "bbox": [float(x1), float(y1), float(x2), float(y2)],
            "shape": (h, w),
        }

    # ── DensePose-style render (for conditioning) ─────────────────────────
    def render_pose_map(self, kps: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
        """Draw keypoints+limbs on a blank canvas → used as control signal."""
        h, w = shape
        canvas = np.zeros((h, w, 3), dtype=np.uint8)

        if kps.size == 0:
            return canvas

        # COCO limb connections
        limbs = [
            (0, 1), (0, 2), (1, 3), (2, 4),  # head
            (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),  # arms
            (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),  # legs
        ]

        pts = kps[0] if kps.ndim == 3 else kps
        for idx, (x, y, *rest) in enumerate(pts[:17]):
            conf = rest[0] if rest else 1.0
            if conf > 0.3:
                cv2.circle(canvas, (int(x), int(y)), 4, (0, 255, 0), -1)

        for i, j in limbs:
            if i < len(pts) and j < len(pts):
                pi, pj = pts[i], pts[j]
                ci = pi[2] if len(pi) > 2 else 1.0
                cj = pj[2] if len(pj) > 2 else 1.0
                if ci > 0.3 and cj > 0.3:
                    cv2.line(
                        canvas,
                        (int(pi[0]), int(pi[1])),
                        (int(pj[0]), int(pj[1])),
                        (255, 0, 0),
                        2,
                    )

        return canvas

    # ── Preprocessing helpers ─────────────────────────────────────────────
    @staticmethod
    def _prep_det(img: np.ndarray) -> np.ndarray:
        x = cv2.resize(img, (640, 640)).astype(np.float32)
        x = x.transpose(2, 0, 1)[None] / 255.0
        return x

    @staticmethod
    def _prep_pose(crop: np.ndarray) -> np.ndarray:
        x = cv2.resize(crop, (288, 384)).astype(np.float32)
        x = x.transpose(2, 0, 1)[None] / 255.0
        return x

    @staticmethod
    def _decode_bboxes(det_out, orig_h: int, orig_w: int) -> list:
        raw = det_out[0]
        if raw.ndim == 3:
            raw = raw[0]
        if raw.shape[0] == 0:
            return []
        sx, sy = orig_w / 640, orig_h / 640
        boxes = []
        for row in raw:
            x1, y1, x2, y2 = row[:4]
            conf = row[4] if len(row) > 4 else 1.0
            if conf > 0.5:
                boxes.append([x1 * sx, y1 * sy, x2 * sx, y2 * sy])
        return boxes
