"""Local MINIMA-RoMa matcher adapter for thermal-to-DOP tracking."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import List

import cv2
import numpy as np
import torch

from utils.matching import MatchResult


class MINIMARoMaMatcher:
    name = "MINIMA-RoMa"

    def __init__(self, rotation_angles=None, seed: int = 42, **_kwargs):
        self.rotation_angles = tuple(float(a) for a in (rotation_angles or (0.0,)))
        self.seed = int(seed)
        workspace = Path(__file__).resolve().parents[4]
        minima_root = workspace / "Matching_Models" / "MINIMA"
        if str(minima_root) not in sys.path:
            sys.path.insert(0, str(minima_root))
        from MINIMA_match1 import MINIMA_Init, MINIMA_match

        previous_cwd = Path.cwd()
        try:
            os.chdir(workspace)
            self.model = MINIMA_Init("MINIMA_Roma")
        finally:
            os.chdir(previous_cwd)
        self._match_function = MINIMA_match

    @staticmethod
    def _rotate_query(image: np.ndarray, angle_deg: float):
        if abs(float(angle_deg)) < 1e-9:
            return image, None
        height, width = image.shape[:2]
        center = (width / 2.0, height / 2.0)
        matrix = cv2.getRotationMatrix2D(center, float(angle_deg), 1.0)
        cosine, sine = abs(matrix[0, 0]), abs(matrix[0, 1])
        rotated_width = int(np.ceil(height * sine + width * cosine))
        rotated_height = int(np.ceil(height * cosine + width * sine))
        matrix[0, 2] += rotated_width / 2.0 - center[0]
        matrix[1, 2] += rotated_height / 2.0 - center[1]
        rotated = cv2.warpAffine(image, matrix, (rotated_width, rotated_height))
        return rotated, cv2.invertAffineTransform(matrix)

    def match(self, query_image: np.ndarray, dop_image: np.ndarray,
              num_matches: int = 3000) -> MatchResult:
        del num_matches
        query_h, query_w = query_image.shape[:2]
        dop_h, dop_w = dop_image.shape[:2]
        candidates = []
        dop_bgr = cv2.cvtColor(dop_image, cv2.COLOR_RGB2BGR)
        for angle in self.rotation_angles:
            np.random.seed(self.seed)
            torch.manual_seed(self.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.seed)
            rotated, inverse = self._rotate_query(query_image, angle)
            points_query, points_dop, confidence = self._match_function(
                rotated,
                dop_bgr,
                self.model,
                save_path="",
                ransac_name="matches.jpg",
                need_ransac=False,
                show_matches=False,
            )
            points_query = np.asarray(points_query, dtype=np.float32).reshape(-1, 2)
            points_dop = np.asarray(points_dop, dtype=np.float32).reshape(-1, 2)
            confidence = np.asarray(confidence, dtype=np.float32).reshape(-1)
            if inverse is not None and len(points_query):
                points_query = cv2.transform(points_query[None], inverse)[0]
            valid = (
                np.isfinite(points_query).all(axis=1)
                & np.isfinite(points_dop).all(axis=1)
                & (points_query[:, 0] >= 0)
                & (points_query[:, 0] < query_w)
                & (points_query[:, 1] >= 0)
                & (points_query[:, 1] < query_h)
                & (points_dop[:, 0] >= 0)
                & (points_dop[:, 0] < dop_w)
                & (points_dop[:, 1] >= 0)
                & (points_dop[:, 1] < dop_h)
            )
            points_query, points_dop, confidence = (
                points_query[valid], points_dop[valid], confidence[valid]
            )
            top_count = min(300, len(confidence))
            score = (
                float(np.mean(np.partition(confidence, -top_count)[-top_count:]))
                if top_count
                else float("-inf")
            )
            candidates.append((score, points_query, points_dop, confidence))
        _, points_query, points_dop, confidence = max(candidates, key=lambda item: item[0])
        return MatchResult(
            kpts_query=points_query,
            kpts_dop=points_dop,
            confidences=confidence,
            query_size=(query_h, query_w),
            dop_size=(dop_h, dop_w),
        )

    def match_batch(self, query_image: np.ndarray, dop_images: List[np.ndarray],
                    num_matches_per_crop: int = 3000) -> List[MatchResult]:
        return [
            self.match(query_image, dop, num_matches=num_matches_per_crop)
            for dop in dop_images
        ]
