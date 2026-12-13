from __future__ import annotations

import numpy as np


def camera_centers(extrinsics: np.ndarray) -> np.ndarray:
    matrices = np.asarray(extrinsics, dtype=np.float64)
    rotation = matrices[:, :3, :3]
    translation = matrices[:, :3, 3]
    return -np.einsum("nij,nj->ni", np.transpose(rotation, (0, 2, 1)), translation)


def estimate_first_window_ground_height(
    points_xyz: np.ndarray,
    point_confidence: np.ndarray,
    extrinsics: np.ndarray,
    confidence_percentile: float = 2.0,
    seed: int = 42,
) -> dict[str, object]:
    """Estimate first-camera height in VGGT units using ScalLoc's plane fit."""
    points = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
    confidence = np.asarray(point_confidence, dtype=np.float64).reshape(-1)
    valid = np.isfinite(points).all(axis=1) & np.isfinite(confidence)
    if int(valid.sum()) < 100:
        raise ValueError("Too few valid VGGT points for ground-plane estimation")
    threshold_confidence = float(np.percentile(confidence[valid], confidence_percentile))
    points = points[valid & (confidence >= threshold_confidence)]

    rng = np.random.default_rng(seed)
    if len(points) > 60_000:
        points = points[rng.choice(len(points), 60_000, replace=False)]
    lower, upper = np.percentile(points, [5, 95], axis=0)
    scene_span = float(np.linalg.norm(upper - lower))
    threshold = max(1e-4, 0.006 * scene_span)
    best_mask = None
    best_count = -1
    for _ in range(420):
        p0, p1, p2 = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(p1 - p0, p2 - p0)
        norm = float(np.linalg.norm(normal))
        if norm < 1e-9:
            continue
        normal /= norm
        distance = np.abs(points @ normal - float(normal @ p0))
        mask = distance <= threshold
        count = int(mask.sum())
        if count > best_count:
            best_count = count
            best_mask = mask
    if best_mask is None or best_count < 100:
        raise ValueError("Ground-plane RANSAC failed")

    plane_points = points[best_mask]
    center = np.mean(plane_points, axis=0)
    _, _, vt = np.linalg.svd(plane_points - center, full_matrices=False)
    normal = vt[-1]
    normal /= max(float(np.linalg.norm(normal)), 1e-12)
    cameras = camera_centers(extrinsics)
    signed_height = (cameras - center) @ normal
    if float(np.median(signed_height)) < 0.0:
        normal = -normal
        signed_height = -signed_height
    local_height = abs(float(signed_height[0]))
    if local_height < 1e-6:
        local_height = float(np.median(np.abs(signed_height)))
    if not np.isfinite(local_height) or local_height < 1e-6:
        raise ValueError("Invalid first-camera ground-plane height")

    return {
        "accepted": True,
        "source": "first_window_ransac_ground_plane_height",
        "confidence_percentile": float(confidence_percentile),
        "confidence_threshold": threshold_confidence,
        "sample_count": int(len(points)),
        "inlier_count": int(best_count),
        "inlier_ratio": float(best_count / max(len(points), 1)),
        "threshold_local": float(threshold),
        "scene_span_local": scene_span,
        "camera_height_local_median": float(np.median(signed_height)),
        "first_camera_height_local": local_height,
        "plane_origin": center.tolist(),
        "plane_normal": normal.tolist(),
    }
