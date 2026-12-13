from __future__ import annotations

import argparse
import importlib.util
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.optimize import least_squares
from tqdm.auto import tqdm


from baseline_runtime import BASE_DIR, source_path, resource, repository_root, output_root
METHOD_ROOT = source_path('SCC-Loc')
OTHER_METHODS_ROOT = BASE_DIR
WORKSPACE_ROOT = repository_root()
MINIMA_WEIGHTS = resource("minima_weights")
for path in (str(OTHER_METHODS_ROOT), str(METHOD_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from benchmark_common import RasterPair, evaluate_sequence, load_sequence, summarize_result_root
from benchmark_common.cli import add_common_arguments, selected_sequence_paths, write_validation_report
from benchmark_common.dataset import dji_attitude_from_camera_c2w_enu, normalize_angle_deg, read_rgb
from benchmark_common.framewise import (
    MatcherFunction,
    _SequentialPose,
    _dynamic_crop_size_from_pose,
    _predicted_footprint_utm,
    _predict_sequential_pose,
    _pose_with_frame_height_pitch_prior,
    _query_gsd_from_pose,
    _rotate_and_center_crop,
    _save_match_visualization,
)
from benchmark_common.metrics import Prediction


@dataclass(frozen=True)
class _SubRasterCrop:
    image_rgb: np.ndarray
    parent: object
    x0: int
    y0: int

    def sample_xyz(self, pixels_xy: np.ndarray):
        points = np.asarray(pixels_xy, dtype=np.float64).reshape(-1, 2).copy()
        points[:, 0] += self.x0
        points[:, 1] += self.y0
        return self.parent.sample_xyz(points)


@dataclass(frozen=True)
class _PoseCandidate:
    pose: _SequentialPose
    inliers: int
    reprojection_error_px: float
    uncertainty: float
    retrieval_score: float
    retrieval_rank: int


@dataclass(frozen=True)
class _LocalizationAttempt:
    candidate: _PoseCandidate
    query_points: np.ndarray
    map_points: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SCC-Loc-Sequential on Thermal-UAV-v2")
    add_common_arguments(parser)
    parser.add_argument(
        "--crop-size-px",
        type=int,
        default=0,
        help="Local map crop size; 0 derives it from predicted query GSD.",
    )
    parser.add_argument("--resize-ratio", type=float, default=0.3)
    parser.add_argument(
        "--use-per-frame-height-pitch-prior",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Use per-frame height and pitch as onboard priors; position and yaw "
            "remain sequentially estimated."
        ),
    )
    parser.add_argument("--retrieval-topk", type=int, default=3)
    parser.add_argument(
        "--retrieval-search-scale",
        type=float,
        default=4.0,
        help="Recovery-map side length as a multiple of the normal local crop.",
    )
    parser.add_argument(
        "--retrieval-overlap",
        type=float,
        default=0.60,
        help="Fractional overlap between retrieval tiles.",
    )
    parser.add_argument("--retrieval-batch-size", type=int, default=32)
    parser.add_argument("--retrieval-image-size", type=int, default=336)
    parser.add_argument("--minimum-pnp-inliers", type=int, default=12)
    parser.add_argument("--maximum-reprojection-error-px", type=float, default=8.0)
    parser.add_argument(
        "--maximum-position-innovation-m",
        type=float,
        default=0.0,
        help="Normal-update limit; 0 derives it from half the local crop extent.",
    )
    parser.add_argument("--maximum-yaw-innovation-deg", type=float, default=90.0)
    parser.add_argument("--maximum-relative-height-deviation", type=float, default=0.75)
    parser.add_argument("--maximum-pitch-innovation-deg", type=float, default=20.0)
    parser.add_argument("--velocity-history", type=int, default=5)
    parser.add_argument("--maximum-speed-m-per-frame", type=float, default=75.0)
    parser.add_argument("--maximum-yaw-rate-deg-per-frame", type=float, default=30.0)
    parser.add_argument("--pnp-reprojection-error-px", type=float, default=8.0)
    parser.add_argument("--pnp-iterations", type=int, default=1_000)
    parser.add_argument("--pnp-solver", choices=("sqpnp", "p3p", "epnp"), default="sqpnp")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = output_root() / "SCC-Loc"
    return args


def dependency_status() -> dict[str, object]:
    modules = {
        name: importlib.util.find_spec(name) is not None
        for name in ("torch", "cv2", "scipy", "rasterio")
    }
    files = {str(MINIMA_WEIGHTS): MINIMA_WEIGHTS.is_file()}
    return {
        "modules": modules,
        "files": files,
        "ok": all(modules.values()) and all(files.values()),
    }


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cv2.setRNGSeed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_models(args: argparse.Namespace):
    from Matching_Models.MINIMA.MINIMA_match1 import MINIMA_Init, MINIMA_match
    from Retrieval_Models.DINOv2_Shared import (
        get_MINIMA_Roma_DINOv2_model,
        get_MINIMA_Roma_DINOv2_transform,
    )

    previous_cwd = Path.cwd()
    try:
        os.chdir(METHOD_ROOT)
        matching_model = MINIMA_Init("MINIMA_Roma")
    finally:
        os.chdir(previous_cwd)

    dinov2_backbone = matching_model.model.encoder.dinov2_vitl14[0]
    retrieval_model = get_MINIMA_Roma_DINOv2_model(dinov2_backbone).to(args.device).eval()
    retrieval_transform = get_MINIMA_Roma_DINOv2_transform(args.retrieval_image_size)

    def matcher(query_rgb: np.ndarray, map_rgb: np.ndarray):
        query_bgr = cv2.cvtColor(query_rgb, cv2.COLOR_RGB2BGR)
        map_bgr = cv2.cvtColor(map_rgb, cv2.COLOR_RGB2BGR)
        points_query, points_map, confidence = MINIMA_match(
            query_bgr,
            map_bgr,
            matching_model,
            save_path="",
            ransac_name="matches.jpg",
            need_ransac=False,
            show_matches=False,
        )
        return (
            np.asarray(points_query, dtype=np.float64).reshape(-1, 2),
            np.asarray(points_map, dtype=np.float64).reshape(-1, 2),
            np.asarray(confidence, dtype=np.float64).reshape(-1),
        )

    return matcher, retrieval_model, retrieval_transform


def _apply_scc_filters(
    query_rgb: np.ndarray,
    map_rgb: np.ndarray,
    query_points: np.ndarray,
    map_points: np.ndarray,
    confidence: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from utils import (
        filter_by_joint_saliency,
        filter_matches_delaunay_topology,
        filter_matches_geometric_consistency,
        filter_matches_spatial_grid,
    )

    query = np.asarray(query_points, dtype=np.float64).reshape(-1, 2)
    reference = np.asarray(map_points, dtype=np.float64).reshape(-1, 2)
    scores = np.asarray(confidence, dtype=np.float64).reshape(-1)
    count = min(len(query), len(reference), len(scores))
    query, reference, scores = query[:count], reference[:count], scores[:count]
    if len(query) > 50:
        query, reference, scores = filter_matches_spatial_grid(
            query,
            reference,
            scores,
            img_shape=query_rgb.shape,
            grid_size=8,
        )
    if len(query) > 40:
        query, reference, scores = filter_by_joint_saliency(
            cv2.cvtColor(query_rgb, cv2.COLOR_RGB2BGR),
            cv2.cvtColor(map_rgb, cv2.COLOR_RGB2BGR),
            query,
            reference,
            scores,
            alpha=0.5,
            min_samples=15,
        )
    if len(query) > 30:
        query, reference, scores = filter_matches_delaunay_topology(
            query,
            reference,
            scores,
            area_ratio_threshold=0.4,
        )
    if len(query) > 8:
        query, reference, scores = filter_matches_geometric_consistency(
            query,
            reference,
            scores,
            tolerance_scale=0.3,
            tolerance_angle=20,
        )
    if len(query) <= 8:
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    homography, mask = cv2.findHomography(
        np.float32(query).reshape(-1, 1, 2),
        np.float32(reference).reshape(-1, 1, 2),
        cv2.USAC_MAGSAC,
        3.0,
        maxIters=5_000,
        confidence=0.9999,
    )
    if homography is None or mask is None:
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    keep = mask.ravel().astype(bool)
    return query[keep], reference[keep], scores[keep]


def _solve_scc_pose(
    query_points: np.ndarray,
    map_points: np.ndarray,
    crop,
    intrinsic: np.ndarray,
    *,
    prior_pitch_deg: float,
    minimum_inliers: int,
    reprojection_error_px: float,
    iterations: int,
    solver: str,
) -> tuple[_SequentialPose, int, float, float]:
    query = np.asarray(query_points, dtype=np.float64).reshape(-1, 2)
    map_pixels = np.asarray(map_points, dtype=np.float64).reshape(-1, 2)
    count = min(len(query), len(map_pixels))
    xyz, valid = crop.sample_xyz(map_pixels[:count])
    valid &= np.isfinite(query[:count]).all(axis=1)
    query = query[:count][valid]
    xyz = xyz[valid]
    if len(query) < max(6, int(minimum_inliers)):
        raise ValueError(f"too_few_2d3d_matches:{len(query)}")

    # PnP and LM are poorly conditioned at raw UTM magnitudes. Solve in a
    # translated local frame, then add the world origin back to the camera.
    world_origin = np.median(xyz, axis=0)
    xyz_local = xyz - world_origin

    solver_flags = {
        "sqpnp": cv2.SOLVEPNP_SQPNP,
        "p3p": cv2.SOLVEPNP_P3P,
        "epnp": cv2.SOLVEPNP_EPNP,
    }
    success, rvec, tvec, inliers = cv2.solvePnPRansac(
        xyz_local,
        query,
        np.asarray(intrinsic, dtype=np.float64),
        None,
        flags=solver_flags[str(solver).lower()],
        reprojectionError=float(reprojection_error_px),
        iterationsCount=int(iterations),
        confidence=0.999,
    )
    if not success or inliers is None or len(inliers) < int(minimum_inliers):
        raise ValueError("pnp_ransac_failed")
    inlier_ids = inliers.reshape(-1)
    object_points = xyz_local[inlier_ids]
    image_points = query[inlier_ids]
    intrinsic = np.asarray(intrinsic, dtype=np.float64)

    def pixel_reprojection_error(rotation: np.ndarray, translation: np.ndarray) -> float:
        projected, _ = cv2.projectPoints(
            object_points,
            rotation,
            translation,
            intrinsic,
            None,
        )
        residual = image_points - projected.reshape(-1, 2)
        return float(np.mean(np.linalg.norm(residual, axis=1)))

    def residuals(parameters: np.ndarray) -> np.ndarray:
        projected, _ = cv2.projectPoints(
            object_points,
            parameters[:3],
            parameters[3:],
            intrinsic,
            None,
        )
        pixel_residuals = (image_points - projected.reshape(-1, 2)).ravel()
        world_to_camera, _ = cv2.Rodrigues(parameters[:3])
        camera_to_world = world_to_camera.T
        roll_residual = np.array([camera_to_world[2, 0] * 1_000.0])
        optical_axis = camera_to_world[:, 2]
        current_pitch = math.degrees(
            math.atan2(optical_axis[2], math.hypot(optical_axis[0], optical_axis[1]))
        )
        pitch_residual = np.array([(current_pitch - prior_pitch_deg) * 15.0])
        return np.concatenate([pixel_residuals, roll_residual, pitch_residual])

    initial = np.concatenate([rvec.reshape(3), tvec.reshape(3)])
    initial_reprojection_error = pixel_reprojection_error(initial[:3], initial[3:])
    optimized = least_squares(
        residuals,
        initial,
        method="trf",
        x_scale="jac",
        ftol=1e-4,
        max_nfev=100,
    )
    optimized_reprojection_error = pixel_reprojection_error(
        optimized.x[:3],
        optimized.x[3:],
    )
    use_refined = (
        optimized.success
        and np.isfinite(optimized_reprojection_error)
        and optimized_reprojection_error <= initial_reprojection_error
    )
    if use_refined:
        rvec = optimized.x[:3]
        tvec = optimized.x[3:]
        reprojection_error = optimized_reprojection_error
    else:
        rvec = initial[:3]
        tvec = initial[3:]
        reprojection_error = initial_reprojection_error
    uncertainty = math.inf
    if use_refined:
        try:
            hessian = optimized.jac.T @ optimized.jac
            degrees_of_freedom = max(1, len(optimized.fun) - 6)
            mean_squared_error = (2.0 * optimized.cost) / degrees_of_freedom
            covariance = np.linalg.inv(hessian) * mean_squared_error
            uncertainty = float(math.sqrt(max(0.0, np.trace(covariance[3:6, 3:6]))))
        except (np.linalg.LinAlgError, ValueError):
            pass

    world_to_camera, _ = cv2.Rodrigues(rvec)
    camera_to_world = world_to_camera.T
    center = -camera_to_world @ tvec.reshape(3) + world_origin
    yaw, pitch, roll = dji_attitude_from_camera_c2w_enu(camera_to_world)
    pose = _SequentialPose(
        easting=float(center[0]),
        northing=float(center[1]),
        height_m=float(center[2]),
        yaw_deg=float(yaw),
        pitch_deg=float(pitch),
        roll_deg=float(roll),
    )
    return pose, int(len(inlier_ids)), reprojection_error, uncertainty


def _localize_crop(
    query_rgb: np.ndarray,
    crop,
    matcher: MatcherFunction,
    intrinsic: np.ndarray,
    *,
    query_gsd_m: float,
    map_gsd_m: float,
    resize_ratio: float,
    prior_pitch_deg: float,
    minimum_inliers: int,
    pnp_reprojection_error_px: float,
    pnp_iterations: int,
    pnp_solver: str,
    retrieval_score: float = 0.0,
    retrieval_rank: int = 0,
) -> _LocalizationAttempt:
    query_scale = min(1.0, max(float(resize_ratio), 1e-3))
    map_scale = query_scale * float(map_gsd_m) / max(float(query_gsd_m), 1e-6)
    query_match = (
        cv2.resize(query_rgb, None, fx=query_scale, fy=query_scale, interpolation=cv2.INTER_AREA)
        if query_scale != 1.0
        else query_rgb
    )
    map_match = (
        cv2.resize(
            crop.image_rgb,
            None,
            fx=map_scale,
            fy=map_scale,
            interpolation=cv2.INTER_AREA if map_scale < 1.0 else cv2.INTER_LINEAR,
        )
        if abs(map_scale - 1.0) > 1e-6
        else crop.image_rgb
    )
    query_points, map_points, confidence = matcher(query_match, map_match)
    query_points = np.asarray(query_points, dtype=np.float64).reshape(-1, 2)
    map_points = np.asarray(map_points, dtype=np.float64).reshape(-1, 2)
    confidence = np.asarray(confidence, dtype=np.float64).reshape(-1)
    count = min(len(query_points), len(map_points), len(confidence))
    query_points, map_points, confidence = (
        query_points[:count],
        map_points[:count],
        confidence[:count],
    )
    valid = (
        np.isfinite(query_points).all(axis=1)
        & np.isfinite(map_points).all(axis=1)
        & (query_points[:, 0] >= 0)
        & (query_points[:, 0] < query_match.shape[1])
        & (query_points[:, 1] >= 0)
        & (query_points[:, 1] < query_match.shape[0])
        & (map_points[:, 0] >= 0)
        & (map_points[:, 0] < map_match.shape[1])
        & (map_points[:, 1] >= 0)
        & (map_points[:, 1] < map_match.shape[0])
    )
    query_points, map_points, confidence = (
        query_points[valid],
        map_points[valid],
        confidence[valid],
    )
    query_points, map_points, confidence = _apply_scc_filters(
        query_match,
        map_match,
        query_points,
        map_points,
        confidence,
    )
    query_points /= query_scale
    map_points /= map_scale
    pose, inliers, reprojection_error, uncertainty = _solve_scc_pose(
        query_points,
        map_points,
        crop,
        intrinsic,
        prior_pitch_deg=prior_pitch_deg,
        minimum_inliers=minimum_inliers,
        reprojection_error_px=pnp_reprojection_error_px,
        iterations=pnp_iterations,
        solver=pnp_solver,
    )
    return _LocalizationAttempt(
        candidate=_PoseCandidate(
            pose=pose,
            inliers=inliers,
            reprojection_error_px=reprojection_error,
            uncertainty=uncertainty,
            retrieval_score=float(retrieval_score),
            retrieval_rank=int(retrieval_rank),
        ),
        query_points=query_points,
        map_points=map_points,
    )


def _axis_starts(length: int, tile_size: int, stride: int) -> list[int]:
    if tile_size >= length:
        return [0]
    starts = list(range(0, length - tile_size + 1, max(1, stride)))
    if starts[-1] != length - tile_size:
        starts.append(length - tile_size)
    return starts


def _retrieve_top_tiles(
    query_rgb: np.ndarray,
    recovery_crop,
    retrieval_model,
    retrieval_transform,
    *,
    tile_size_px: int,
    overlap: float,
    topk: int,
    image_size: int,
    batch_size: int,
    device: str,
) -> list[tuple[_SubRasterCrop, float, int]]:
    from Retrieval_Models.feature_extract import compute_shift_from_heatmap

    image = recovery_crop.image_rgb
    height, width = image.shape[:2]
    tile_size = min(max(32, int(tile_size_px)), height, width)
    stride = max(1, int(round(tile_size * (1.0 - float(np.clip(overlap, 0.0, 0.95))))))
    origins: list[tuple[int, int]] = []
    for y0 in _axis_starts(height, tile_size, stride):
        for x0 in _axis_starts(width, tile_size, stride):
            tile = image[y0 : y0 + tile_size, x0 : x0 + tile_size]
            valid_ratio = float(np.mean(np.any(tile != 0, axis=2)))
            if valid_ratio >= 0.25:
                origins.append((x0, y0))
    if not origins:
        raise ValueError("no_valid_retrieval_tiles")

    def transformed(rgb: np.ndarray) -> torch.Tensor:
        resized = cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)
        return retrieval_transform(Image.fromarray(resized))

    query_tensor = transformed(query_rgb).unsqueeze(0).to(device)
    use_amp = device == "cuda" and torch.cuda.is_available()
    with torch.inference_mode(), torch.amp.autocast("cuda", enabled=use_amp):
        query_global, _, query_cls = retrieval_model(query_tensor, return_dense=True)
        query_global = torch.nn.functional.normalize(query_global.float(), dim=-1)
        query_cls = torch.nn.functional.normalize(query_cls.float(), dim=-1)

    scores: list[np.ndarray] = []
    shifts: list[tuple[float, float, float]] = []
    for start in range(0, len(origins), max(1, int(batch_size))):
        batch_origins = origins[start : start + max(1, int(batch_size))]
        batch = torch.stack(
            [
                transformed(image[y0 : y0 + tile_size, x0 : x0 + tile_size])
                for x0, y0 in batch_origins
            ]
        ).to(device)
        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=use_amp):
            gallery_global, gallery_dense, _ = retrieval_model(batch, return_dense=True)
            gallery_global = torch.nn.functional.normalize(gallery_global.float(), dim=-1)
            gallery_dense = torch.nn.functional.normalize(gallery_dense.float(), dim=-1)
            scores.append((gallery_global @ query_global.T).squeeze(1).cpu().numpy())
            similarity_map = gallery_dense @ query_cls.unsqueeze(-1)
            shifts.extend(compute_shift_from_heatmap(similarity_map.squeeze(-1)))
        del batch, gallery_global, gallery_dense

    all_scores = np.concatenate(scores)
    order = np.argsort(all_scores)[::-1][: max(1, min(int(topk), len(origins)))]
    results: list[tuple[_SubRasterCrop, float, int]] = []
    for rank, index in enumerate(order, start=1):
        x0, y0 = origins[int(index)]
        shift_x, shift_y, scale_factor = shifts[int(index)]
        candidate_size = min(
            max(32, int(round(tile_size * scale_factor))),
            height,
            width,
        )
        center_x = x0 + tile_size / 2.0 + shift_x * tile_size
        center_y = y0 + tile_size / 2.0 + shift_y * tile_size
        candidate_x0 = int(np.clip(round(center_x - candidate_size / 2.0), 0, width - candidate_size))
        candidate_y0 = int(np.clip(round(center_y - candidate_size / 2.0), 0, height - candidate_size))
        candidate_image = image[
            candidate_y0 : candidate_y0 + candidate_size,
            candidate_x0 : candidate_x0 + candidate_size,
        ]
        results.append(
            (
                _SubRasterCrop(
                    image_rgb=candidate_image,
                    parent=recovery_crop,
                    x0=candidate_x0,
                    y0=candidate_y0,
                ),
                float(all_scores[int(index)]),
                rank,
            )
        )
    return results


def _candidate_rejection_reason(
    candidate: _PoseCandidate,
    predicted: _SequentialPose,
    ground_height_m: float,
    initial_relative_height_m: float,
    reference_relative_height_m: float,
    reference_pitch_deg: float,
    *,
    minimum_inliers: int,
    maximum_reprojection_error_px: float,
    maximum_position_innovation_m: float,
    maximum_yaw_innovation_deg: float,
    maximum_relative_height_deviation: float,
    maximum_pitch_innovation_deg: float,
) -> str | None:
    pose = candidate.pose
    values = np.array(
        [
            pose.easting,
            pose.northing,
            pose.height_m,
            pose.yaw_deg,
            pose.pitch_deg,
            pose.roll_deg,
            candidate.reprojection_error_px,
        ]
    )
    if not np.isfinite(values).all():
        return "non_finite_pose_or_reprojection"
    if candidate.inliers < int(minimum_inliers):
        return f"too_few_pnp_inliers:{candidate.inliers}"
    if candidate.reprojection_error_px > float(maximum_reprojection_error_px):
        return (
            f"reprojection_error:{candidate.reprojection_error_px:.2f}>"
            f"{float(maximum_reprojection_error_px):.2f}"
        )
    relative_height_m = pose.height_m - ground_height_m
    height_limit_m = initial_relative_height_m * float(maximum_relative_height_deviation)
    if (
        float(maximum_relative_height_deviation) > 0.0
        and abs(relative_height_m - reference_relative_height_m) > height_limit_m
    ):
        return (
            f"height_innovation:{abs(relative_height_m - reference_relative_height_m):.2f}>"
            f"{height_limit_m:.2f}"
        )
    pitch_innovation_deg = abs(pose.pitch_deg - reference_pitch_deg)
    if (
        float(maximum_pitch_innovation_deg) > 0.0
        and pitch_innovation_deg > float(maximum_pitch_innovation_deg)
    ):
        return (
            f"pitch_innovation:{pitch_innovation_deg:.2f}>"
            f"{float(maximum_pitch_innovation_deg):.2f}"
        )
    position_innovation_m = math.hypot(
        pose.easting - predicted.easting,
        pose.northing - predicted.northing,
    )
    if position_innovation_m > float(maximum_position_innovation_m):
        return (
            f"position_innovation:{position_innovation_m:.2f}>"
            f"{float(maximum_position_innovation_m):.2f}"
        )
    yaw_innovation_deg = abs(normalize_angle_deg(pose.yaw_deg - predicted.yaw_deg))
    if (
        float(maximum_yaw_innovation_deg) > 0.0
        and yaw_innovation_deg > float(maximum_yaw_innovation_deg)
    ):
        return (
            f"yaw_innovation:{yaw_innovation_deg:.2f}>"
            f"{float(maximum_yaw_innovation_deg):.2f}"
        )
    return None


def _normalized_quality(values: np.ndarray, higher_is_better: bool) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(values)
    result = np.zeros_like(values)
    if not finite.any():
        return result
    valid = values[finite]
    low, high = float(np.min(valid)), float(np.max(valid))
    if high - low < 1e-9:
        result[finite] = 1.0
    elif higher_is_better:
        result[finite] = (valid - low) / (high - low)
    else:
        result[finite] = 1.0 - (valid - low) / (high - low)
    return result


def _select_best_retrieval_candidate(
    attempts: list[_LocalizationAttempt],
) -> _LocalizationAttempt:
    inliers = _normalized_quality(
        np.array([item.candidate.inliers for item in attempts]),
        higher_is_better=True,
    )
    reprojection = _normalized_quality(
        np.array([item.candidate.reprojection_error_px for item in attempts]),
        higher_is_better=False,
    )
    uncertainty = _normalized_quality(
        np.array([item.candidate.uncertainty for item in attempts]),
        higher_is_better=False,
    )
    retrieval = _normalized_quality(
        np.array([item.candidate.retrieval_score for item in attempts]),
        higher_is_better=True,
    )
    fused = 0.20 * inliers + 0.35 * reprojection + 0.35 * uncertainty + 0.10 * retrieval
    return attempts[int(np.argmax(fused))]


def run_sequence(
    sequence,
    rasters: RasterPair,
    matcher: MatcherFunction,
    retrieval_model,
    retrieval_transform,
    args: argparse.Namespace,
    visualize_dir: Path | None,
) -> list[Prediction]:
    first = sequence.frames[0]
    first_pose = _SequentialPose(
        easting=float(first.easting),
        northing=float(first.northing),
        height_m=float(first.abs_height_m),
        yaw_deg=float(first.yaw_deg),
        pitch_deg=float(first.pitch_deg),
        roll_deg=float(first.roll_deg),
    )
    ground_height_m = float(first.abs_height_m - first.rel_height_m)
    initial_relative_height_m = max(1.0, float(first.rel_height_m))
    accepted: list[tuple[int, _SequentialPose]] = [(first.index, first_pose)]
    predictions = [
        Prediction(
            frame_index=first.index,
            easting=first_pose.easting,
            northing=first_pose.northing,
            yaw_deg=first_pose.yaw_deg,
            height_m=first_pose.height_m,
            pitch_deg=first_pose.pitch_deg,
            roll_deg=first_pose.roll_deg,
            success=True,
            source="first_frame_gt_anchor",
        )
    ]

    for frame in tqdm(sequence.frames[1:], desc=sequence.name, unit="frame", leave=False):
        started = time.perf_counter()
        predicted = _predict_sequential_pose(
            accepted,
            frame.index,
            velocity_history=args.velocity_history,
            maximum_speed_m_per_frame=args.maximum_speed_m_per_frame,
            maximum_yaw_rate_deg_per_frame=args.maximum_yaw_rate_deg_per_frame,
        )
        if args.use_per_frame_height_pitch_prior:
            predicted = _pose_with_frame_height_pitch_prior(predicted, frame)
        reference_relative_height_m = (
            float(frame.rel_height_m)
            if args.use_per_frame_height_pitch_prior
            else initial_relative_height_m
        )
        reference_pitch_deg = (
            float(frame.pitch_deg)
            if args.use_per_frame_height_pitch_prior
            else first_pose.pitch_deg
        )
        query_rgb = read_rgb(frame.image_path)
        query_gsd_m = _query_gsd_from_pose(sequence, predicted, ground_height_m)
        base_crop_size = (
            int(args.crop_size_px)
            if int(args.crop_size_px) > 0
            else _dynamic_crop_size_from_pose(sequence, predicted, ground_height_m, rasters)
        )
        center_e, center_n = _predicted_footprint_utm(predicted, ground_height_m)
        local_position_limit_m = float(args.maximum_position_innovation_m)
        if local_position_limit_m <= 0.0:
            local_position_limit_m = max(75.0, 0.5 * base_crop_size * rasters.gsd_m)
        failures: list[str] = []
        selected: _LocalizationAttempt | None = None
        selected_source = ""

        try:
            source_crop = rasters.crop_centered(center_e, center_n, int(math.ceil(2 * base_crop_size)))
            local_crop = _rotate_and_center_crop(source_crop, predicted.yaw_deg, base_crop_size)
            local_attempt = _localize_crop(
                query_rgb,
                local_crop,
                matcher,
                sequence.calibration.matrix,
                query_gsd_m=query_gsd_m,
                map_gsd_m=rasters.gsd_m,
                resize_ratio=args.resize_ratio,
                prior_pitch_deg=predicted.pitch_deg,
                minimum_inliers=args.minimum_pnp_inliers,
                pnp_reprojection_error_px=args.pnp_reprojection_error_px,
                pnp_iterations=args.pnp_iterations,
                pnp_solver=args.pnp_solver,
            )
            rejection = _candidate_rejection_reason(
                local_attempt.candidate,
                predicted,
                ground_height_m,
                initial_relative_height_m,
                reference_relative_height_m,
                reference_pitch_deg,
                minimum_inliers=args.minimum_pnp_inliers,
                maximum_reprojection_error_px=args.maximum_reprojection_error_px,
                maximum_position_innovation_m=local_position_limit_m,
                maximum_yaw_innovation_deg=args.maximum_yaw_innovation_deg,
                maximum_relative_height_deviation=args.maximum_relative_height_deviation,
                maximum_pitch_innovation_deg=args.maximum_pitch_innovation_deg,
            )
            if rejection is not None:
                raise ValueError(rejection)
            selected = local_attempt
            selected_source = "sequential_local_match"
            if visualize_dir is not None:
                _save_match_visualization(
                    visualize_dir / f"{frame.index:05d}_{frame.name}_local.jpg",
                    query_rgb,
                    local_crop.image_rgb,
                    local_attempt.query_points,
                    local_attempt.map_points,
                )
        except Exception as exc:
            failures.append(f"local={type(exc).__name__}:{exc}")

        if selected is None:
            recovery_size = max(
                base_crop_size,
                int(math.ceil(base_crop_size * float(args.retrieval_search_scale))),
            )
            recovery_position_limit_m = max(
                local_position_limit_m,
                min(
                    0.5 * recovery_size * rasters.gsd_m,
                    2.0 * local_position_limit_m,
                ),
            )
            valid_retrieval_attempts: list[_LocalizationAttempt] = []
            try:
                source_crop = rasters.crop_centered(
                    center_e,
                    center_n,
                    int(math.ceil(2 * recovery_size)),
                )
                recovery_crop = _rotate_and_center_crop(
                    source_crop,
                    predicted.yaw_deg,
                    recovery_size,
                )
                retrieved = _retrieve_top_tiles(
                    query_rgb,
                    recovery_crop,
                    retrieval_model,
                    retrieval_transform,
                    tile_size_px=base_crop_size,
                    overlap=args.retrieval_overlap,
                    topk=args.retrieval_topk,
                    image_size=args.retrieval_image_size,
                    batch_size=args.retrieval_batch_size,
                    device=args.device,
                )
                for tile, retrieval_score, rank in retrieved:
                    try:
                        attempt = _localize_crop(
                            query_rgb,
                            tile,
                            matcher,
                            sequence.calibration.matrix,
                            query_gsd_m=query_gsd_m,
                            map_gsd_m=rasters.gsd_m,
                            resize_ratio=args.resize_ratio,
                            prior_pitch_deg=predicted.pitch_deg,
                            minimum_inliers=args.minimum_pnp_inliers,
                            pnp_reprojection_error_px=args.pnp_reprojection_error_px,
                            pnp_iterations=args.pnp_iterations,
                            pnp_solver=args.pnp_solver,
                            retrieval_score=retrieval_score,
                            retrieval_rank=rank,
                        )
                        rejection = _candidate_rejection_reason(
                            attempt.candidate,
                            predicted,
                            ground_height_m,
                            initial_relative_height_m,
                            reference_relative_height_m,
                            reference_pitch_deg,
                            minimum_inliers=args.minimum_pnp_inliers,
                            maximum_reprojection_error_px=args.maximum_reprojection_error_px,
                            maximum_position_innovation_m=recovery_position_limit_m,
                            maximum_yaw_innovation_deg=args.maximum_yaw_innovation_deg,
                            maximum_relative_height_deviation=args.maximum_relative_height_deviation,
                            maximum_pitch_innovation_deg=args.maximum_pitch_innovation_deg,
                        )
                        if rejection is not None:
                            raise ValueError(rejection)
                        valid_retrieval_attempts.append(attempt)
                        if visualize_dir is not None:
                            _save_match_visualization(
                                visualize_dir
                                / f"{frame.index:05d}_{frame.name}_retrieval_top{rank}.jpg",
                                query_rgb,
                                tile.image_rgb,
                                attempt.query_points,
                                attempt.map_points,
                            )
                    except Exception as exc:
                        failures.append(f"retrieval_top{rank}={type(exc).__name__}:{exc}")
                if valid_retrieval_attempts:
                    selected = _select_best_retrieval_candidate(valid_retrieval_attempts)
                    selected_source = (
                        f"retrieval_recovery_top{selected.candidate.retrieval_rank}_of_"
                        f"{int(args.retrieval_topk)}"
                    )
            except Exception as exc:
                failures.append(f"retrieval={type(exc).__name__}:{exc}")

        runtime_sec = time.perf_counter() - started
        if selected is not None:
            pose = selected.candidate.pose
            if args.use_per_frame_height_pitch_prior:
                pose = _pose_with_frame_height_pitch_prior(pose, frame)
            accepted.append((frame.index, pose))
            predictions.append(
                Prediction(
                    frame_index=frame.index,
                    easting=pose.easting,
                    northing=pose.northing,
                    yaw_deg=pose.yaw_deg,
                    height_m=pose.height_m,
                    pitch_deg=pose.pitch_deg,
                    roll_deg=pose.roll_deg,
                    success=True,
                    runtime_sec=runtime_sec,
                    source=(
                        f"{selected_source}_inliers_{selected.candidate.inliers}_"
                        f"reproj_{selected.candidate.reprojection_error_px:.2f}"
                    ),
                    failure_reason="; ".join(failures),
                )
            )
        else:
            predictions.append(
                Prediction(
                    frame_index=frame.index,
                    easting=predicted.easting,
                    northing=predicted.northing,
                    yaw_deg=predicted.yaw_deg,
                    height_m=predicted.height_m,
                    pitch_deg=predicted.pitch_deg,
                    roll_deg=predicted.roll_deg,
                    success=False,
                    runtime_sec=runtime_sec,
                    source="sequential_motion_propagation_after_retrieval_failure",
                    failure_reason="; ".join(failures),
                )
            )
    return predictions


def main() -> int:
    args = parse_args()
    _seed_everything(args.seed)
    sequences = selected_sequence_paths(args)
    dependencies = dependency_status()
    method_name = "SCC-Loc-Sequential"
    validation_dir = args.output_dir / "_validation" / method_name
    settings = {
        "protocol": "first_frame_anchor_sequential_with_retrieval_recovery",
        "first_frame_gt_anchor": True,
        "later_frame_gt_priors": args.use_per_frame_height_pitch_prior,
        "later_frame_gt_position_prior": False,
        "later_frame_gt_yaw_prior": False,
        "later_frame_height_pitch_prior": args.use_per_frame_height_pitch_prior,
        "matching": "MINIMA_RoMa_with_C_SATSF",
        "retrieval": "shared_MINIMA_RoMa_DINOv2",
        "retrieval_only_on_local_failure": True,
        "retrieval_topk": args.retrieval_topk,
        "retrieval_search_scale": args.retrieval_search_scale,
        "retrieval_overlap": args.retrieval_overlap,
        "retrieval_batch_size": args.retrieval_batch_size,
        "retrieval_image_size": args.retrieval_image_size,
        "crop_size_px": args.crop_size_px,
        "dynamic_gsd_crop": args.crop_size_px == 0,
        "resize_ratio": args.resize_ratio,
        "minimum_pnp_inliers": args.minimum_pnp_inliers,
        "pnp_solver": f"RANSAC_{args.pnp_solver.upper()}_then_SCC_GA_refinement",
        "pnp_reprojection_error_px": args.pnp_reprojection_error_px,
        "pnp_iterations": args.pnp_iterations,
        "maximum_reprojection_error_px": args.maximum_reprojection_error_px,
        "maximum_position_innovation_m": args.maximum_position_innovation_m,
        "maximum_yaw_innovation_deg": args.maximum_yaw_innovation_deg,
        "maximum_relative_height_deviation": args.maximum_relative_height_deviation,
        "maximum_pitch_innovation_deg": args.maximum_pitch_innovation_deg,
        "velocity_history": args.velocity_history,
        "maximum_speed_m_per_frame": args.maximum_speed_m_per_frame,
        "maximum_yaw_rate_deg_per_frame": args.maximum_yaw_rate_deg_per_frame,
        "failure_policy": "retrieval_then_robust_velocity_propagation",
    }
    report_path = write_validation_report(
        validation_dir,
        method_name,
        sequences,
        dependencies,
        extra=settings,
    )
    if args.validate_only:
        print(f"Validation report: {report_path}")
        return 0 if dependencies["ok"] else 2
    if not dependencies["ok"]:
        raise RuntimeError(f"SCC-Loc dependency validation failed; inspect {report_path}")

    method_output = args.output_dir / method_name
    matcher, retrieval_model, retrieval_transform = build_models(args)
    with RasterPair(args.dop, args.dsm) as rasters:
        for sequence_path in tqdm(sequences, desc=method_name, unit="trajectory"):
            output = method_output / sequence_path.name
            if (output / "sequence_metrics.json").is_file() and not args.overwrite:
                continue
            sequence = load_sequence(sequence_path, max_frames=args.max_frames)
            predictions = run_sequence(
                sequence,
                rasters,
                matcher,
                retrieval_model,
                retrieval_transform,
                args,
                output / "matches" if args.visualize else None,
            )
            evaluate_sequence(
                method_name,
                sequence,
                predictions,
                output,
                metadata=settings,
            )
    summarize_result_root(method_output, method_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
