from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from tqdm.auto import tqdm

from .dataset import (
    RasterPair,
    SequenceData,
    camera_c2w_enu_from_dji,
    dji_attitude_from_camera_c2w_enu,
    footprint_center_utm,
    normalize_angle_deg,
    read_rgb,
)
from .metrics import Prediction


MatcherFunction = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray | None]]


@dataclass(frozen=True)
class _SequentialPose:
    easting: float
    northing: float
    height_m: float
    yaw_deg: float
    pitch_deg: float
    roll_deg: float


def _predict_sequential_pose(
    accepted: list[tuple[int, _SequentialPose]],
    frame_index: int,
    *,
    velocity_history: int = 5,
    maximum_speed_m_per_frame: float = 75.0,
    maximum_yaw_rate_deg_per_frame: float = 30.0,
) -> _SequentialPose:
    latest_index, latest = accepted[-1]
    if len(accepted) < 2:
        return latest

    recent = accepted[-(max(1, int(velocity_history)) + 1) :]
    east_velocities: list[float] = []
    north_velocities: list[float] = []
    yaw_velocities: list[float] = []
    for (previous_index, previous), (current_index, current) in zip(recent, recent[1:]):
        gap = max(1, current_index - previous_index)
        east_velocities.append((current.easting - previous.easting) / gap)
        north_velocities.append((current.northing - previous.northing) / gap)
        yaw_velocities.append(normalize_angle_deg(current.yaw_deg - previous.yaw_deg) / gap)
    velocity_e = float(np.median(east_velocities))
    velocity_n = float(np.median(north_velocities))
    speed = math.hypot(velocity_e, velocity_n)
    if float(maximum_speed_m_per_frame) > 0.0 and speed > float(maximum_speed_m_per_frame):
        scale = float(maximum_speed_m_per_frame) / speed
        velocity_e *= scale
        velocity_n *= scale
    yaw_velocity = float(np.median(yaw_velocities))
    if float(maximum_yaw_rate_deg_per_frame) > 0.0:
        yaw_velocity = float(
            np.clip(
                yaw_velocity,
                -float(maximum_yaw_rate_deg_per_frame),
                float(maximum_yaw_rate_deg_per_frame),
            )
        )
    prediction_gap = max(0, int(frame_index) - latest_index)
    return _SequentialPose(
        easting=latest.easting + prediction_gap * velocity_e,
        northing=latest.northing + prediction_gap * velocity_n,
        height_m=latest.height_m,
        yaw_deg=normalize_angle_deg(latest.yaw_deg + prediction_gap * yaw_velocity),
        pitch_deg=latest.pitch_deg,
        roll_deg=latest.roll_deg,
    )


def _pose_with_frame_height_pitch_prior(
    pose: _SequentialPose,
    frame,
) -> _SequentialPose:
    return _SequentialPose(
        easting=pose.easting,
        northing=pose.northing,
        height_m=float(frame.abs_height_m),
        yaw_deg=pose.yaw_deg,
        pitch_deg=float(frame.pitch_deg),
        roll_deg=pose.roll_deg,
    )


def _predicted_footprint_utm(
    pose: _SequentialPose,
    ground_height_m: float,
) -> tuple[float, float]:
    camera_to_world = camera_c2w_enu_from_dji(
        pose.yaw_deg,
        pose.pitch_deg,
        pose.roll_deg,
    )
    optical_axis = camera_to_world[:, 2]
    if optical_axis[2] >= -1e-6:
        return pose.easting, pose.northing
    ray_distance = (float(ground_height_m) - pose.height_m) / optical_axis[2]
    if not np.isfinite(ray_distance) or ray_distance <= 0.0:
        return pose.easting, pose.northing
    return (
        float(pose.easting + ray_distance * optical_axis[0]),
        float(pose.northing + ray_distance * optical_axis[1]),
    )


def _query_gsd_from_pose(
    sequence: SequenceData,
    pose: _SequentialPose,
    ground_height_m: float,
) -> float:
    camera_to_world = camera_c2w_enu_from_dji(
        pose.yaw_deg,
        pose.pitch_deg,
        pose.roll_deg,
    )
    optical_axis_down = abs(float(camera_to_world[2, 2]))
    relative_height_m = max(1.0, pose.height_m - float(ground_height_m))
    slant_range_m = relative_height_m / max(optical_axis_down, 1e-6)
    return slant_range_m / max(sequence.calibration.fx, 1e-6)


def _dynamic_crop_size_from_pose(
    sequence: SequenceData,
    pose: _SequentialPose,
    ground_height_m: float,
    rasters: RasterPair,
) -> int:
    query_gsd_m = _query_gsd_from_pose(sequence, pose, ground_height_m)
    footprint_m = min(sequence.calibration.width, sequence.calibration.height) * query_gsd_m
    return max(128, int(math.ceil(footprint_m / rasters.gsd_m)))


@dataclass(frozen=True)
class _WarpedRasterCrop:
    image_rgb: np.ndarray
    source_crop: object
    output_to_source: np.ndarray

    def sample_xyz(self, pixels_xy: np.ndarray):
        points = np.asarray(pixels_xy, dtype=np.float64).reshape(-1, 2)
        homogeneous = np.column_stack([points, np.ones(len(points), dtype=np.float64)])
        source_points = homogeneous @ self.output_to_source.T
        return self.source_crop.sample_xyz(source_points)


def _rotate_and_center_crop(crop, angle_deg: float, final_size_px: int) -> _WarpedRasterCrop:
    image = crop.image_rgb
    height, width = image.shape[:2]
    center = (width / 2.0, height / 2.0)
    source_to_rotated = cv2.getRotationMatrix2D(center, float(angle_deg), 1.0)
    cosine = abs(source_to_rotated[0, 0])
    sine = abs(source_to_rotated[0, 1])
    rotated_width = int(math.ceil(height * sine + width * cosine))
    rotated_height = int(math.ceil(height * cosine + width * sine))
    source_to_rotated[0, 2] += rotated_width / 2.0 - center[0]
    source_to_rotated[1, 2] += rotated_height / 2.0 - center[1]
    rotated = cv2.warpAffine(
        image,
        source_to_rotated,
        (rotated_width, rotated_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    size = min(int(final_size_px), rotated_width, rotated_height)
    x0 = max(0, (rotated_width - size) // 2)
    y0 = max(0, (rotated_height - size) // 2)
    output = rotated[y0 : y0 + size, x0 : x0 + size]
    output_to_rotated = np.array([[1.0, 0.0, x0], [0.0, 1.0, y0]], dtype=np.float64)
    output_to_source = cv2.invertAffineTransform(source_to_rotated)
    output_to_source = output_to_source @ np.vstack([output_to_rotated, [0.0, 0.0, 1.0]])
    return _WarpedRasterCrop(output, crop, output_to_source)


def _dynamic_crop_size_px(sequence: SequenceData, frame, rasters: RasterPair) -> int:
    optical_axis_down = abs(float(frame.camera_c2w_enu[2, 2]))
    slant_range_m = float(frame.rel_height_m) / max(optical_axis_down, 1e-6)
    query_gsd_m = slant_range_m / max(sequence.calibration.fx, 1e-6)
    footprint_m = min(sequence.calibration.width, sequence.calibration.height) * query_gsd_m
    return max(128, int(math.ceil(footprint_m / rasters.gsd_m)))


def _query_gsd_m(sequence: SequenceData, frame) -> float:
    optical_axis_down = abs(float(frame.camera_c2w_enu[2, 2]))
    slant_range_m = float(frame.rel_height_m) / max(optical_axis_down, 1e-6)
    return slant_range_m / max(sequence.calibration.fx, 1e-6)


def _solve_pose(
    query_points: np.ndarray,
    map_points: np.ndarray,
    crop,
    intrinsic: np.ndarray,
    *,
    reprojection_error_px: float,
    iterations: int,
    confidence: float,
    solver: str,
) -> tuple[np.ndarray, np.ndarray, int]:
    query = np.asarray(query_points, dtype=np.float64).reshape(-1, 2)
    map_pixels = np.asarray(map_points, dtype=np.float64).reshape(-1, 2)
    count = min(len(query), len(map_pixels))
    query = query[:count]
    map_pixels = map_pixels[:count]
    xyz, valid = crop.sample_xyz(map_pixels)
    valid &= np.isfinite(query).all(axis=1)
    query = query[valid]
    xyz = xyz[valid]
    if len(query) < 6:
        raise ValueError(f"too_few_2d3d_matches:{len(query)}")
    solver_flags = {
        "epnp": cv2.SOLVEPNP_EPNP,
        "sqpnp": cv2.SOLVEPNP_SQPNP,
    }
    try:
        flags = solver_flags[str(solver).lower()]
    except KeyError as exc:
        raise ValueError(f"Unsupported PnP solver: {solver}") from exc
    success, rvec, tvec, inliers = cv2.solvePnPRansac(
        xyz,
        query,
        np.asarray(intrinsic, dtype=np.float64),
        None,
        flags=flags,
        reprojectionError=float(reprojection_error_px),
        iterationsCount=int(iterations),
        confidence=float(confidence),
    )
    if not success or inliers is None or len(inliers) < 6:
        raise ValueError("pnp_ransac_failed")
    inlier_ids = inliers.reshape(-1)
    refined, rvec, tvec = cv2.solvePnP(
        xyz[inlier_ids],
        query[inlier_ids],
        np.asarray(intrinsic, dtype=np.float64),
        None,
        rvec,
        tvec,
        useExtrinsicGuess=True,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not refined:
        raise ValueError("pnp_refinement_failed")
    world_to_camera, _ = cv2.Rodrigues(rvec)
    camera_to_world = world_to_camera.T
    camera_center = (-camera_to_world @ tvec.reshape(3)).astype(np.float64)
    return camera_center, camera_to_world, int(len(inlier_ids))


def _save_match_visualization(
    output_path: Path,
    query_rgb: np.ndarray,
    map_rgb: np.ndarray,
    query_points: np.ndarray,
    map_points: np.ndarray,
) -> None:
    count = min(120, len(query_points), len(map_points))
    if count <= 0:
        return
    q = [cv2.KeyPoint(float(x), float(y), 1.0) for x, y in query_points[:count]]
    m = [cv2.KeyPoint(float(x), float(y), 1.0) for x, y in map_points[:count]]
    matches = [cv2.DMatch(index, index, 0.0) for index in range(count)]
    image = cv2.drawMatches(
        cv2.cvtColor(query_rgb, cv2.COLOR_RGB2BGR),
        q,
        cv2.cvtColor(map_rgb, cv2.COLOR_RGB2BGR),
        m,
        matches,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), image)


def run_oracle_crop_localization(
    sequence: SequenceData,
    rasters: RasterPair,
    matcher: MatcherFunction,
    *,
    crop_size_px: int = 1024,
    reprojection_error_px: float = 8.0,
    pnp_iterations: int = 2000,
    pnp_confidence: float = 0.999,
    visualize_dir: str | Path | None = None,
    rotate_reference_by_yaw: bool = False,
    matching_resize_ratio: float = 1.0,
    equalize_matching_gsd: bool = False,
    pnp_solver: str = "epnp",
) -> list[Prediction]:
    """Run a matcher/PnP baseline using the published oracle-crop protocol.

    The GT pose is used only to choose the reference-map crop. The estimated
    camera pose comes exclusively from matcher correspondences and PnP.
    """
    predictions: list[Prediction] = []
    vis_root = Path(visualize_dir) if visualize_dir else None
    for frame in tqdm(sequence.frames, desc=sequence.name, unit="frame", leave=False):
        started = time.perf_counter()
        try:
            center_e, center_n = footprint_center_utm(frame)
            final_crop_size = (
                int(crop_size_px)
                if int(crop_size_px) > 0
                else _dynamic_crop_size_px(sequence, frame, rasters)
            )
            if rotate_reference_by_yaw:
                pre_crop_size = int(math.ceil(final_crop_size * 2.0))
                source_crop = rasters.crop_centered(center_e, center_n, pre_crop_size)
                crop = _rotate_and_center_crop(source_crop, frame.yaw_deg, final_crop_size)
            else:
                crop = rasters.crop_centered(center_e, center_n, final_crop_size)
            query_rgb = read_rgb(frame.image_path)
            query_scale = min(1.0, max(float(matching_resize_ratio), 1e-3))
            map_scale = 1.0
            if equalize_matching_gsd:
                map_scale = query_scale * rasters.gsd_m / max(_query_gsd_m(sequence, frame), 1e-6)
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
            query_points /= query_scale
            map_points /= map_scale
            if confidence is not None:
                confidence = np.asarray(confidence, dtype=np.float64).reshape(-1)
                count = min(len(query_points), len(map_points), len(confidence))
                order = np.argsort(confidence[:count])[::-1]
                query_points = query_points[:count][order]
                map_points = map_points[:count][order]
            center, camera_to_world, inlier_count = _solve_pose(
                query_points,
                map_points,
                crop,
                sequence.calibration.matrix,
                reprojection_error_px=reprojection_error_px,
                iterations=pnp_iterations,
                confidence=pnp_confidence,
                solver=pnp_solver,
            )
            yaw, pitch, roll = dji_attitude_from_camera_c2w_enu(camera_to_world)
            if vis_root is not None:
                _save_match_visualization(
                    vis_root / f"{frame.index:05d}_{frame.name}.jpg",
                    query_rgb,
                    crop.image_rgb,
                    query_points,
                    map_points,
                )
            predictions.append(
                Prediction(
                    frame_index=frame.index,
                    easting=float(center[0]),
                    northing=float(center[1]),
                    yaw_deg=float(yaw),
                    height_m=float(center[2]),
                    pitch_deg=float(pitch),
                    roll_deg=float(roll),
                    success=True,
                    runtime_sec=time.perf_counter() - started,
                    source=f"matcher_pnp_inliers_{inlier_count}",
                )
            )
        except Exception as exc:
            predictions.append(
                Prediction(
                    frame_index=frame.index,
                    easting=None,
                    northing=None,
                    yaw_deg=None,
                    success=False,
                    runtime_sec=time.perf_counter() - started,
                    source="matcher_pnp_failure",
                    failure_reason=f"{type(exc).__name__}: {exc}",
                )
            )
    return predictions


def run_sequential_crop_localization(
    sequence: SequenceData,
    rasters: RasterPair,
    matcher: MatcherFunction,
    *,
    crop_size_px: int = 0,
    search_scales: tuple[float, ...] = (1.0, 1.5, 2.0),
    minimum_pnp_inliers: int = 12,
    maximum_position_innovation_m: float = 0.0,
    maximum_yaw_innovation_deg: float = 90.0,
    maximum_relative_height_deviation: float = 0.75,
    maximum_pitch_innovation_deg: float = 20.0,
    velocity_history: int = 5,
    maximum_speed_m_per_frame: float = 75.0,
    maximum_yaw_rate_deg_per_frame: float = 30.0,
    reprojection_error_px: float = 5.0,
    pnp_iterations: int = 10_000,
    pnp_confidence: float = 0.999,
    visualize_dir: str | Path | None = None,
    rotate_reference_by_yaw: bool = True,
    matching_resize_ratio: float = 0.4,
    equalize_matching_gsd: bool = True,
    pnp_solver: str = "sqpnp",
    use_per_frame_height_pitch_prior: bool = True,
) -> list[Prediction]:
    """Run first-frame-anchored OrthoLoC without later-frame position/yaw priors.

    The first pose and its ground-height offset define the global gauge. Later
    frames use constant-velocity propagation of accepted positions and yaw,
    followed by local cross-view matching and DSM-backed PnP. When enabled,
    per-frame height and pitch are treated as onboard sensor measurements. A
    failed update keeps the propagated pose after progressively expanding the
    current search.
    """
    if not sequence.frames:
        return []
    scales = tuple(float(scale) for scale in search_scales if float(scale) >= 1.0)
    if not scales:
        raise ValueError("search_scales must contain at least one value >= 1")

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
            runtime_sec=0.0,
            source="first_frame_gt_anchor",
        )
    ]
    vis_root = Path(visualize_dir) if visualize_dir else None

    for frame in tqdm(sequence.frames[1:], desc=sequence.name, unit="frame", leave=False):
        started = time.perf_counter()
        predicted = _predict_sequential_pose(
            accepted,
            frame.index,
            velocity_history=velocity_history,
            maximum_speed_m_per_frame=maximum_speed_m_per_frame,
            maximum_yaw_rate_deg_per_frame=maximum_yaw_rate_deg_per_frame,
        )
        if use_per_frame_height_pitch_prior:
            predicted = _pose_with_frame_height_pitch_prior(predicted, frame)
        query_rgb = read_rgb(frame.image_path)
        query_scale = min(1.0, max(float(matching_resize_ratio), 1e-3))
        query_match = (
            cv2.resize(query_rgb, None, fx=query_scale, fy=query_scale, interpolation=cv2.INTER_AREA)
            if query_scale != 1.0
            else query_rgb
        )
        query_gsd_m = _query_gsd_from_pose(sequence, predicted, ground_height_m)
        base_crop_size = (
            int(crop_size_px)
            if int(crop_size_px) > 0
            else _dynamic_crop_size_from_pose(sequence, predicted, ground_height_m, rasters)
        )
        center_e, center_n = _predicted_footprint_utm(predicted, ground_height_m)
        failures: list[str] = []
        solved_pose: _SequentialPose | None = None
        solved_inliers = 0
        solved_scale = scales[0]

        for attempt, search_scale in enumerate(scales):
            final_crop_size = max(128, int(math.ceil(base_crop_size * search_scale)))
            try:
                if rotate_reference_by_yaw:
                    pre_crop_size = int(math.ceil(final_crop_size * 2.0))
                    source_crop = rasters.crop_centered(center_e, center_n, pre_crop_size)
                    crop = _rotate_and_center_crop(
                        source_crop,
                        predicted.yaw_deg,
                        final_crop_size,
                    )
                else:
                    crop = rasters.crop_centered(center_e, center_n, final_crop_size)

                map_scale = 1.0
                if equalize_matching_gsd:
                    map_scale = query_scale * rasters.gsd_m / max(query_gsd_m, 1e-6)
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
                query_points /= query_scale
                map_points /= map_scale
                if confidence is not None:
                    confidence = np.asarray(confidence, dtype=np.float64).reshape(-1)
                    count = min(len(query_points), len(map_points), len(confidence))
                    order = np.argsort(confidence[:count])[::-1]
                    query_points = query_points[:count][order]
                    map_points = map_points[:count][order]
                if vis_root is not None:
                    _save_match_visualization(
                        vis_root
                        / f"{frame.index:05d}_{frame.name}_search_{attempt}_{search_scale:g}x.jpg",
                        query_rgb,
                        crop.image_rgb,
                        query_points,
                        map_points,
                    )

                camera_center, camera_to_world, inlier_count = _solve_pose(
                    query_points,
                    map_points,
                    crop,
                    sequence.calibration.matrix,
                    reprojection_error_px=reprojection_error_px,
                    iterations=pnp_iterations,
                    confidence=pnp_confidence,
                    solver=pnp_solver,
                )
                yaw, pitch, roll = dji_attitude_from_camera_c2w_enu(camera_to_world)
                candidate = _SequentialPose(
                    easting=float(camera_center[0]),
                    northing=float(camera_center[1]),
                    height_m=float(camera_center[2]),
                    yaw_deg=float(yaw),
                    pitch_deg=float(pitch),
                    roll_deg=float(roll),
                )
                if inlier_count < int(minimum_pnp_inliers):
                    raise ValueError(f"too_few_pnp_inliers:{inlier_count}")
                values = np.array(
                    [
                        candidate.easting,
                        candidate.northing,
                        candidate.height_m,
                        candidate.yaw_deg,
                        candidate.pitch_deg,
                        candidate.roll_deg,
                    ],
                    dtype=np.float64,
                )
                if not np.isfinite(values).all():
                    raise ValueError("non_finite_pose")
                relative_height_m = candidate.height_m - ground_height_m
                reference_relative_height_m = (
                    float(frame.rel_height_m)
                    if use_per_frame_height_pitch_prior
                    else initial_relative_height_m
                )
                height_limit_m = initial_relative_height_m * float(
                    maximum_relative_height_deviation
                )
                if (
                    float(maximum_relative_height_deviation) > 0.0
                    and abs(relative_height_m - reference_relative_height_m) > height_limit_m
                ):
                    raise ValueError(
                        f"height_innovation:{abs(relative_height_m - reference_relative_height_m):.2f}"
                        f">{height_limit_m:.2f}"
                    )
                if not 1.0 <= abs(candidate.pitch_deg) <= 89.9:
                    raise ValueError(f"implausible_pitch:{candidate.pitch_deg:.2f}")
                reference_pitch_deg = (
                    float(frame.pitch_deg)
                    if use_per_frame_height_pitch_prior
                    else first_pose.pitch_deg
                )
                pitch_innovation_deg = abs(candidate.pitch_deg - reference_pitch_deg)
                if (
                    float(maximum_pitch_innovation_deg) > 0.0
                    and pitch_innovation_deg > float(maximum_pitch_innovation_deg)
                ):
                    raise ValueError(
                        f"pitch_innovation:{pitch_innovation_deg:.2f}>"
                        f"{float(maximum_pitch_innovation_deg):.2f}"
                    )
                position_innovation_m = math.hypot(
                    candidate.easting - predicted.easting,
                    candidate.northing - predicted.northing,
                )
                position_limit_m = float(maximum_position_innovation_m)
                if position_limit_m <= 0.0:
                    position_limit_m = max(75.0, 0.5 * base_crop_size * rasters.gsd_m)
                if position_innovation_m > position_limit_m:
                    raise ValueError(
                        f"position_innovation:{position_innovation_m:.2f}>{position_limit_m:.2f}"
                    )
                yaw_innovation_deg = abs(normalize_angle_deg(candidate.yaw_deg - predicted.yaw_deg))
                if (
                    float(maximum_yaw_innovation_deg) > 0.0
                    and yaw_innovation_deg > float(maximum_yaw_innovation_deg)
                ):
                    raise ValueError(
                        f"yaw_innovation:{yaw_innovation_deg:.2f}>"
                        f"{float(maximum_yaw_innovation_deg):.2f}"
                    )
                solved_pose = (
                    _pose_with_frame_height_pitch_prior(candidate, frame)
                    if use_per_frame_height_pitch_prior
                    else candidate
                )
                solved_inliers = inlier_count
                solved_scale = search_scale
                break
            except Exception as exc:
                failures.append(f"{search_scale:g}x={type(exc).__name__}:{exc}")

        runtime_sec = time.perf_counter() - started
        if solved_pose is not None:
            accepted.append((frame.index, solved_pose))
            predictions.append(
                Prediction(
                    frame_index=frame.index,
                    easting=solved_pose.easting,
                    northing=solved_pose.northing,
                    yaw_deg=solved_pose.yaw_deg,
                    height_m=solved_pose.height_m,
                    pitch_deg=solved_pose.pitch_deg,
                    roll_deg=solved_pose.roll_deg,
                    success=True,
                    runtime_sec=runtime_sec,
                    source=f"sequential_matcher_pnp_{solved_scale:g}x_inliers_{solved_inliers}",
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
                    source="sequential_motion_propagation_after_failure",
                    failure_reason="; ".join(failures),
                )
            )
    return predictions
