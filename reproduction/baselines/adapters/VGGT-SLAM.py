from __future__ import annotations

import argparse
import contextlib
import gc
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from tqdm.auto import tqdm


from baseline_runtime import BASE_DIR, source_path, resource, repository_root, output_root
METHOD_ROOT = source_path('VGGT-SLAM')
OTHER_METHODS_ROOT = BASE_DIR
WORKSPACE_ROOT = repository_root()
MINIMA_ROOT = source_path("MINIMA")
MINIMA_WEIGHTS = resource("minima_weights")
for path in (str(OTHER_METHODS_ROOT), str(METHOD_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from benchmark_common import Prediction, RasterPair, evaluate_sequence, load_sequence, summarize_result_root
from benchmark_common.cli import add_common_arguments, selected_sequence_paths, write_validation_report
from benchmark_common.dataset import read_rgb
from benchmark_common.framewise import _rotate_and_center_crop, _solve_pose


def wrap_degrees(value: float) -> float:
    return float((float(value) + 180.0) % 360.0 - 180.0)


DEFAULT_MODEL = resource("vggt_weights")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run VGGT-SLAM on Thermal-UAV-v2")
    add_common_arguments(parser)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--submap-size", type=int, default=16)
    parser.add_argument("--overlapping-window-size", type=int, default=1)
    parser.add_argument("--scale-window-size", type=int, default=10)
    parser.add_argument(
        "--pairwise-submap-scale",
        action="store_true",
        help="Use VGGT-SLAM's cumulative pairwise scale instead of ScalLoc's fixed first-window scale",
    )
    parser.add_argument("--max-loops", type=int, default=0)
    parser.add_argument(
        "--graph-backend", choices=("numpy", "gtsam", "auto"), default="numpy"
    )
    parser.add_argument("--min-disparity", type=float, default=50.0)
    parser.add_argument("--keyframes-only", action="store_true")
    parser.add_argument(
        "--first-window-sim2-anchor",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fit one map-based Sim2 from MINIMA-RoMa localizations in the first window.",
    )
    parser.add_argument("--anchor-frame-count", type=int, default=4)
    parser.add_argument("--anchor-crop-size-px", type=int, default=1024)
    parser.add_argument("--anchor-ransac-threshold-m", type=float, default=15.0)
    parser.add_argument("--anchor-max-prior-delta-m", type=float, default=120.0)
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = output_root() / "VGGT-SLAM"
    return args


def dependency_status(
    model_path: Path, graph_backend: str, first_window_sim2_anchor: bool
) -> dict[str, object]:
    required_modules = ["torch", "safetensors"]
    if graph_backend == "gtsam":
        required_modules.append("gtsam")
    modules = {name: importlib.util.find_spec(name) is not None for name in required_modules}
    files = {str(model_path.resolve()): model_path.is_file()}
    if first_window_sim2_anchor:
        modules.update({name: importlib.util.find_spec(name) is not None for name in ("cv2",)})
        files[str(MINIMA_WEIGHTS)] = MINIMA_WEIGHTS.is_file()
    return {"modules": modules, "files": files, "ok": all(modules.values()) and all(files.values())}


def build_minima_matcher(seed: int = 42):
    if str(MINIMA_ROOT) not in sys.path:
        sys.path.insert(0, str(MINIMA_ROOT))
    from MINIMA_match1 import MINIMA_Init, MINIMA_match

    previous_cwd = Path.cwd()
    try:
        os.chdir(WORKSPACE_ROOT)
        model = MINIMA_Init("MINIMA_Roma")
    finally:
        os.chdir(previous_cwd)

    def match(query_rgb: np.ndarray, map_rgb: np.ndarray):
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        query_bgr = cv2.cvtColor(query_rgb, cv2.COLOR_RGB2BGR)
        map_bgr = cv2.cvtColor(map_rgb, cv2.COLOR_RGB2BGR)
        query_points, map_points, confidence = MINIMA_match(
            query_bgr,
            map_bgr,
            model,
            save_path="",
            ransac_name="matches.jpg",
            need_ransac=False,
            show_matches=False,
        )
        return (
            np.asarray(query_points, dtype=np.float64).reshape(-1, 2),
            np.asarray(map_points, dtype=np.float64).reshape(-1, 2),
            np.asarray(confidence, dtype=np.float64).reshape(-1),
        )

    return match


def build_vggt_model(model_path: Path):
    from main import load_vggt_model

    print("Loading shared VGGT model once")
    return load_vggt_model(model_path)


def _fit_sim2(source_xy: np.ndarray, target_xy: np.ndarray) -> np.ndarray:
    source = np.asarray(source_xy, dtype=np.float64).reshape(-1, 2)
    target = np.asarray(target_xy, dtype=np.float64).reshape(-1, 2)
    if len(source) < 2 or len(target) != len(source):
        raise ValueError("At least two paired points are required for Sim2")
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    source_centered = source - source_mean
    target_centered = target - target_mean
    variance = float(np.sum(source_centered * source_centered))
    if variance <= 1e-12:
        raise ValueError("Degenerate local camera positions for Sim2")
    u, singular, vt = np.linalg.svd(source_centered.T @ target_centered)
    correction = np.eye(2)
    if np.linalg.det(vt.T @ u.T) < 0.0:
        correction[-1, -1] = -1.0
    rotation = vt.T @ correction @ u.T
    scale = float(np.sum(singular * np.diag(correction)) / variance)
    if not np.isfinite(scale) or scale <= 1e-9:
        raise ValueError(f"Invalid Sim2 scale: {scale}")
    matrix = np.zeros((2, 3), dtype=np.float64)
    matrix[:, :2] = scale * rotation
    matrix[:, 2] = target_mean - matrix[:, :2] @ source_mean
    return matrix


def _ransac_sim2(
    source_xy: np.ndarray,
    target_xy: np.ndarray,
    threshold_m: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    source = np.asarray(source_xy, dtype=np.float64).reshape(-1, 2)
    target = np.asarray(target_xy, dtype=np.float64).reshape(-1, 2)
    best_matrix = None
    best_inliers = None
    best_score = (-1, float("inf"))
    for first in range(len(source)):
        for second in range(first + 1, len(source)):
            try:
                candidate = _fit_sim2(source[[first, second]], target[[first, second]])
            except ValueError:
                continue
            predicted = source @ candidate[:, :2].T + candidate[:, 2]
            residual = np.linalg.norm(predicted - target, axis=1)
            inliers = residual <= float(threshold_m)
            score = (int(inliers.sum()), -float(np.mean(residual[inliers])) if inliers.any() else -float("inf"))
            if score > best_score:
                best_matrix, best_inliers, best_score = candidate, inliers, score
    if best_matrix is None or best_inliers is None or int(best_inliers.sum()) < 3:
        raise ValueError("First-window Sim2 RANSAC found fewer than three inliers")
    matrix = _fit_sim2(source[best_inliers], target[best_inliers])
    # The benchmark protocol anchors the first camera exactly.
    matrix[:, 2] += target[0] - (matrix[:, :2] @ source[0] + matrix[:, 2])
    predicted = source @ matrix[:, :2].T + matrix[:, 2]
    residual = np.linalg.norm(predicted - target, axis=1)
    scale = float(np.sqrt(max(np.linalg.det(matrix[:, :2]), 0.0)))
    theta = float(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0])))
    return matrix, best_inliers, {
        "scale_m_per_local": scale,
        "theta_deg": theta,
        "rmse_m": float(np.sqrt(np.mean(residual[best_inliers] ** 2))),
        "max_residual_m": float(np.max(residual[best_inliers])),
    }


def _native_local_geometry(path: Path, sequence):
    rows = np.loadtxt(path, dtype=np.float64, ndmin=2)
    if rows.shape[1] != 8:
        raise ValueError(f"Unexpected VGGT-SLAM pose format: {rows.shape}")
    # Overlap frames are logged twice. The later row carries the optimized pose.
    row_by_frame = {int(round(row[0])): row for row in rows}
    frame_ids = np.array(sorted(row_by_frame), dtype=np.int64)
    unique_rows = np.stack([row_by_frame[int(frame_id)] for frame_id in frame_ids])
    local_positions = unique_rows[:, 1:4]
    pitch = math.radians(abs(float(sequence.frames[0].pitch_deg)))
    local_xy = np.column_stack(
        [
            local_positions[:, 0],
            -math.sin(pitch) * local_positions[:, 1]
            + math.cos(pitch) * local_positions[:, 2],
        ]
    )
    return unique_rows, frame_ids, local_xy


def parse_and_anchor_poses(
    path: Path,
    sequence,
    total_runtime: float,
    metric_scale: float,
    sim2_matrix: np.ndarray | None = None,
) -> list[Prediction]:
    rows, frame_ids, local_xy = _native_local_geometry(path, sequence)
    pitch = math.radians(abs(float(sequence.frames[0].pitch_deg)))
    gt_yaw = float(sequence.frames[0].yaw_deg)
    angle = math.radians(-gt_yaw)
    cosine, sine = math.cos(angle), math.sin(angle)
    initial_linear = float(metric_scale) * np.array(
        [[cosine, -sine], [sine, cosine]], dtype=np.float64)
    first_utm = np.array([sequence.frames[0].easting, sequence.frames[0].northing])
    if sim2_matrix is None:
        linear = initial_linear
        translation = first_utm - linear @ local_xy[0]
        yaw_correction_deg = 0.0
        source = "vggt_slam_first_frame_pose_and_height_scale"
    else:
        matrix = np.asarray(sim2_matrix, dtype=np.float64).reshape(2, 3)
        linear = matrix[:, :2]
        translation = matrix[:, 2]
        # The map Sim2 rotation describes the trajectory coordinate frame. Camera
        # attitude remains anchored by the exact first-frame yaw plus VGGT's
        # relative rotations; coupling the two would unpin the first-frame pose.
        yaw_correction_deg = 0.0
        source = "vggt_slam_first_window_map_sim2"

    rotations = Rotation.from_quat(rows[:, 4:8]).as_matrix()
    forward = np.einsum("nij,j->ni", rotations, np.array([0.0, 0.0, 1.0]))
    forward_xy = np.column_stack(
        [
            forward[:, 0],
            -math.sin(pitch) * forward[:, 1] + math.cos(pitch) * forward[:, 2],
        ]
    )
    local_yaw = np.degrees(np.arctan2(forward_xy[:, 0], forward_xy[:, 1]))
    local_yaw = np.degrees(np.unwrap(np.radians(local_yaw)))
    local_yaw -= local_yaw[0]
    runtime = total_runtime / max(len(rows), 1)
    predictions: list[Prediction] = []
    for row_index, row in enumerate(rows):
        frame_index = int(frame_ids[row_index])
        global_position = linear @ local_xy[row_index] + translation
        predictions.append(
            Prediction(
                frame_index=frame_index,
                easting=float(global_position[0]),
                northing=float(global_position[1]),
                yaw_deg=float(wrap_degrees(
                    gt_yaw + local_yaw[row_index] - yaw_correction_deg
                )),
                success=True,
                runtime_sec=runtime,
                source=source,
            )
        )
    return predictions


def _localize_map_anchor(
    sequence,
    frame_index: int,
    prior: Prediction,
    rasters: RasterPair,
    matcher,
    crop_size_px: int,
) -> tuple[np.ndarray, int, dict[str, float]]:
    frame = sequence.frames[int(frame_index)]
    pitch_deg = float(sequence.frames[0].pitch_deg)
    relative_height_m = float(sequence.frames[0].rel_height_m)
    down_deg = abs(pitch_deg)
    if not 0.1 < down_deg < 89.9:
        raise ValueError(f"Invalid first-frame pitch for map anchor: {pitch_deg}")
    ground_range_m = relative_height_m / math.tan(math.radians(down_deg))
    yaw_rad = math.radians(float(prior.yaw_deg))
    footprint_center = np.array(
        [
            float(prior.easting) + math.sin(yaw_rad) * ground_range_m,
            float(prior.northing) + math.cos(yaw_rad) * ground_range_m,
        ],
        dtype=np.float64,
    )
    final_crop_size = max(256, int(crop_size_px))
    source_crop = rasters.crop_centered(
        footprint_center[0], footprint_center[1], int(math.ceil(final_crop_size * 2.0))
    )
    crop = _rotate_and_center_crop(source_crop, float(prior.yaw_deg), final_crop_size)
    query_rgb = read_rgb(frame.image_path)

    query_scale = 0.4
    optical_axis_down = abs(float(sequence.frames[0].camera_c2w_enu[2, 2]))
    query_gsd_m = (
        relative_height_m
        / max(optical_axis_down, 1e-6)
        / max(float(sequence.calibration.fx), 1e-6)
    )
    map_scale = query_scale * rasters.gsd_m / max(query_gsd_m, 1e-6)
    query_match = cv2.resize(
        query_rgb, None, fx=query_scale, fy=query_scale, interpolation=cv2.INTER_AREA
    )
    map_match = cv2.resize(
        crop.image_rgb,
        None,
        fx=map_scale,
        fy=map_scale,
        interpolation=cv2.INTER_AREA if map_scale < 1.0 else cv2.INTER_LINEAR,
    )
    query_points, map_points, confidence = matcher(query_match, map_match)
    count = min(len(query_points), len(map_points), len(confidence))
    if count < 30:
        raise ValueError(f"Too few MINIMA matches for frame {frame_index}: {count}")
    order = np.argsort(confidence[:count])[::-1]
    query_points = query_points[:count][order] / query_scale
    map_points = map_points[:count][order] / map_scale
    center, _camera_to_world, inlier_count = _solve_pose(
        query_points,
        map_points,
        crop,
        sequence.calibration.matrix,
        reprojection_error_px=5.0,
        iterations=10_000,
        confidence=0.999,
        solver="sqpnp",
    )
    absolute_xy = np.asarray(center[:2], dtype=np.float64)
    prior_xy = np.array([prior.easting, prior.northing], dtype=np.float64)
    return absolute_xy, int(inlier_count), {
        "prior_delta_m": float(np.linalg.norm(absolute_xy - prior_xy)),
        "crop_center_easting": float(footprint_center[0]),
        "crop_center_northing": float(footprint_center[1]),
        "query_gsd_m": float(query_gsd_m),
        "map_resize_scale": float(map_scale),
    }


def estimate_first_window_map_sim2(
    pose_path: Path,
    sequence,
    preliminary: list[Prediction],
    rasters: RasterPair,
    matcher,
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[str, object]]:
    _rows, frame_ids, local_xy = _native_local_geometry(pose_path, sequence)
    frame_to_local = {int(frame_id): local_xy[index] for index, frame_id in enumerate(frame_ids)}
    prior_by_frame = {int(item.frame_index): item for item in preliminary}
    window_ids = [
        int(frame_id) for frame_id in frame_ids
        if int(frame_id) < min(int(args.scale_window_size), len(sequence.frames))
    ]
    if len(window_ids) < 3:
        raise ValueError("Too few native first-window poses for map Sim2")
    selection_count = min(max(3, int(args.anchor_frame_count)), len(window_ids))
    selected = sorted({
        window_ids[int(round(index))]
        for index in np.linspace(0, len(window_ids) - 1, selection_count)
    })
    first_frame_id = int(window_ids[0])
    source_points = [frame_to_local[first_frame_id]]
    target_points = [[sequence.frames[0].easting, sequence.frames[0].northing]]
    anchor_records: list[dict[str, object]] = [{
        "frame_index": first_frame_id,
        "source": "first_frame_gt_position",
        "accepted": True,
        "target_utm": target_points[0],
    }]
    for frame_id in selected:
        if frame_id == first_frame_id:
            continue
        record: dict[str, object] = {"frame_index": int(frame_id), "source": "minima_roma_pnp"}
        try:
            absolute_xy, inliers, details = _localize_map_anchor(
                sequence,
                frame_id,
                prior_by_frame[frame_id],
                rasters,
                matcher,
                args.anchor_crop_size_px,
            )
            record.update(details)
            record["pnp_inliers"] = int(inliers)
            record["target_utm"] = absolute_xy.tolist()
            accepted = bool(
                inliers >= 30
                and float(details["prior_delta_m"]) <= float(args.anchor_max_prior_delta_m)
            )
            record["accepted"] = accepted
            if accepted:
                source_points.append(frame_to_local[frame_id])
                target_points.append(absolute_xy)
        except Exception as exc:
            record.update({"accepted": False, "failure": f"{type(exc).__name__}: {exc}"})
        anchor_records.append(record)
    if len(source_points) < 3:
        raise ValueError(f"Only {len(source_points)} usable first-window map anchors")
    matrix, inlier_mask, stats = _ransac_sim2(
        np.asarray(source_points),
        np.asarray(target_points),
        args.anchor_ransac_threshold_m,
    )
    height_scale = float(
        sequence.frames[0].rel_height_m
        / json.loads((pose_path.parent / "first_window_metric_scale.json").read_text(encoding="utf-8"))[
            "first_camera_height_local"
        ]
    )
    scale_ratio = float(stats["scale_m_per_local"] / height_scale)
    if not 0.4 <= scale_ratio <= 2.5:
        raise ValueError(f"Map Sim2 scale ratio is implausible: {scale_ratio}")
    diagnostics: dict[str, object] = {
        "accepted": True,
        "source": "first_window_minima_roma_camera_positions",
        "matrix": matrix.tolist(),
        "height_scale_m_per_local": height_scale,
        "map_to_height_scale_ratio": scale_ratio,
        "selected_frame_ids": selected,
        "usable_anchor_count": int(len(source_points)),
        "ransac_inlier_count": int(inlier_mask.sum()),
        "ransac_threshold_m": float(args.anchor_ransac_threshold_m),
        **stats,
        "anchors": anchor_records,
    }
    return matrix, diagnostics


def run_sequence_native(
    sequence,
    output: Path,
    args: argparse.Namespace,
    rasters: RasterPair | None = None,
    matcher=None,
    vggt_model=None,
) -> tuple[list[Prediction], dict[str, object]]:
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    pose_path = output / "native_poses.txt"
    scale_path = output / "first_window_metric_scale.json"
    if vggt_model is None:
        raise RuntimeError("Persistent VGGT batch runner requires a preloaded model")
    from main import run_pipeline

    native_args = argparse.Namespace(
        image_folder=str(sequence.root / "Thermal"),
        vis_map=False,
        vis_imgs=False,
        vis_voxel_size=None,
        run_os=False,
        vis_flow=False,
        log_results=True,
        skip_dense_log=True,
        log_path=str(pose_path),
        submap_size=args.submap_size,
        overlapping_window_size=args.overlapping_window_size,
        first_submap_size=args.scale_window_size,
        max_loops=args.max_loops,
        min_disparity=args.min_disparity,
        conf_threshold=25.0,
        lc_thres=0.95,
        headless=True,
        all_frames=not args.keyframes_only,
        model_path=str(args.model_path),
        max_frames=args.max_frames,
        scale_diagnostics_path=str(scale_path),
        scale_confidence_percentile=2.0,
        fixed_inter_submap_scale=not args.pairwise_submap_scale,
        graph_backend=args.graph_backend,
    )
    started = time.perf_counter()
    with (
        (output / "native_stdout.log").open("w", encoding="utf-8") as stdout,
        (output / "native_stderr.log").open("w", encoding="utf-8") as stderr,
        contextlib.redirect_stdout(stdout),
        contextlib.redirect_stderr(stderr),
    ):
        run_pipeline(native_args, model=vggt_model)
    native_elapsed = time.perf_counter() - started
    scale_diagnostics = json.loads(scale_path.read_text(encoding="utf-8"))
    if not bool(scale_diagnostics.get("accepted")):
        raise RuntimeError(
            f"First-window metric scale failed: {scale_diagnostics.get('reason', 'unknown')}"
        )
    relative_height = float(sequence.frames[0].rel_height_m)
    local_height = float(scale_diagnostics["first_camera_height_local"])
    metric_scale = relative_height / local_height
    if not np.isfinite(metric_scale) or metric_scale <= 0.0:
        raise RuntimeError(f"Invalid first-window metric scale: {metric_scale}")
    scale_diagnostics.update(
        {
            "relative_height_m": relative_height,
            "local_to_meter": float(metric_scale),
        }
    )
    scale_path.write_text(json.dumps(scale_diagnostics, indent=2), encoding="utf-8")
    preliminary = parse_and_anchor_poses(
        pose_path, sequence, native_elapsed, metric_scale
    )
    sim2_matrix = None
    sim2_diagnostics: dict[str, object] = {
        "accepted": False,
        "reason": "disabled",
    }
    if args.first_window_sim2_anchor:
        if rasters is None or matcher is None:
            raise RuntimeError("Map Sim2 anchor requires DOP/DSM rasters and MINIMA-RoMa")
        try:
            sim2_matrix, sim2_diagnostics = estimate_first_window_map_sim2(
                pose_path, sequence, preliminary, rasters, matcher, args
            )
        except Exception as exc:
            sim2_diagnostics = {
                "accepted": False,
                "reason": f"{type(exc).__name__}: {exc}",
            }
    (output / "first_window_sim2_anchor.json").write_text(
        json.dumps(sim2_diagnostics, indent=2), encoding="utf-8"
    )
    elapsed = time.perf_counter() - started
    return (
        parse_and_anchor_poses(
            pose_path, sequence, elapsed, metric_scale, sim2_matrix=sim2_matrix
        ),
        {
            "height_scale": scale_diagnostics,
            "map_sim2": sim2_diagnostics,
        },
    )


def main() -> int:
    args = parse_args()
    sequences = selected_sequence_paths(args)
    dependencies = dependency_status(
        args.model_path, args.graph_backend, args.first_window_sim2_anchor
    )
    validation_dir = args.output_dir / "_validation" / "VGGT-SLAM"
    report_path = write_validation_report(
        validation_dir,
        "VGGT-SLAM",
        sequences,
        dependencies,
        extra={
            "protocol": "first_window_map_sim2_or_height_scale_fallback",
            "process_all_frames": not args.keyframes_only,
            "graph_backend": args.graph_backend,
            "first_window_sim2_anchor": args.first_window_sim2_anchor,
        },
    )
    if args.validate_only:
        print(f"Validation report: {report_path}")
        return 0 if dependencies["ok"] else 2
    if not dependencies["ok"]:
        raise RuntimeError(f"VGGT-SLAM dependency validation failed; inspect {report_path}")

    method_name = "VGGT-SLAM"
    method_output = args.output_dir / method_name
    vggt_started = time.perf_counter()
    vggt_model = build_vggt_model(args.model_path)
    vggt_load_time = time.perf_counter() - vggt_started
    matcher = build_minima_matcher() if args.first_window_sim2_anchor else None
    rasters = RasterPair(args.dop, args.dsm) if args.first_window_sim2_anchor else None
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "shared_resources.json").write_text(
        json.dumps(
            {
                "vggt_model": str(args.model_path.resolve()),
                "vggt_load_time_sec": vggt_load_time,
                "minima_roma_loaded_once": matcher is not None,
                "map_loaded_once": rasters is not None,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    try:
        for sequence_path in tqdm(sequences, desc=method_name, unit="trajectory"):
            output = method_output / sequence_path.name
            if (output / "sequence_metrics.json").is_file() and not args.overwrite:
                continue
            sequence = load_sequence(sequence_path, max_frames=args.max_frames)
            failure = ""
            failure_path = output / "sequence_failure.txt"
            if failure_path.is_file():
                failure_path.unlink()
            started = time.perf_counter()
            scale_diagnostics: dict[str, object] = {}
            try:
                predictions, scale_diagnostics = run_sequence_native(
                    sequence,
                    output,
                    args,
                    rasters=rasters,
                    matcher=matcher,
                    vggt_model=vggt_model,
                )
            except Exception as exc:
                predictions = [
                    Prediction(
                        frame_index=0,
                        easting=None,
                        northing=None,
                        yaw_deg=None,
                        success=False,
                        runtime_sec=time.perf_counter() - started,
                        source="native_sequence_failure",
                        failure_reason=f"{type(exc).__name__}: {exc}",
                    )
                ]
                failure = f"{type(exc).__name__}: {exc}"
                output.mkdir(parents=True, exist_ok=True)
                failure_path.write_text(failure, encoding="utf-8")
            evaluate_sequence(
                method_name,
                sequence,
                predictions,
                output,
                metadata={
                    "protocol": "first_window_map_sim2_or_height_scale_fallback",
                    "submap_size": args.submap_size,
                    "scale_window_size": args.scale_window_size,
                    "fixed_first_window_scale": not args.pairwise_submap_scale,
                    "first_window_sim2_anchor": args.first_window_sim2_anchor,
                    "anchor_frame_count": args.anchor_frame_count,
                    "anchor_crop_size_px": args.anchor_crop_size_px,
                    "max_loops": args.max_loops,
                    "graph_backend": args.graph_backend,
                    "first_window_metric_scale": scale_diagnostics,
                    "native_sequence_failure": failure,
                },
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        if rasters is not None:
            rasters.close()
    summarize_result_root(method_output, method_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
