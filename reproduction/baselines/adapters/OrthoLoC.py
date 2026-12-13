from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm.auto import tqdm


from baseline_runtime import BASE_DIR, source_path, resource, repository_root, output_root
METHOD_ROOT = source_path('OrthoLoC')
OTHER_METHODS_ROOT = BASE_DIR
WORKSPACE_ROOT = repository_root()
MINIMA_ROOT = source_path("MINIMA")
MINIMA_WEIGHTS = resource("minima_weights")
for path in (str(OTHER_METHODS_ROOT), str(METHOD_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from benchmark_common import RasterPair, evaluate_sequence, load_sequence, summarize_result_root
from benchmark_common.cli import add_common_arguments, selected_sequence_paths, write_validation_report
from benchmark_common.framewise import run_oracle_crop_localization, run_sequential_crop_localization


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run OrthoLoC on Thermal-UAV-v2")
    add_common_arguments(parser)
    parser.add_argument(
        "--protocol",
        choices=("oracle", "sequential"),
        default="sequential",
        help=(
            "oracle uses each frame's full GT crop prior; sequential anchors the first pose "
            "and may use only later-frame height/pitch priors."
        ),
    )
    parser.add_argument(
        "--use-per-frame-height-pitch-prior",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Use per-frame height and pitch as onboard priors in sequential mode; "
            "position and yaw remain estimated."
        ),
    )
    parser.add_argument("--matcher", choices=("MINIMA_RoMa",), default="MINIMA_RoMa")
    parser.add_argument(
        "--crop-size-px",
        type=int,
        default=0,
        help="Reference patch size; 0 derives the physical footprint from camera GSD.",
    )
    parser.add_argument("--angles", type=float, nargs="+", default=[0.0])
    parser.add_argument(
        "--yaw-align-map",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Rotate the map patch into the query heading before matching.",
    )
    parser.add_argument("--resize-ratio", type=float, default=0.4)
    parser.add_argument(
        "--equalize-matching-gsd",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resize query and map to the same metric pixel scale for matching.",
    )
    parser.add_argument("--pnp-solver", choices=("sqpnp", "epnp"), default="sqpnp")
    parser.add_argument("--pnp-reprojection-error-px", type=float, default=5.0)
    parser.add_argument("--pnp-iterations", type=int, default=10_000)
    parser.add_argument(
        "--sequential-search-scales",
        type=float,
        nargs="+",
        default=[1.0, 1.5, 2.0],
        help="Progressive map-crop expansion factors after a sequential PnP failure.",
    )
    parser.add_argument("--sequential-min-pnp-inliers", type=int, default=12)
    parser.add_argument(
        "--sequential-max-position-innovation-m",
        type=float,
        default=0.0,
        help="Maximum PnP update from propagation; 0 derives it from the current crop extent.",
    )
    parser.add_argument(
        "--sequential-max-yaw-innovation-deg",
        type=float,
        default=90.0,
        help="Maximum PnP yaw update from propagation; <=0 disables this sanity check.",
    )
    parser.add_argument(
        "--sequential-max-relative-height-deviation",
        type=float,
        default=0.75,
        help="Allowed PnP height deviation relative to the first-frame flight height.",
    )
    parser.add_argument("--sequential-max-pitch-innovation-deg", type=float, default=20.0)
    parser.add_argument("--sequential-velocity-history", type=int, default=5)
    parser.add_argument("--sequential-max-speed-m-per-frame", type=float, default=75.0)
    parser.add_argument("--sequential-max-yaw-rate-deg-per-frame", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = output_root() / "OrthoLoC"
    return args


def dependency_status() -> dict[str, object]:
    modules = {name: importlib.util.find_spec(name) is not None for name in ("torch", "cv2")}
    files = {str(MINIMA_WEIGHTS): MINIMA_WEIGHTS.is_file()}
    return {
        "modules": modules,
        "files": files,
        "ok": all(modules.values()) and all(files.values()),
    }


def build_matcher(args: argparse.Namespace):
    if str(MINIMA_ROOT) not in sys.path:
        sys.path.insert(0, str(MINIMA_ROOT))
    from MINIMA_match1 import MINIMA_Init, MINIMA_match

    previous_cwd = Path.cwd()
    try:
        os.chdir(WORKSPACE_ROOT)
        model = MINIMA_Init("MINIMA_Roma")
    finally:
        os.chdir(previous_cwd)

    def match_once(query_rgb: np.ndarray, map_rgb: np.ndarray):
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        query_bgr = cv2.cvtColor(query_rgb, cv2.COLOR_RGB2BGR)
        map_bgr = cv2.cvtColor(map_rgb, cv2.COLOR_RGB2BGR)
        points_query, points_map, confidence = MINIMA_match(
            query_bgr,
            map_bgr,
            model,
            save_path="",
            ransac_name="matches.jpg",
            need_ransac=False,
            show_matches=False,
        )
        return (
            np.asarray(points_query, dtype=np.float32).reshape(-1, 2),
            np.asarray(points_map, dtype=np.float32).reshape(-1, 2),
            np.asarray(confidence, dtype=np.float32).reshape(-1),
        )

    def match(query_rgb, map_rgb):
        height, width = query_rgb.shape[:2]
        center = (width / 2.0, height / 2.0)
        candidates = []
        for angle in args.angles:
            if abs(float(angle)) < 1e-9:
                points_query, points_map, confidence = match_once(query_rgb, map_rgb)
            else:
                theta = np.radians(float(angle))
                rotated_width = int(np.floor(height * abs(np.sin(theta)) + width * abs(np.cos(theta))))
                rotated_height = int(np.floor(height * abs(np.cos(theta)) + width * abs(np.sin(theta))))
                rotation = cv2.getRotationMatrix2D(center, float(angle), 1.0)
                rotation[0, 2] += rotated_width / 2.0 - center[0]
                rotation[1, 2] += rotated_height / 2.0 - center[1]
                rotated = cv2.warpAffine(query_rgb, rotation, (rotated_width, rotated_height))
                points_query, points_map, confidence = match_once(rotated, map_rgb)
                if len(points_query):
                    inverse = cv2.invertAffineTransform(rotation)
                    points_query = cv2.transform(points_query[None], inverse)[0]
            valid = (
                np.isfinite(points_query).all(axis=1)
                & np.isfinite(points_map).all(axis=1)
                & (points_query[:, 0] >= 0)
                & (points_query[:, 0] < width)
                & (points_query[:, 1] >= 0)
                & (points_query[:, 1] < height)
                & (points_map[:, 0] >= 0)
                & (points_map[:, 0] < map_rgb.shape[1])
                & (points_map[:, 1] >= 0)
                & (points_map[:, 1] < map_rgb.shape[0])
            )
            candidates.append((points_query[valid], points_map[valid], confidence[valid]))
        return max(candidates, key=lambda item: len(item[0]))

    return match


def main() -> int:
    args = parse_args()
    sequences = selected_sequence_paths(args)
    dependencies = dependency_status()
    method_name = (
        "OrthoLoC-Sequential"
        if args.protocol == "sequential"
        else f"OrthoLoC_{args.matcher}"
    )
    protocol_name = (
        "first_frame_anchor_sequential_crop"
        if args.protocol == "sequential"
        else "oracle_reference_crop"
    )
    validation_dir = args.output_dir / "_validation" / method_name
    report_path = write_validation_report(
        validation_dir,
        method_name,
        sequences,
        dependencies,
        extra={
            "matcher": args.matcher,
            "protocol": protocol_name,
            "first_frame_gt_anchor": args.protocol == "sequential",
            "later_frame_gt_position_prior": args.protocol == "oracle",
            "later_frame_gt_yaw_prior": args.protocol == "oracle",
            "later_frame_height_pitch_prior": (
                True if args.protocol == "oracle" else args.use_per_frame_height_pitch_prior
            ),
            "crop_size_px": args.crop_size_px,
            "dynamic_gsd_crop": args.crop_size_px == 0,
            "yaw_align_map": args.yaw_align_map,
            "matching_resize_ratio": args.resize_ratio,
            "matching_gsd_equalized": args.equalize_matching_gsd,
            "pnp_solver": args.pnp_solver,
            "pnp_reprojection_error_px": args.pnp_reprojection_error_px,
            "pnp_iterations": args.pnp_iterations,
            "sequential_search_scales": args.sequential_search_scales,
            "sequential_min_pnp_inliers": args.sequential_min_pnp_inliers,
            "sequential_max_position_innovation_m": (
                args.sequential_max_position_innovation_m
            ),
            "sequential_max_yaw_innovation_deg": args.sequential_max_yaw_innovation_deg,
            "sequential_max_relative_height_deviation": (
                args.sequential_max_relative_height_deviation
            ),
            "sequential_max_pitch_innovation_deg": args.sequential_max_pitch_innovation_deg,
            "sequential_velocity_history": args.sequential_velocity_history,
            "sequential_max_speed_m_per_frame": args.sequential_max_speed_m_per_frame,
            "sequential_max_yaw_rate_deg_per_frame": (
                args.sequential_max_yaw_rate_deg_per_frame
            ),
        },
    )
    if args.validate_only:
        print(f"Validation report: {report_path}")
        return 0 if dependencies["ok"] else 2
    if not dependencies["ok"]:
        raise RuntimeError(f"OrthoLoC dependency validation failed; inspect {report_path}")

    method_output = args.output_dir / method_name
    matcher = build_matcher(args)
    with RasterPair(args.dop, args.dsm) as rasters:
        for sequence_path in tqdm(sequences, desc=method_name, unit="trajectory"):
            output = method_output / sequence_path.name
            if (output / "sequence_metrics.json").is_file() and not args.overwrite:
                continue
            sequence = load_sequence(sequence_path, max_frames=args.max_frames)
            common_kwargs = {
                "crop_size_px": args.crop_size_px,
                "reprojection_error_px": args.pnp_reprojection_error_px,
                "pnp_iterations": args.pnp_iterations,
                "visualize_dir": output / "matches" if args.visualize else None,
                "rotate_reference_by_yaw": args.yaw_align_map,
                "matching_resize_ratio": args.resize_ratio,
                "equalize_matching_gsd": args.equalize_matching_gsd,
                "pnp_solver": args.pnp_solver,
            }
            if args.protocol == "sequential":
                predictions = run_sequential_crop_localization(
                    sequence,
                    rasters,
                    matcher,
                    search_scales=tuple(args.sequential_search_scales),
                    minimum_pnp_inliers=args.sequential_min_pnp_inliers,
                    maximum_position_innovation_m=(
                        args.sequential_max_position_innovation_m
                    ),
                    maximum_yaw_innovation_deg=args.sequential_max_yaw_innovation_deg,
                    maximum_relative_height_deviation=(
                        args.sequential_max_relative_height_deviation
                    ),
                    maximum_pitch_innovation_deg=args.sequential_max_pitch_innovation_deg,
                    velocity_history=args.sequential_velocity_history,
                    maximum_speed_m_per_frame=args.sequential_max_speed_m_per_frame,
                    maximum_yaw_rate_deg_per_frame=(
                        args.sequential_max_yaw_rate_deg_per_frame
                    ),
                    use_per_frame_height_pitch_prior=(
                        args.use_per_frame_height_pitch_prior
                    ),
                    **common_kwargs,
                )
            else:
                predictions = run_oracle_crop_localization(
                    sequence,
                    rasters,
                    matcher,
                    **common_kwargs,
                )
            evaluate_sequence(
                method_name,
                sequence,
                predictions,
                output,
                metadata={
                    "protocol": protocol_name,
                    "first_frame_gt_anchor": args.protocol == "sequential",
                    "later_frame_gt_priors": (
                        True
                        if args.protocol == "oracle"
                        else args.use_per_frame_height_pitch_prior
                    ),
                    "later_frame_gt_position_prior": args.protocol == "oracle",
                    "later_frame_gt_yaw_prior": args.protocol == "oracle",
                    "later_frame_height_pitch_prior": (
                        True
                        if args.protocol == "oracle"
                        else args.use_per_frame_height_pitch_prior
                    ),
                    "matcher": args.matcher,
                    "matcher_backend": "local_matching_models_minima_roma",
                    "crop_size_px": args.crop_size_px,
                    "dynamic_gsd_crop": args.crop_size_px == 0,
                    "yaw_align_map": args.yaw_align_map,
                    "matching_resize_ratio": args.resize_ratio,
                    "matching_gsd_equalized": args.equalize_matching_gsd,
                    "angles_deg": args.angles,
                    "pnp_solver": args.pnp_solver,
                    "pnp_reprojection_error_px": args.pnp_reprojection_error_px,
                    "pnp_iterations": args.pnp_iterations,
                    "sequential_search_scales": args.sequential_search_scales,
                    "sequential_min_pnp_inliers": args.sequential_min_pnp_inliers,
                    "sequential_max_position_innovation_m": (
                        args.sequential_max_position_innovation_m
                    ),
                    "sequential_max_yaw_innovation_deg": (
                        args.sequential_max_yaw_innovation_deg
                    ),
                    "sequential_max_relative_height_deviation": (
                        args.sequential_max_relative_height_deviation
                    ),
                    "sequential_max_pitch_innovation_deg": (
                        args.sequential_max_pitch_innovation_deg
                    ),
                    "sequential_velocity_history": args.sequential_velocity_history,
                    "sequential_max_speed_m_per_frame": (
                        args.sequential_max_speed_m_per_frame
                    ),
                    "sequential_max_yaw_rate_deg_per_frame": (
                        args.sequential_max_yaw_rate_deg_per_frame
                    ),
                    "failure_policy": "robust_velocity_propagation",
                },
            )
    summarize_result_root(method_output, method_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
