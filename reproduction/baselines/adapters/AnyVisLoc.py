from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
from tqdm.auto import tqdm


from baseline_runtime import BASE_DIR, source_path, resource, repository_root, output_root
METHOD_ROOT = source_path('AnyVisLoc')
OTHER_METHODS_ROOT = BASE_DIR
WORKSPACE_ROOT = repository_root()
for path in (str(OTHER_METHODS_ROOT), str(METHOD_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from benchmark_common import RasterPair, evaluate_sequence, load_sequence, summarize_result_root
from benchmark_common.cli import (
    add_common_arguments,
    selected_sequence_paths,
    write_validation_report,
)
from benchmark_common.framewise import run_oracle_crop_localization


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run AnyVisLoc on Thermal-UAV-v2")
    add_common_arguments(parser)
    parser.add_argument(
        "--matcher",
        action="append",
        choices=("RoMa", "MINIMA_RoMa"),
        help="Repeat to run both. Defaults to RoMa and MINIMA_RoMa.",
    )
    parser.add_argument(
        "--crop-size-px", type=int, default=0,
        help="Reference patch size; 0 derives it from camera GSD like AnyVisLoc.",
    )
    parser.add_argument(
        "--yaw-align-map", action=argparse.BooleanOptionalAction, default=True,
        help="Rotate the reference patch by the per-frame yaw prior.",
    )
    parser.add_argument("--pnp-reprojection-error-px", type=float, default=8.0)
    parser.add_argument("--pnp-iterations", type=int, default=2000)
    parser.add_argument("--matcher-ransac", action="store_true")
    parser.add_argument("--resize-ratio", type=float, default=0.4)
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = output_root() / "AnyVisLoc"
    return args


def dependency_status(matchers: list[str]) -> dict[str, object]:
    checks = {}
    if "RoMa" in matchers:
        checks.update({name: resource(name).is_file() for name in ("roma_weights", "dinov2_weights")})
    if "MINIMA_RoMa" in matchers:
        checks.update({name: resource(name).is_file() for name in ("minima_weights", "dinov2_weights")})
    return {"files": checks, "ok": all(checks.values())}


def build_matcher(name: str, args: argparse.Namespace):
    from avl_utils import matching_init, run_pixel_match_anyvisloc

    state = matching_init({"matching_method": name}, opt=args, config={"DEVICE": args.device})

    def match(query_rgb, map_rgb):
        query_bgr = cv2.cvtColor(query_rgb, cv2.COLOR_RGB2BGR)
        map_bgr = cv2.cvtColor(map_rgb, cv2.COLOR_RGB2BGR)
        points_query, points_map = run_pixel_match_anyvisloc(
            query_bgr,
            map_bgr,
            state,
            save_path="",
            ransac_name="matches.jpg",
            need_ransac=args.matcher_ransac,
            show_matches=False,
        )
        return points_query, points_map, None

    return match


def main() -> int:
    args = parse_args()
    matchers = args.matcher or ["RoMa", "MINIMA_RoMa"]
    sequences = selected_sequence_paths(args)
    dependencies = dependency_status(matchers)
    validation_dir = args.output_dir / "_validation" / "AnyVisLoc"
    report_path = write_validation_report(
        validation_dir,
        "AnyVisLoc",
        sequences,
        dependencies,
        extra={
            "matchers": matchers,
            "protocol": "oracle_reference_crop",
            "crop_size_px": args.crop_size_px,
        },
    )
    if args.validate_only:
        print(f"Validation report: {report_path}")
        return 0 if dependencies["ok"] else 2
    if not dependencies["ok"]:
        raise RuntimeError(f"AnyVisLoc dependency validation failed; inspect {report_path}")

    with RasterPair(args.dop, args.dsm) as rasters:
        for matcher_name in matchers:
            method_name = f"AnyVisLoc_{matcher_name}"
            method_output = args.output_dir / method_name
            matcher = build_matcher(matcher_name, args)
            for sequence_path in tqdm(sequences, desc=method_name, unit="trajectory"):
                output = method_output / sequence_path.name
                if (output / "sequence_metrics.json").is_file() and not args.overwrite:
                    continue
                sequence = load_sequence(sequence_path, max_frames=args.max_frames)
                predictions = run_oracle_crop_localization(
                    sequence,
                    rasters,
                    matcher,
                    crop_size_px=args.crop_size_px,
                    reprojection_error_px=args.pnp_reprojection_error_px,
                    pnp_iterations=args.pnp_iterations,
                    visualize_dir=output / "matches" if args.visualize else None,
                    rotate_reference_by_yaw=args.yaw_align_map,
                    matching_resize_ratio=args.resize_ratio,
                    equalize_matching_gsd=True,
                )
                evaluate_sequence(
                    method_name,
                    sequence,
                    predictions,
                    output,
                    metadata={
                        "protocol": "oracle_reference_crop",
                        "matcher": matcher_name,
                        "crop_size_px": args.crop_size_px,
                        "dynamic_gsd_crop": args.crop_size_px == 0,
                        "yaw_align_map": args.yaw_align_map,
                        "matching_resize_ratio": args.resize_ratio,
                        "matching_gsd_equalized": True,
                    },
                )
            summarize_result_root(method_output, method_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
