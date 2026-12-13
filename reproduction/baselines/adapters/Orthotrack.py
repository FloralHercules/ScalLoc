from __future__ import annotations

import argparse
import contextlib
import csv
from dataclasses import asdict, dataclass
import importlib.util
import json
import sys
import time
from pathlib import Path

import pandas as pd
from scipy.spatial.transform import Rotation
from tqdm.auto import tqdm


from baseline_runtime import BASE_DIR, source_path, resource, repository_root, output_root
METHOD_ROOT = source_path('Orthotrack')
OTHER_METHODS_ROOT = BASE_DIR
VISIBLE_CROP_GATE_FIX = True
for path in (str(OTHER_METHODS_ROOT), str(METHOD_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from benchmark_common import Prediction, evaluate_sequence, load_sequence, summarize_result_root
from benchmark_common.cli import add_common_arguments, selected_sequence_paths, write_validation_report
from benchmark_common.dataset import dji_yaw_from_camera_c2w_enu


@dataclass
class SharedResources:
    fine_matcher: object
    coarse_matcher: object
    geo_handler: object
    load_time_sec: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run OrthoTrack on Thermal-UAV-v2")
    add_common_arguments(parser)
    parser.add_argument("--fine-matcher", default="minima_roma")
    parser.add_argument("--coarse-matcher", default="minima_roma")
    parser.add_argument("--flow-method", default="lk")
    parser.add_argument("--keyframe-min-points", type=int, default=100)
    parser.add_argument("--keyframe-max-interval", type=int, default=None)
    parser.add_argument("--max-image-dim", type=int, default=1280)
    parser.add_argument("--num-matches", type=int, default=3000)
    parser.add_argument("--matcher-angles", type=float, nargs="+", default=[0.0])
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = output_root() / "Orthotrack"
    return args


def dependency_status(fine_matcher: str, coarse_matcher: str) -> dict[str, object]:
    modules = {
        name: importlib.util.find_spec(name) is not None
        for name in ("torch", "cv2", "rasterio", "pyproj")
    }
    roma_source = METHOD_ROOT / "thirdparty" / "RoMaV2" / "src"
    shared_roma_source = source_path("RoMaV2") / "src"
    matcher_names = {str(fine_matcher).lower(), str(coarse_matcher).lower()}
    files: dict[str, bool] = {}
    if matcher_names.intersection({"minima_roma", "minima-roma"}):
        minima_weights = resource("minima_weights")
        files[str(minima_weights)] = minima_weights.is_file()
    if matcher_names.difference({"minima_roma", "minima-roma"}):
        files[f"{roma_source} OR {shared_roma_source}"] = (
            roma_source.is_dir() or shared_roma_source.is_dir()
        )
    return {"modules": modules, "files": files, "ok": all(modules.values()) and all(files.values())}


def prepare_adapter_inputs(sequence, adapter_dir: Path) -> tuple[Path, Path]:
    adapter_dir.mkdir(parents=True, exist_ok=True)
    intrinsics_path = adapter_dir / "intrinsics.json"
    intrinsics_path.write_text(
        json.dumps(sequence.calibration.to_json(), indent=2), encoding="utf-8"
    )
    poses_path = adapter_dir / "poses.csv"
    fields = [
        "frame_id", "x", "y", "z", "qw", "qx", "qy", "qz", "latitude", "longitude",
        "altitude", "fov_vertical", "roll", "pitch", "yaw",
    ]
    fov_y = 2.0 * __import__("math").degrees(
        __import__("math").atan(sequence.calibration.height / (2.0 * sequence.calibration.fy))
    )
    with poses_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for frame in sequence.frames:
            qx, qy, qz, qw = Rotation.from_matrix(frame.camera_c2w_enu).as_quat()
            writer.writerow(
                {
                    "frame_id": frame.index,
                    "x": frame.easting,
                    "y": frame.northing,
                    "z": frame.abs_height_m,
                    "qw": qw,
                    "qx": qx,
                    "qy": qy,
                    "qz": qz,
                    "latitude": frame.latitude,
                    "longitude": frame.longitude,
                    "altitude": frame.abs_height_m,
                    "fov_vertical": fov_y,
                    "roll": frame.roll_deg,
                    "pitch": frame.pitch_deg,
                    "yaw": frame.yaw_deg,
                }
            )
    return poses_path, intrinsics_path


def parse_native_results(path: Path) -> list[Prediction]:
    table = pd.read_csv(path)
    predictions: list[Prediction] = []
    for _, row in table.iterrows():
        try:
            rotation = Rotation.from_quat(
                [float(row.est_qx), float(row.est_qy), float(row.est_qz), float(row.est_qw)]
            ).as_matrix()
            yaw = dji_yaw_from_camera_c2w_enu(rotation)
            success = str(row.success).strip().lower() in {"true", "1", "yes"}
            predictions.append(
                Prediction(
                    frame_index=int(row.frame_id),
                    easting=float(row.est_x),
                    northing=float(row.est_y),
                    yaw_deg=yaw,
                    success=success,
                    runtime_sec=float(row.processing_time),
                    source=f"orthotrack_{row.method}",
                    failure_reason="" if success else "native_failure",
                )
            )
        except (TypeError, ValueError):
            continue
    return predictions


def build_shared_resources(args: argparse.Namespace) -> SharedResources:
    from orthotrack.matchers import create_matcher
    from utils.geo import GeoTIFFHandler

    started = time.perf_counter()
    print(f"Loading shared fine matcher once: {args.fine_matcher}")
    fine_matcher = create_matcher(
        args.fine_matcher, rotation_angles=args.matcher_angles
    )
    if str(args.coarse_matcher).lower() == str(args.fine_matcher).lower():
        coarse_matcher = fine_matcher
        print("Reusing the fine matcher for coarse matching")
    else:
        print(f"Loading shared coarse matcher once: {args.coarse_matcher}")
        coarse_matcher = create_matcher(
            args.coarse_matcher, rotation_angles=args.matcher_angles
        )

    print("Loading shared DOP/DSM once")
    geo_handler = GeoTIFFHandler(str(args.dop.resolve()), str(args.dsm.resolve()))
    max_side = max(
        getattr(geo_handler, "dop_width", 0) or 0,
        getattr(geo_handler, "dop_height", 0) or 0,
    )
    if max_side and max_side <= 6000:
        geo_handler.preload(is_dsm=False)
        geo_handler.preload(is_dsm=True)
    return SharedResources(
        fine_matcher=fine_matcher,
        coarse_matcher=coarse_matcher,
        geo_handler=geo_handler,
        load_time_sec=time.perf_counter() - started,
    )


def save_native_results(pipeline, results, native_output: Path) -> None:
    native_output.mkdir(parents=True, exist_ok=True)
    image_scale = float(pipeline._image_scale)
    inverse_scale = 1.0 / image_scale if image_scale > 0 else 1.0
    intrinsics = pipeline.intrinsics
    results_data = {
        "total_frames": len(results),
        "keyframes": sum(1 for result in results if result.is_keyframe),
        "tracked": sum(1 for result in results if result.method == "tracked"),
        "predicted": sum(1 for result in results if result.method == "predicted"),
        "intrinsics": {
            "fov_vertical": float(intrinsics.fov_vertical) if intrinsics else None,
            "fx": float(intrinsics.fx * inverse_scale) if intrinsics and intrinsics.fx is not None else None,
            "fy": float(intrinsics.fy * inverse_scale) if intrinsics and intrinsics.fy is not None else None,
            "cx": float(intrinsics.cx * inverse_scale) if intrinsics and intrinsics.cx is not None else None,
            "cy": float(intrinsics.cy * inverse_scale) if intrinsics and intrinsics.cy is not None else None,
            "tracking_image_scale": image_scale,
        },
        "frames": [asdict(result) for result in results],
    }
    (native_output / "results.json").write_text(
        json.dumps(results_data, indent=2), encoding="utf-8"
    )

    fields = [
        "frame_id", "is_keyframe", "success",
        "est_x", "est_y", "est_z", "est_qw", "est_qx", "est_qy", "est_qz",
        "gt_x", "gt_y", "gt_z", "gt_qw", "gt_qx", "gt_qy", "gt_qz",
        "position_error", "horizontal_error", "vertical_error", "rotation_error",
        "reproj_error", "num_tracked_points", "num_inliers",
        "tracked_points_threshold", "method", "processing_time", "kf_reason",
        "baseline_reproj",
    ]
    with (native_output / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for result in results:
            row = asdict(result)
            writer.writerow({field: row.get(field) for field in fields})


def run_sequence_native(
    sequence,
    sequence_output: Path,
    args: argparse.Namespace,
    resources: SharedResources,
) -> list[Prediction]:
    from orthotrack.pipeline import TrackingPipeline

    native_output = sequence_output / "native"
    adapter_dir = sequence_output / "adapter_inputs"
    poses_path, intrinsics_path = prepare_adapter_inputs(sequence, adapter_dir)
    sequence_output.mkdir(parents=True, exist_ok=True)
    native_output.mkdir(parents=True, exist_ok=True)
    for matcher in {id(resources.fine_matcher): resources.fine_matcher,
                    id(resources.coarse_matcher): resources.coarse_matcher}.values():
        if hasattr(matcher, "rotation_angles"):
            matcher.rotation_angles = tuple(float(angle) for angle in args.matcher_angles)

    started = time.perf_counter()
    with (
        (sequence_output / "native_stdout.log").open("w", encoding="utf-8") as stdout,
        (sequence_output / "native_stderr.log").open("w", encoding="utf-8") as stderr,
        contextlib.redirect_stdout(stdout),
        contextlib.redirect_stderr(stderr),
    ):
        pipeline = TrackingPipeline(
            gt_json_path=str(poses_path.resolve()),
            footage_dir=str(sequence.root / "Thermal"),
            output_dir=str(native_output.resolve()),
            fine_matcher=resources.fine_matcher,
            coarse_matcher=resources.coarse_matcher,
            geo_handler=resources.geo_handler,
            coarse_matcher_setting=args.coarse_matcher,
            flow_method=args.flow_method,
            keyframe_min_points=args.keyframe_min_points,
            keyframe_max_interval=args.keyframe_max_interval,
            max_image_dim=args.max_image_dim,
            num_matches=args.num_matches,
            matcher_rotation_angles=args.matcher_angles,
            align_matcher_heading=True,
            anchor_first_frame=True,
            initial_position=[
                sequence.frames[0].easting,
                sequence.frames[0].northing,
                sequence.frames[0].abs_height_m,
            ],
            initial_rotation=sequence.frames[0].camera_c2w_enu,
            intrinsics_path=str(intrinsics_path.resolve()),
            save_vis=args.visualize,
        )
        results = pipeline.run_sequence(
            list(range(len(sequence.frames))), verbose=args.visualize
        )
        pipeline.print_summary(results)
        pipeline.plot_results(
            results, str(native_output / "tracking_results.png")
        )
        save_native_results(pipeline, results, native_output)

    results_path = native_output / "results.csv"
    predictions = parse_native_results(results_path)
    if predictions and not any(item.runtime_sec > 0 for item in predictions):
        per_frame = (time.perf_counter() - started) / len(sequence.frames)
        for item in predictions:
            item.runtime_sec = per_frame
    return predictions


def main() -> int:
    args = parse_args()
    sequences = selected_sequence_paths(args)
    dependencies = dependency_status(args.fine_matcher, args.coarse_matcher)
    validation_dir = args.output_dir / "_validation" / "OrthoTrack"
    report_path = write_validation_report(
        validation_dir,
        "OrthoTrack",
        sequences,
        dependencies,
        extra={
            "protocol": "first_frame_gt_pose_anchor",
            "flow_method": args.flow_method,
            "visible_crop_gate_fix": VISIBLE_CROP_GATE_FIX,
        },
    )
    if args.validate_only:
        print(f"Validation report: {report_path}")
        return 0 if dependencies["ok"] else 2
    if not dependencies["ok"]:
        raise RuntimeError(f"OrthoTrack dependency validation failed; inspect {report_path}")

    method_name = "OrthoTrack"
    method_output = args.output_dir / method_name
    resources = build_shared_resources(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "shared_resources.json").write_text(
        json.dumps(
            {
                "fine_matcher": args.fine_matcher,
                "coarse_matcher": args.coarse_matcher,
                "matcher_shared": resources.fine_matcher is resources.coarse_matcher,
                "dop": str(args.dop.resolve()),
                "dsm": str(args.dsm.resolve()),
                "load_time_sec": resources.load_time_sec,
                "visible_crop_gate_fix": VISIBLE_CROP_GATE_FIX,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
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
        try:
            predictions = run_sequence_native(sequence, output, args, resources)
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
        else:
            per_frame_runtime = (time.perf_counter() - started) / len(sequence.frames)
            for prediction in predictions:
                prediction.runtime_sec = per_frame_runtime
        evaluate_sequence(
            method_name,
            sequence,
            predictions,
            output,
            metadata={
                "protocol": "first_frame_gt_pose_anchor",
                "fine_matcher": args.fine_matcher,
                "coarse_matcher": args.coarse_matcher,
                "flow_method": args.flow_method,
                "matcher_angles_deg": args.matcher_angles,
                "matcher_heading_alignment": True,
                "visible_crop_gate_fix": VISIBLE_CROP_GATE_FIX,
                "native_sequence_failure": failure,
            },
        )
    summarize_result_root(method_output, method_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
