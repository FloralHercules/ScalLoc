from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from tqdm.auto import tqdm


from baseline_runtime import BASE_DIR, source_path, resource, repository_root, output_root
METHOD_ROOT = source_path('ORB_SLAM3')
OTHER_METHODS_ROOT = BASE_DIR
WORKSPACE_ROOT = repository_root()
ORB_ROOT = METHOD_ROOT
VOCAB_TXT = resource("orb_vocabulary")
VOCAB_TAR = resource("orb_vocabulary_archive")

import sys

if str(OTHER_METHODS_ROOT) not in sys.path:
    sys.path.insert(0, str(OTHER_METHODS_ROOT))

from benchmark_common import Prediction, evaluate_sequence, load_sequence, summarize_result_root
from benchmark_common.cli import add_common_arguments, selected_sequence_paths, write_validation_report
from benchmark_common.dataset import dji_attitude_from_camera_c2w_enu, normalize_angle_deg


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ORB-SLAM3 monocular on Thermal-UAV-v2")
    add_common_arguments(parser)
    parser.add_argument(
        "--binary",
        type=Path,
        default=resource("orb_binary"),
        help="Compiled ORB-SLAM3 mono_euroc executable.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=1000.0,
        help=(
            "Synthetic timestamp rate passed to ORB-SLAM3. A high default avoids "
            "the example program's real-time sleep and measures processing time."
        ),
    )
    parser.add_argument("--max-image-dim", type=int, default=1280)
    parser.add_argument("--nfeatures", type=int, default=2000)
    parser.add_argument("--scale-factor", type=float, default=1.2)
    parser.add_argument("--nlevels", type=int, default=8)
    parser.add_argument("--ini-th-fast", type=int, default=20)
    parser.add_argument("--min-th-fast", type=int, default=7)
    parser.add_argument(
        "--minimum-height-span-m",
        type=float,
        default=1.0,
        help="Minimum onboard relative height required for monocular metric scale fitting.",
    )
    parser.add_argument(
        "--minimum-local-height-span",
        type=float,
        default=1e-3,
        help="Minimum ORB camera-to-map-ground height required for height-based scale fitting.",
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="Keep generated EuRoC-style temporary inputs for debugging.",
    )
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = output_root() / "ORB_SLAM3"
    return args


def _binary_exists(path: Path) -> bool:
    candidates = [path]
    if os.name == "nt" and path.suffix.lower() != ".exe":
        candidates.append(path.with_suffix(path.suffix + ".exe"))
        candidates.append(Path(str(path) + ".exe"))
    return any(item.is_file() for item in candidates)


def _resolve_binary(path: Path) -> Path:
    candidates = [path]
    if os.name == "nt" and path.suffix.lower() != ".exe":
        candidates.append(path.with_suffix(path.suffix + ".exe"))
        candidates.append(Path(str(path) + ".exe"))
    for item in candidates:
        if item.is_file():
            return item.resolve()
    return path.resolve()


def _ensure_vocabulary() -> bool:
    if VOCAB_TXT.is_file():
        return True
    if not VOCAB_TAR.is_file():
        return False
    try:
        with tarfile.open(VOCAB_TAR, "r:gz") as archive:
            archive.extractall(VOCAB_TAR.parent)
    except Exception:
        return False
    return VOCAB_TXT.is_file()


def dependency_status(binary: Path) -> dict[str, object]:
    vocab_ok = _ensure_vocabulary()
    resolved_binary = _resolve_binary(binary)
    files = {
        str(resolved_binary): resolved_binary.is_file(),
        str(VOCAB_TXT): vocab_ok,
    }
    return {
        "modules": {"cv2": True, "numpy": True, "scipy": True},
        "files": files,
        "ok": all(files.values()),
    }


def _write_settings_yaml(sequence, output_path: Path, args: argparse.Namespace, scale: float) -> None:
    k = sequence.calibration.matrix.copy()
    width = int(sequence.calibration.width)
    height = int(sequence.calibration.height)
    if scale != 1.0:
        k[0, 0] *= scale
        k[1, 1] *= scale
        k[0, 2] *= scale
        k[1, 2] *= scale
        width = int(round(width * scale))
        height = int(round(height * scale))
    fps_for_yaml = int(round(float(args.fps)))
    output_path.write_text(
        f"""%YAML:1.0

File.version: "1.0"
Camera.type: "PinHole"
Camera1.fx: {k[0, 0]:.8f}
Camera1.fy: {k[1, 1]:.8f}
Camera1.cx: {k[0, 2]:.8f}
Camera1.cy: {k[1, 2]:.8f}
Camera1.k1: 0.0
Camera1.k2: 0.0
Camera1.p1: 0.0
Camera1.p2: 0.0
Camera1.k3: 0.0
Camera.width: {width}
Camera.height: {height}
Camera.fps: {fps_for_yaml}
Camera.RGB: 0

ORBextractor.nFeatures: {int(args.nfeatures)}
ORBextractor.scaleFactor: {float(args.scale_factor):.8f}
ORBextractor.nLevels: {int(args.nlevels)}
ORBextractor.iniThFAST: {int(args.ini_th_fast)}
ORBextractor.minThFAST: {int(args.min_th_fast)}

Viewer.KeyFrameSize: 0.05
Viewer.KeyFrameLineWidth: 1.0
Viewer.GraphLineWidth: 0.9
Viewer.PointSize: 2.0
Viewer.CameraSize: 0.08
Viewer.CameraLineWidth: 3.0
Viewer.ViewpointX: 0.0
Viewer.ViewpointY: -0.7
Viewer.ViewpointZ: -1.8
Viewer.ViewpointF: 500.0
""",
        encoding="utf-8",
    )


def _prepare_euroc_sequence(sequence, run_dir: Path, args: argparse.Namespace) -> tuple[Path, float]:
    image_dir = run_dir / "mav0" / "cam0" / "data"
    image_dir.mkdir(parents=True, exist_ok=True)
    scale = 1.0
    max_dim = max(sequence.calibration.width, sequence.calibration.height)
    if int(args.max_image_dim) > 0 and max_dim > int(args.max_image_dim):
        scale = float(args.max_image_dim) / float(max_dim)

    times_path = run_dir / "times.txt"
    with times_path.open("w", encoding="utf-8") as times:
        for frame in sequence.frames:
            stamp_ns = int(round(float(frame.index) / float(args.fps) * 1e9))
            stem = f"{stamp_ns:019d}"
            times.write(f"{stem}\n")
            image = cv2.imread(str(frame.image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(f"Cannot read image: {frame.image_path}")
            if scale != 1.0:
                image = cv2.resize(
                    image,
                    None,
                    fx=scale,
                    fy=scale,
                    interpolation=cv2.INTER_AREA,
                )
            cv2.imwrite(str(image_dir / f"{stem}.png"), image)
    return times_path, scale


def _parse_euroc_trajectory(path: Path) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    poses: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    if not path.is_file():
        return poses
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 8:
                continue
            stamp_value = float(parts[0])
            stamp_ns = int(round(stamp_value if abs(stamp_value) > 1e5 else stamp_value * 1e9))
            position = np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float64)
            rotation = Rotation.from_quat(
                [float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])]
            ).as_matrix()
            poses[stamp_ns] = (position, rotation)
    return poses


def _parse_map_points(path: Path) -> np.ndarray:
    points: list[list[float]] = []
    if not path.is_file():
        return np.empty((0, 3), dtype=np.float64)
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            try:
                point = [float(parts[0]), float(parts[1]), float(parts[2])]
            except ValueError:
                continue
            if all(np.isfinite(point)):
                points.append(point)
    return np.asarray(points, dtype=np.float64) if points else np.empty((0, 3), dtype=np.float64)


def _fit_ground_plane(points_enu_unscaled: np.ndarray) -> tuple[np.ndarray, dict[str, object]]:
    points = np.asarray(points_enu_unscaled, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 20:
        raise ValueError(f"too_few_map_points:{len(points) if points.ndim == 2 else 0}")
    points = points[np.all(np.isfinite(points), axis=1)]
    if len(points) < 20:
        raise ValueError(f"too_few_finite_map_points:{len(points)}")

    inliers = np.ones(len(points), dtype=bool)
    coeff = np.zeros(3, dtype=np.float64)
    for _ in range(5):
        active = points[inliers]
        if len(active) < 20:
            break
        design = np.column_stack([active[:, 0], active[:, 1], np.ones(len(active))])
        coeff, *_ = np.linalg.lstsq(design, active[:, 2], rcond=None)
        residual = points[:, 2] - (coeff[0] * points[:, 0] + coeff[1] * points[:, 1] + coeff[2])
        active_residual = residual[inliers]
        median = float(np.median(active_residual))
        mad = float(np.median(np.abs(active_residual - median)))
        threshold = max(1e-3, 3.0 * 1.4826 * mad)
        inliers = np.abs(residual - median) <= threshold

    active = points[inliers]
    residual = active[:, 2] - (coeff[0] * active[:, 0] + coeff[1] * active[:, 1] + coeff[2])
    return coeff, {
        "map_point_count": int(len(points)),
        "ground_plane_inlier_count": int(len(active)),
        "ground_plane": {
            "z_ax_by_c": [float(coeff[0]), float(coeff[1]), float(coeff[2])],
            "rmse_unscaled": float(np.sqrt(np.mean(residual * residual))) if len(residual) else math.nan,
            "mad_unscaled": float(np.median(np.abs(residual - np.median(residual)))) if len(residual) else math.nan,
        },
    }


def _fit_height_scale(
    camera_positions_enu_unscaled: np.ndarray,
    map_points_enu_unscaled: np.ndarray,
    rel_heights: np.ndarray,
    args: argparse.Namespace,
) -> tuple[float, dict[str, object]]:
    cameras = np.asarray(camera_positions_enu_unscaled, dtype=np.float64)
    heights = np.asarray(rel_heights, dtype=np.float64)
    plane, plane_diag = _fit_ground_plane(map_points_enu_unscaled)
    ground_z = plane[0] * cameras[:, 0] + plane[1] * cameras[:, 1] + plane[2]
    local = cameras[:, 2] - ground_z
    mask = np.isfinite(local) & np.isfinite(heights) & (heights > 0.0) & (np.abs(local) > 1e-12)
    local = local[mask]
    heights = heights[mask]
    if len(local) < 3:
        raise ValueError("fewer_than_three_height_samples")
    height_min = float(np.min(heights))
    local_height_median = float(np.median(np.abs(local)))
    if height_min < float(args.minimum_height_span_m):
        raise ValueError(f"relative_height_too_small:{height_min:.3f}m")
    if local_height_median < float(args.minimum_local_height_span):
        raise ValueError(f"local_map_height_too_small:{local_height_median:.6g}")
    ratios = heights / np.abs(local)
    ratios = ratios[np.isfinite(ratios) & (ratios > 0.0)]
    if len(ratios) < 3:
        raise ValueError(f"too_few_scale_ratios:{len(ratios)}")
    scale = float(np.median(ratios))
    residual = scale * np.abs(local) - heights
    diag = {
        "source": "onboard_relative_height_over_orb_map_ground_height",
        "height_min_m": height_min,
        "height_median_m": float(np.median(heights)),
        "local_map_height_median": local_height_median,
        "scale_m_per_orb_unit": scale,
        "scale_ratio_mad": float(np.median(np.abs(ratios - scale))),
        "height_rmse_m": float(np.sqrt(np.mean(residual * residual))),
        "sample_count": int(len(local)),
    }
    diag.update(plane_diag)
    return scale, diag


def _convert_predictions(
    sequence,
    orb_poses: dict[int, tuple[np.ndarray, np.ndarray]],
    map_points: np.ndarray,
    elapsed: float,
    args: argparse.Namespace,
) -> tuple[list[Prediction], dict[str, object]]:
    frame_by_stamp = {
        int(round(float(frame.index) / float(args.fps) * 1e9)): frame for frame in sequence.frames
    }
    matched: list[tuple[int, np.ndarray, np.ndarray]] = []
    for stamp, frame in frame_by_stamp.items():
        if stamp in orb_poses:
            position, rotation = orb_poses[stamp]
            matched.append((frame.index, position, rotation))
    if len(matched) < 3:
        raise ValueError(f"too_few_orb_poses:{len(matched)}")

    first_index, first_position, first_rotation = matched[0]
    first_frame = sequence.frames[first_index]
    orb_to_enu_unscaled = first_frame.camera_c2w_enu @ first_rotation.T
    local_positions = np.stack([item[1] - first_position for item in matched])
    enu_unscaled = (orb_to_enu_unscaled @ local_positions.T).T
    map_points_enu_unscaled = (orb_to_enu_unscaled @ (map_points - first_position).T).T
    rel_heights = np.array([sequence.frames[item[0]].rel_height_m for item in matched], dtype=np.float64)
    metric_scale, scale_diag = _fit_height_scale(enu_unscaled, map_points_enu_unscaled, rel_heights, args)

    first_xy = np.array([first_frame.easting, first_frame.northing], dtype=np.float64)
    runtime = float(elapsed) / max(len(sequence.frames), 1)
    predictions: list[Prediction] = []
    for frame_index, orb_position, orb_rotation in matched:
        delta = orb_to_enu_unscaled @ (orb_position - first_position)
        xy = first_xy + metric_scale * delta[:2]
        camera_to_enu = orb_to_enu_unscaled @ orb_rotation
        yaw, pitch, roll = dji_attitude_from_camera_c2w_enu(camera_to_enu)
        predictions.append(
            Prediction(
                frame_index=int(frame_index),
                easting=float(xy[0]),
                northing=float(xy[1]),
                yaw_deg=normalize_angle_deg(float(yaw)),
                height_m=float(first_frame.abs_height_m + metric_scale * delta[2]),
                pitch_deg=float(pitch),
                roll_deg=float(roll),
                success=True,
                runtime_sec=runtime,
                source="orbslam3_mono_first_frame_pose_height_scale",
            )
        )
    scale_diag.update(
        {
            "first_frame_index": int(first_index),
            "matched_pose_count": int(len(matched)),
            "total_frame_count": int(len(sequence.frames)),
            "uses_true_horizontal_displacement": False,
            "uses_map_points_for_scale": True,
        }
    )
    return predictions, scale_diag


def _run_orbslam(sequence, output: Path, args: argparse.Namespace) -> tuple[list[Prediction], dict[str, object]]:
    output.mkdir(parents=True, exist_ok=True)
    binary = _resolve_binary(args.binary)
    env = os.environ.copy()
    lib_paths = [
        ORB_ROOT / "lib",
        ORB_ROOT / "Thirdparty" / "DBoW2" / "lib",
        ORB_ROOT / "Thirdparty" / "g2o" / "lib",
    ]
    existing_ld_path = env.get("LD_LIBRARY_PATH")
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        [str(path.resolve()) for path in lib_paths] + ([existing_ld_path] if existing_ld_path else [])
    )
    tmp_parent = output / "_tmp" if args.keep_temp else Path(tempfile.mkdtemp(prefix="orbslam3_"))
    run_dir = tmp_parent if args.keep_temp else tmp_parent / "euroc"
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        times_path, image_scale = _prepare_euroc_sequence(sequence, run_dir, args)
        settings_path = output / "orbslam3_thermal.yaml"
        _write_settings_yaml(sequence, settings_path, args, image_scale)
        command = [
            str(binary),
            str(VOCAB_TXT.resolve()),
            str(settings_path.resolve()),
            str(run_dir.resolve()),
            str(times_path.resolve()),
            "thermal",
        ]
        started = time.perf_counter()
        result = subprocess.run(
            command,
            cwd=str(output),
            text=True,
            capture_output=True,
            env=env,
        )
        elapsed = time.perf_counter() - started
        (output / "native_stdout.log").write_text(result.stdout, encoding="utf-8", errors="ignore")
        (output / "native_stderr.log").write_text(result.stderr, encoding="utf-8", errors="ignore")
        (output / "native_command.json").write_text(
            json.dumps(
                {
                    "command": command,
                    "returncode": result.returncode,
                    "elapsed_sec": elapsed,
                    "image_scale": image_scale,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        if result.returncode != 0:
            raise RuntimeError(f"orbslam3_returncode:{result.returncode}")
        trajectory = output / "f_thermal.txt"
        if not trajectory.is_file():
            trajectory = output / "CameraTrajectory.txt"
        map_points_path = output / "map_points_thermal.txt"
        if not map_points_path.is_file():
            map_points_path = output / "MapPoints.txt"
        poses = _parse_euroc_trajectory(trajectory)
        map_points = _parse_map_points(map_points_path)
        predictions, scale_diag = _convert_predictions(sequence, poses, map_points, elapsed, args)
        return predictions, {
            "trajectory_path": str(trajectory),
            "map_points_path": str(map_points_path),
            "native_elapsed_sec": elapsed,
            "height_scale": scale_diag,
        }
    finally:
        if not args.keep_temp:
            shutil.rmtree(tmp_parent, ignore_errors=True)


def main() -> int:
    args = parse_args()
    sequences = selected_sequence_paths(args)
    dependencies = dependency_status(args.binary)
    method_name = "ORB-SLAM3-Mono"
    validation_dir = args.output_dir / "_validation" / method_name
    report_path = write_validation_report(
        validation_dir,
        method_name,
        sequences,
        dependencies,
        extra={
            "protocol": "monocular_first_frame_pose_anchor_onboard_relative_height_over_orb_map_ground_height",
            "first_frame_gt_position_yaw_attitude_anchor": True,
            "later_frame_gt_position_yaw_prior": False,
            "scale_source": "onboard_relative_height_over_orb_map_ground_height",
            "uses_true_horizontal_displacement": False,
            "uses_map_points_for_scale": True,
            "binary": str(_resolve_binary(args.binary)),
            "vocabulary": str(VOCAB_TXT),
        },
    )
    if args.validate_only:
        print(f"Validation report: {report_path}")
        return 0 if dependencies["ok"] else 2
    if not dependencies["ok"]:
        raise RuntimeError(f"ORB-SLAM3 dependency validation failed; inspect {report_path}")

    method_output = args.output_dir / method_name
    for sequence_path in tqdm(sequences, desc=method_name, unit="trajectory"):
        output = method_output / sequence_path.name
        if (output / "sequence_metrics.json").is_file() and not args.overwrite:
            continue
        sequence = load_sequence(sequence_path, max_frames=args.max_frames)
        metadata: dict[str, object] = {}
        started = time.perf_counter()
        try:
            predictions, metadata = _run_orbslam(sequence, output, args)
        except Exception as exc:
            output.mkdir(parents=True, exist_ok=True)
            failure = f"{type(exc).__name__}: {exc}"
            (output / "sequence_failure.txt").write_text(failure, encoding="utf-8")
            predictions = [
                Prediction(
                    frame_index=0,
                    easting=None,
                    northing=None,
                    yaw_deg=None,
                    success=False,
                    runtime_sec=time.perf_counter() - started,
                    source="orbslam3_sequence_failure",
                    failure_reason=failure,
                )
            ]
            metadata = {"native_sequence_failure": failure}
        evaluate_sequence(
            method_name,
            sequence,
            predictions,
            output,
            metadata={
                "protocol": "monocular_first_frame_pose_anchor_onboard_relative_height_over_orb_map_ground_height",
                "scale_source": "onboard_relative_height_over_orb_map_ground_height",
                "uses_true_horizontal_displacement": False,
                "nfeatures": int(args.nfeatures),
                "max_image_dim": int(args.max_image_dim),
                **metadata,
            },
        )
    summarize_result_root(method_output, method_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
