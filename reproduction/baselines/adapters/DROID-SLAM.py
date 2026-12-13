from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from tqdm.auto import tqdm


from baseline_runtime import BASE_DIR, source_path, resource, repository_root, output_root
METHOD_ROOT = source_path('DROID-SLAM')
OTHER_METHODS_ROOT = BASE_DIR
WORKSPACE_ROOT = repository_root()
DROID_ROOT = METHOD_ROOT
DEFAULT_WEIGHTS = resource("droid_weights")

if str(OTHER_METHODS_ROOT) not in sys.path:
    sys.path.insert(0, str(OTHER_METHODS_ROOT))
if str(DROID_ROOT) not in sys.path:
    sys.path.insert(0, str(DROID_ROOT))
if str(DROID_ROOT / "droid_slam") not in sys.path:
    sys.path.insert(0, str(DROID_ROOT / "droid_slam"))

from benchmark_common import Prediction, evaluate_sequence, load_sequence, summarize_result_root
from benchmark_common.cli import add_common_arguments, selected_sequence_paths, write_validation_report
from benchmark_common.dataset import dji_attitude_from_camera_c2w_enu, normalize_angle_deg


def _patch_lietorch_windows_cuda_ops() -> None:
    if sys.platform != "win32":
        return
    try:
        from lietorch import group_ops
    except Exception:
        return
    if getattr(group_ops.GroupOp, "_thermal_uav_windows_cuda_fallback", False):
        return

    def forward(cls, ctx, group_id, *inputs):
        ctx.group_id = group_id
        ctx.save_for_backward(*inputs)
        cuda_device = next((x.device for x in inputs if x.is_cuda), None)
        if cuda_device is not None:
            cpu_inputs = tuple(x.detach().cpu() if x.is_cuda else x for x in inputs)
            return cls.forward_op(ctx.group_id, *cpu_inputs).to(device=cuda_device)
        return cls.forward_op(ctx.group_id, *inputs)

    group_ops.GroupOp.forward = classmethod(forward)
    group_ops.GroupOp._thermal_uav_windows_cuda_fallback = True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run DROID-SLAM monocular on Thermal-UAV-v2")
    add_common_arguments(parser)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--buffer", type=int, default=1024)
    parser.add_argument("--image-area", type=int, default=384 * 512)
    parser.add_argument("--input-stride", type=int, default=1)
    parser.add_argument("--point-stride", type=int, default=8)
    parser.add_argument("--max-point-frames", type=int, default=96)
    parser.add_argument("--max-map-points", type=int, default=250000)
    parser.add_argument("--minimum-height-span-m", type=float, default=1.0)
    parser.add_argument("--minimum-local-height-span", type=float, default=1e-3)
    parser.add_argument("--beta", type=float, default=0.3)
    parser.add_argument("--filter_thresh", type=float, default=2.4)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--keyframe_thresh", type=float, default=4.0)
    parser.add_argument("--frontend_thresh", type=float, default=16.0)
    parser.add_argument("--frontend_window", type=int, default=25)
    parser.add_argument("--frontend_radius", type=int, default=2)
    parser.add_argument("--frontend_nms", type=int, default=1)
    parser.add_argument("--backend_thresh", type=float, default=22.0)
    parser.add_argument("--backend_radius", type=int, default=2)
    parser.add_argument("--backend_nms", type=int, default=3)
    args = parser.parse_args()
    args.stereo = False
    args.disable_vis = True
    args.upsample = True
    args.asynchronous = False
    args.frontend_device = "cuda"
    args.backend_device = "cuda"
    if args.output_dir is None:
        args.output_dir = output_root() / "DROID-SLAM"
    return args


def dependency_status(weights: Path) -> dict[str, object]:
    modules = {
        "torch": importlib.util.find_spec("torch") is not None,
        "cv2": importlib.util.find_spec("cv2") is not None,
        "lietorch": importlib.util.find_spec("lietorch") is not None,
        "droid_backends": importlib.util.find_spec("droid_backends") is not None,
    }
    cuda_ok = bool(torch.cuda.is_available()) if modules["torch"] else False
    files = {str(weights.resolve()): weights.is_file()}
    return {
        "modules": modules,
        "files": files,
        "cuda_available": cuda_ok,
        "ok": all(modules.values()) and all(files.values()) and cuda_ok,
    }


def _resize_image_and_intrinsics(image: np.ndarray, k: np.ndarray, image_area: int) -> tuple[np.ndarray, np.ndarray]:
    h0, w0 = image.shape[:2]
    scale = math.sqrt(float(image_area) / float(h0 * w0))
    h1 = max(8, int(h0 * scale))
    w1 = max(8, int(w0 * scale))
    image = cv2.resize(image, (w1, h1), interpolation=cv2.INTER_AREA)
    h2 = h1 - h1 % 8
    w2 = w1 - w1 % 8
    image = image[:h2, :w2]
    intrinsics = np.array([k[0, 0], k[1, 1], k[0, 2], k[1, 2]], dtype=np.float32)
    intrinsics[0::2] *= w1 / w0
    intrinsics[1::2] *= h1 / h0
    return image, intrinsics


def _image_stream(sequence, args: argparse.Namespace):
    k = sequence.calibration.matrix
    for frame in sequence.frames[:: max(1, int(args.input_stride))]:
        image = cv2.imread(str(frame.image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Cannot read image: {frame.image_path}")
        image, intrinsics = _resize_image_and_intrinsics(image, k, int(args.image_area))
        image_tensor = torch.as_tensor(image).permute(2, 0, 1)
        yield int(frame.index), image_tensor[None], torch.as_tensor(intrinsics)


def _fit_ground_plane(points_enu_unscaled: np.ndarray) -> tuple[np.ndarray, dict[str, object]]:
    points = np.asarray(points_enu_unscaled, dtype=np.float64)
    points = points[np.all(np.isfinite(points), axis=1)]
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 20:
        raise ValueError(f"too_few_map_points:{len(points) if points.ndim == 2 else 0}")

    inliers = np.ones(len(points), dtype=bool)
    coeff = np.zeros(3, dtype=np.float64)
    for _ in range(6):
        active = points[inliers]
        if len(active) < 20:
            break
        a = np.column_stack([active[:, 0], active[:, 1], np.ones(len(active))])
        coeff, *_ = np.linalg.lstsq(a, active[:, 2], rcond=None)
        residual = points[:, 2] - (coeff[0] * points[:, 0] + coeff[1] * points[:, 1] + coeff[2])
        mad = np.median(np.abs(residual - np.median(residual)))
        threshold = max(3.0 * 1.4826 * mad, 1e-4)
        inliers = np.abs(residual) <= threshold

    active = points[inliers]
    if len(active) < 20:
        raise ValueError(f"too_few_ground_inliers:{len(active)}")
    a = np.column_stack([active[:, 0], active[:, 1], np.ones(len(active))])
    coeff, *_ = np.linalg.lstsq(a, active[:, 2], rcond=None)
    residual = active[:, 2] - (coeff[0] * active[:, 0] + coeff[1] * active[:, 1] + coeff[2])
    return coeff, {
        "map_point_count": int(len(points)),
        "ground_plane_inlier_count": int(len(active)),
        "ground_plane": {
            "z_ax_by_c": [float(coeff[0]), float(coeff[1]), float(coeff[2])],
            "rmse_unscaled": float(np.sqrt(np.mean(residual * residual))),
            "mad_unscaled": float(np.median(np.abs(residual - np.median(residual)))),
        },
    }


def _fit_height_scale(
    camera_positions_enu_unscaled: np.ndarray,
    map_points_enu_unscaled: np.ndarray,
    rel_heights: np.ndarray,
    args: argparse.Namespace,
) -> tuple[float, dict[str, object]]:
    plane, plane_diag = _fit_ground_plane(map_points_enu_unscaled)
    ground_z = (
        plane[0] * camera_positions_enu_unscaled[:, 0]
        + plane[1] * camera_positions_enu_unscaled[:, 1]
        + plane[2]
    )
    local = camera_positions_enu_unscaled[:, 2] - ground_z
    heights = np.asarray(rel_heights, dtype=np.float64)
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
        "source": "onboard_relative_height_over_droid_map_ground_height",
        "height_min_m": height_min,
        "height_median_m": float(np.median(heights)),
        "local_map_height_median": local_height_median,
        "scale_m_per_droid_unit": scale,
        "scale_ratio_mad": float(np.median(np.abs(ratios - scale))),
        "height_rmse_m": float(np.sqrt(np.mean(residual * residual))),
        "sample_count": int(len(local)),
    }
    diag.update(plane_diag)
    return scale, diag


def _collect_map_points(video, args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from lietorch import SE3

    count = int(video.counter.value)
    if count < 2:
        raise ValueError(f"too_few_droid_keyframes:{count}")
    step = max(1, int(math.ceil(count / max(1, int(args.max_point_frames)))))
    frame_ids = np.arange(0, count, step, dtype=np.int64)

    poses_t = video.poses[:count].clone()
    twc = SE3(poses_t).inv().matrix().detach().cpu().numpy()
    centers = twc[:, :3, 3].astype(np.float64)
    rotations = twc[:, :3, :3].astype(np.float64)

    disps_up = video.disps_up[:count].detach().cpu().numpy()
    use_up = np.any(disps_up > 0)
    if use_up:
        disps = disps_up
        intrinsics = (video.intrinsics[:count].detach().cpu().numpy() * 8.0).astype(np.float64)
    else:
        disps = video.disps[:count].detach().cpu().numpy()
        intrinsics = video.intrinsics[:count].detach().cpu().numpy().astype(np.float64)

    stride = max(1, int(args.point_stride))
    point_chunks: list[np.ndarray] = []
    for idx in frame_ids:
        disp = disps[idx]
        valid = np.isfinite(disp) & (disp > 1e-6)
        positive = disp[valid]
        if positive.size < 50:
            continue
        threshold = max(1e-6, 0.25 * float(np.mean(positive)))
        valid &= disp > threshold
        ys, xs = np.nonzero(valid[::stride, ::stride])
        if len(xs) == 0:
            continue
        xs = xs.astype(np.float64) * stride
        ys = ys.astype(np.float64) * stride
        z = 1.0 / disp[ys.astype(np.int64), xs.astype(np.int64)].astype(np.float64)
        fx, fy, cx, cy = intrinsics[idx]
        cam = np.column_stack([(xs - cx) / fx * z, (ys - cy) / fy * z, z])
        world = (rotations[idx] @ cam.T).T + centers[idx]
        point_chunks.append(world)

    if not point_chunks:
        raise ValueError("no_valid_droid_map_points")
    points = np.concatenate(point_chunks, axis=0)
    if len(points) > int(args.max_map_points):
        rng = np.random.default_rng(20260913)
        keep = rng.choice(len(points), size=int(args.max_map_points), replace=False)
        points = points[keep]
    return points.astype(np.float64), centers, rotations


def _convert_predictions(sequence, traj_est: np.ndarray, map_points: np.ndarray, elapsed: float, args: argparse.Namespace):
    frame_ids = [int(frame.index) for frame in sequence.frames[:: max(1, int(args.input_stride))]]
    if len(traj_est) != len(frame_ids):
        raise ValueError(f"droid_trajectory_length_mismatch:{len(traj_est)}!={len(frame_ids)}")
    if len(traj_est) < 3:
        raise ValueError(f"too_few_droid_poses:{len(traj_est)}")

    positions = np.asarray(traj_est[:, :3], dtype=np.float64)
    rotations = Rotation.from_quat(np.asarray(traj_est[:, 3:7], dtype=np.float64)).as_matrix()
    first_index = frame_ids[0]
    first_frame = sequence.frames[first_index]
    first_position = positions[0]
    first_rotation = rotations[0]
    droid_to_enu_unscaled = first_frame.camera_c2w_enu @ first_rotation.T

    local_positions = positions - first_position
    camera_positions_enu_unscaled = (droid_to_enu_unscaled @ local_positions.T).T
    map_points_enu_unscaled = (droid_to_enu_unscaled @ (map_points - first_position).T).T
    rel_heights = np.array([sequence.frames[idx].rel_height_m for idx in frame_ids], dtype=np.float64)
    metric_scale, scale_diag = _fit_height_scale(
        camera_positions_enu_unscaled, map_points_enu_unscaled, rel_heights, args
    )

    first_xy = np.array([first_frame.easting, first_frame.northing], dtype=np.float64)
    runtime = float(elapsed) / max(len(sequence.frames), 1)
    predictions: list[Prediction] = []
    for frame_index, position, rotation in zip(frame_ids, positions, rotations):
        delta = droid_to_enu_unscaled @ (position - first_position)
        xy = first_xy + metric_scale * delta[:2]
        camera_to_enu = droid_to_enu_unscaled @ rotation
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
                source="droid_slam_mono_first_frame_pose_height_scale",
            )
        )

    scale_diag.update(
        {
            "first_frame_index": int(first_index),
            "matched_pose_count": int(len(predictions)),
            "total_frame_count": int(len(sequence.frames)),
            "uses_true_horizontal_displacement": False,
            "uses_map_points_for_scale": True,
        }
    )
    return predictions, scale_diag


def _save_visualization(sequence, output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    table = pd.read_csv(output / "trajectory_per_frame.csv")
    fig, ax = plt.subplots(figsize=(6, 6), dpi=160)
    ax.plot(table["gt_easting"], table["gt_northing"], "k-", lw=1.8, label="GT")
    ax.plot(table["pred_easting"], table["pred_northing"], "r-", lw=1.4, label="DROID-SLAM")
    ax.scatter(table["gt_easting"].iloc[0], table["gt_northing"].iloc[0], c="k", s=22)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(sequence.name)
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "trajectory_xy.png")
    plt.close(fig)


def _run_droid(sequence, output: Path, args: argparse.Namespace) -> tuple[list[Prediction], dict[str, object]]:
    _patch_lietorch_windows_cuda_ops()
    from droid import Droid

    output.mkdir(parents=True, exist_ok=True)
    torch.cuda.empty_cache()
    droid = None
    started = time.perf_counter()
    for tstamp, image, intrinsics in _image_stream(sequence, args):
        if droid is None:
            args.image_size = [int(image.shape[2]), int(image.shape[3])]
            droid = Droid(args)
        droid.track(tstamp, image, intrinsics=intrinsics)
    if droid is None:
        raise ValueError("empty_sequence")
    traj_est = droid.terminate(_image_stream(sequence, args))
    elapsed = time.perf_counter() - started

    map_points, keyframe_centers, _keyframe_rotations = _collect_map_points(droid.video, args)
    np.save(output / "droid_traj_est.npy", traj_est)
    np.save(output / "droid_map_points.npy", map_points)
    metadata = {
        "native_elapsed_sec": elapsed,
        "droid_keyframe_count": int(droid.video.counter.value),
        "droid_map_point_count": int(len(map_points)),
        "droid_keyframe_center_count": int(len(keyframe_centers)),
    }
    predictions, scale_diag = _convert_predictions(sequence, traj_est, map_points, elapsed, args)
    metadata["height_scale"] = scale_diag
    return predictions, metadata


def main() -> int:
    try:
        torch.multiprocessing.set_start_method("spawn")
    except RuntimeError:
        pass

    args = parse_args()
    sequences = selected_sequence_paths(args)
    dependencies = dependency_status(args.weights)
    method_name = "DROID-SLAM-Mono"
    validation_dir = args.output_dir / "_validation" / method_name
    report_path = write_validation_report(
        validation_dir,
        method_name,
        sequences,
        dependencies,
        extra={
            "protocol": "monocular_first_frame_pose_anchor_onboard_relative_height_over_droid_map_ground_height",
            "first_frame_gt_position_yaw_attitude_anchor": True,
            "later_frame_gt_position_yaw_prior": False,
            "scale_source": "onboard_relative_height_over_droid_map_ground_height",
            "uses_true_horizontal_displacement": False,
            "uses_map_points_for_scale": True,
            "weights": str(args.weights.resolve()),
        },
    )
    if args.validate_only:
        print(f"Validation report: {report_path}")
        return 0 if dependencies["ok"] else 2
    if not dependencies["ok"]:
        raise RuntimeError(f"DROID-SLAM dependency validation failed; inspect {report_path}")

    method_output = args.output_dir / method_name
    for sequence_path in tqdm(sequences, desc=method_name, unit="trajectory"):
        output = method_output / sequence_path.name
        if (output / "sequence_metrics.json").is_file() and not args.overwrite:
            continue
        sequence = load_sequence(sequence_path, max_frames=args.max_frames)
        metadata: dict[str, object] = {}
        started = time.perf_counter()
        try:
            predictions, metadata = _run_droid(sequence, output, args)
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
                    source="droid_slam_sequence_failure",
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
                "protocol": "monocular_first_frame_pose_anchor_onboard_relative_height_over_droid_map_ground_height",
                "scale_source": "onboard_relative_height_over_droid_map_ground_height",
                "uses_true_horizontal_displacement": False,
                "input_stride": int(args.input_stride),
                "image_area": int(args.image_area),
                **metadata,
            },
        )
        if args.visualize:
            _save_visualization(sequence, output)
    summarize_result_root(method_output, method_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
