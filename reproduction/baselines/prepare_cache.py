"""Build -C replay caches from explicit native adapter outputs, without inference.

No directory is guessed recursively: --native-root must contain one directory
per sequence. Missing/incompatible provenance fails rather than inventing scale.
Use --check-only to read and validate without copying or creating anything.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil


def finite_positive(value, name):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return number


def frame_accounting(indices, data, frame_count):
    """Describe, without rewriting, the historical last-row dictionary policy."""
    import numpy as np
    by_id, conflicting = {}, set()
    for index, row in zip(indices, data):
        if int(index) in by_id and not np.array_equal(by_id[int(index)][1:], row[1:]):
            conflicting.add(int(index))
        by_id[int(index)] = row
    return {"raw_rows": int(len(data)), "unique_frame_ids": len(by_id),
            "duplicate_rows": int(len(data) - len(by_id)),
            "duplicate_pose_conflict_frames": len(conflicting),
            "missing_frame_ids": sorted(set(range(frame_count)) - set(by_id)),
            "unique_frame_coverage": len(by_id) / frame_count,
            "duplicate_policy": "last_row_wins_as_in_historical_periodic_replay"}


def prepare_info(method, directory, sequence):
    import numpy as np
    summary_path = directory / "sequence_metrics.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8-sig"))
    metadata = summary["metadata"]
    if int(summary["frame_count"]) != len(sequence.frames):
        raise ValueError(f"Incomplete frame coverage for {sequence.name}")
    if summary.get("sequence") != sequence.name:
        raise ValueError("Native output sequence does not match dataset sequence")
    info = {"method": method, "sequence": sequence.name, "frames": len(sequence.frames),
            "images": [frame.name for frame in sequence.frames],
            "native_elapsed_sec": metadata.get("native_elapsed_sec"),
            "historical_success_frames": summary.get("native_success_count"),
            "source_metrics_sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
            "source_root": "external-native-output/" + sequence.name,
            "raw_file": None, "raw_sha256": None, "scale": None,
            "inherited_scale_metadata": {}}
    failure = metadata.get("native_sequence_failure")
    if failure:
        # Keep a typed marker, not local command strings/paths from exception text.
        info["recorded_native_failure"] = True
        info["failure_detail_sha256"] = hashlib.sha256(str(failure).encode()).hexdigest()
        return info, None
    if method == "DROID-SLAM":
        raw = directory / "droid_traj_est.npy"
        scale_metadata = metadata["height_scale"]
        scale = finite_positive(scale_metadata["scale_m_per_droid_unit"], "DROID scale")
        data = np.load(raw, allow_pickle=False)
        if data.shape != (len(sequence.frames), 7) or not np.isfinite(data).all():
            raise ValueError("DROID requires a finite, full-frame N x 7 trajectory")
        rotations = data[:, 3:7]
    elif method == "ORB-SLAM3":
        candidates = [directory / name for name in ("f_thermal.txt", "CameraTrajectory.txt")]
        raw = next((path for path in candidates if path.is_file()), candidates[0])
        scale_metadata = metadata["height_scale"]
        scale = finite_positive(scale_metadata["scale_m_per_orb_unit"], "ORB scale")
        data = np.loadtxt(raw, ndmin=2)
        if data.shape[1] != 8 or not np.isfinite(data).all():
            raise ValueError("ORB requires finite timestamp + xyz + quaternion rows")
        stamp = np.where(np.abs(data[:, 0]) > 1e5, data[:, 0], data[:, 0] * 1e9)
        indices = np.rint(stamp / 1e6).astype(int)
        if not len(indices) or np.any(indices < 0) or np.any(indices >= len(sequence.frames)):
            raise ValueError("ORB timestamps do not match the adapter's synthetic 1000 Hz EuRoC frame IDs")
        # Both the native adapter and periodic replay overwrite repeated stamps
        # with the last row. Missing IDs remain valid failure/hold frames.
        info["native_frame_accounting"] = frame_accounting(indices, data, len(sequence.frames))
        rotations = data[:, 4:8]
    else:
        raw = directory / "native_poses.txt"
        scale_metadata = json.loads((directory / "first_window_metric_scale.json").read_text())
        if not scale_metadata.get("accepted"):
            raise ValueError("VGGT ground-plane scale was not accepted")
        # Explicitly use native height scale, never the later map-Sim2 transform.
        scale = finite_positive(scale_metadata["local_to_meter"], "VGGT scale")
        height = finite_positive(scale_metadata["first_camera_height_local"], "VGGT local height")
        expected = finite_positive(sequence.frames[0].rel_height_m, "first relative height") / height
        if not math.isclose(scale, expected, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("VGGT scale is inconsistent with first-frame height")
        data = np.loadtxt(raw, ndmin=2)
        if data.shape[1] != 8 or not np.isfinite(data).all():
            raise ValueError("VGGT requires finite frame ID + xyz + quaternion rows")
        indices = np.rint(data[:, 0]).astype(int)
        if (not len(indices) or not np.allclose(data[:, 0], indices, rtol=0, atol=1e-8)
                or np.any(indices < 0) or np.any(indices >= len(sequence.frames))):
            raise ValueError("VGGT native frame IDs are invalid or outside the sequence")
        # Historical periodic.baseline uses a dictionary comprehension: the LAST
        # row for an overlap frame wins. Native submap boundaries intentionally
        # repeat IDs. Keep the raw file byte-for-byte and record this policy;
        # do not average/deduplicate/rewrite poses during cache preparation.
        info["native_frame_accounting"] = frame_accounting(indices, data, len(sequence.frames))
        rotations = data[:, 4:8]
    if np.any(np.linalg.norm(rotations, axis=1) < 1e-8):
        raise ValueError("Invalid zero quaternion in native trajectory")
    if method in {"DROID-SLAM", "ORB-SLAM3"}:
        plane = np.asarray(scale_metadata["ground_plane"]["z_ax_by_c"], dtype=float)
        if plane.shape != (3,) or not np.isfinite(plane).all() or abs(plane[2]) < 1e-12:
            raise ValueError("Missing or invalid native ground-plane coefficients")
    info.update(scale=scale, raw_file=raw.name,
                raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
                inherited_scale_metadata=scale_metadata)
    return info, raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("DROID-SLAM", "ORB-SLAM3", "VGGT-SLAM"), required=True)
    parser.add_argument("--native-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--sequence", action="append")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if not args.check_only and args.cache_root is None:
        parser.error("--cache-root is required without --check-only")
    from benchmark_common.dataset import load_sequence
    names = args.sequence or sorted(path.name for path in args.dataset_root.iterdir() if path.is_dir())
    prepared = []
    for name in names:
        if Path(name).name != name or name in {".", ".."}:
            raise ValueError("Sequence must be a single directory name")
        sequence = load_sequence(args.dataset_root / name)
        info, raw = prepare_info(args.method, args.native_root / name, sequence)
        target = args.cache_root / args.method / name if args.cache_root else None
        if target is not None and target.exists():
            raise FileExistsError(f"Refusing to overwrite cache for {name}")
        prepared.append((info, raw, target))
    # Validate every selected sequence before creating any cache.
    if not args.check_only:
        for info, raw, target in prepared:
            target.mkdir(parents=True)
            if raw is not None:
                shutil.copyfile(raw, target / raw.name)
            (target / "info.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"method": args.method, "sequences": len(prepared),
                      "frames": sum(item[0]["frames"] for item in prepared),
                      "recorded_native_failures": sum(item[0].get("recorded_native_failure", False) for item in prepared),
                      "written": not args.check_only}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
