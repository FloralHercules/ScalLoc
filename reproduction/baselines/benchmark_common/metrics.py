from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from .dataset import FrameRecord, SequenceData, normalize_angle_deg


POSITION_THRESHOLDS_M = (1.0, 3.0, 5.0, 10.0, 20.0, 30.0, 50.0)
YAW_THRESHOLDS_DEG = (1.0, 3.0, 5.0, 10.0, 20.0)


@dataclass
class Prediction:
    frame_index: int
    easting: float | None
    northing: float | None
    yaw_deg: float | None = None
    success: bool = True
    runtime_sec: float = 0.0
    source: str = "native"
    failure_reason: str = ""
    height_m: float | None = None
    pitch_deg: float | None = None
    roll_deg: float | None = None


def _finite(value: object) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def _fill_predictions(
    sequence: SequenceData,
    predictions: Sequence[Prediction] | Mapping[int, Prediction],
) -> list[Prediction]:
    by_index = (
        dict(predictions)
        if isinstance(predictions, Mapping)
        else {int(item.frame_index): item for item in predictions}
    )
    filled: list[Prediction] = []
    last_e = float(sequence.frames[0].easting)
    last_n = float(sequence.frames[0].northing)
    last_yaw = float(sequence.frames[0].yaw_deg)
    for frame in sequence.frames:
        item = by_index.get(frame.index)
        valid_xy = item is not None and _finite(item.easting) and _finite(item.northing)
        if valid_xy:
            last_e = float(item.easting)
            last_n = float(item.northing)
            if _finite(item.yaw_deg):
                last_yaw = normalize_angle_deg(float(item.yaw_deg))
            filled.append(
                Prediction(
                    frame_index=frame.index,
                    easting=last_e,
                    northing=last_n,
                    yaw_deg=last_yaw,
                    height_m=item.height_m,
                    pitch_deg=item.pitch_deg,
                    roll_deg=item.roll_deg,
                    success=bool(item.success),
                    runtime_sec=float(item.runtime_sec),
                    source=str(item.source),
                    failure_reason=str(item.failure_reason),
                )
            )
            continue
        reason = item.failure_reason if item is not None else "missing_prediction"
        runtime = item.runtime_sec if item is not None else 0.0
        filled.append(
            Prediction(
                frame_index=frame.index,
                easting=last_e,
                northing=last_n,
                yaw_deg=last_yaw,
                height_m=None,
                pitch_deg=None,
                roll_deg=None,
                success=False,
                runtime_sec=float(runtime),
                source="first_gt_seed" if frame.index == 0 else "hold_last_after_failure",
                failure_reason=str(reason),
            )
        )
    return filled


def _summary_from_rows(rows: pd.DataFrame, label: str) -> dict[str, object]:
    errors = rows["position_error_m"].to_numpy(dtype=np.float64)
    signed_yaw_errors = rows["yaw_error_deg"].to_numpy(dtype=np.float64)
    yaw_errors = np.abs(signed_yaw_errors)
    position_mean = float(np.mean(errors))
    position_std = float(np.std(errors))
    yaw_mean = float(np.mean(signed_yaw_errors))
    yaw_std = float(np.std(signed_yaw_errors))
    yaw_mae = float(np.mean(yaw_errors))
    summary: dict[str, object] = {
        "label": label,
        "sample_count": int(len(rows)),
        "frame_count": int(len(rows)),
        "predicted_count": int(len(rows)),
        "trajectory_coverage": 1.0,
        "all_successful_frames_evaluated": True,
        "error_aggregation": "all_frames_micro_average",
        "position_error_count": int(len(errors)),
        "yaw_error_count": int(len(signed_yaw_errors)),
        "native_success_count": int(rows["native_success"].sum()),
        "native_success_rate": float(rows["native_success"].mean()) if len(rows) else 0.0,
        "position_mean_error_m": position_mean,
        "position_me_m": position_mean,
        "position_mean_m": position_mean,
        "position_variance_m2": float(np.var(errors)),
        "position_std_m": position_std,
        "position_sd_m": position_std,
        "position_rmse_m": float(np.sqrt(np.mean(np.square(errors)))),
        "position_median_m": float(np.median(errors)),
        "position_p95_m": float(np.percentile(errors, 95)),
        "position_max_m": float(np.max(errors)),
        "runtime_sec": float(rows["runtime_sec"].sum()),
        "runtime_per_frame_sec": float(rows["runtime_sec"].mean()),
        "runtime_total_sec": float(rows["runtime_sec"].sum()),
        "runtime_mean_sec_per_frame": float(rows["runtime_sec"].mean()),
        "yaw_mean_error_deg": yaw_mean,
        "yaw_me_deg": yaw_mean,
        "yaw_mean_absolute_error_deg": yaw_mae,
        "yaw_mae_deg": yaw_mae,
        "yaw_std_deg": yaw_std,
        "yaw_sd_deg": yaw_std,
        "yaw_rmse_deg": float(np.sqrt(np.mean(np.square(signed_yaw_errors)))),
        "yaw_abs_mean_deg": yaw_mae,
        "yaw_abs_variance_deg2": float(np.var(yaw_errors)),
        "yaw_abs_std_deg": float(np.std(yaw_errors)),
        "yaw_abs_rmse_deg": float(np.sqrt(np.mean(np.square(yaw_errors)))),
        "yaw_abs_median_deg": float(np.median(yaw_errors)),
        "yaw_abs_p95_deg": float(np.percentile(yaw_errors, 95)),
        "yaw_abs_max_deg": float(np.max(yaw_errors)),
    }
    summary["position_frame_weighted_mean_error_m"] = position_mean
    summary["yaw_frame_weighted_mean_error_deg"] = yaw_mean
    summary["yaw_frame_weighted_mean_absolute_error_deg"] = yaw_mae
    for threshold in POSITION_THRESHOLDS_M:
        count = int(np.count_nonzero(errors <= threshold))
        summary[f"position_within_{int(threshold)}m_count"] = count
        summary[f"position_recall_{int(threshold)}m"] = float(count / len(errors))
        summary[f"recall_{int(threshold)}m"] = float(count / len(errors))
    for threshold in YAW_THRESHOLDS_DEG:
        count = int(np.count_nonzero(yaw_errors <= threshold))
        summary[f"yaw_within_{int(threshold)}deg_count"] = count
        summary[f"yaw_recall_{int(threshold)}deg"] = float(count / len(yaw_errors))
    return summary


def evaluate_sequence(
    method: str,
    sequence: SequenceData,
    predictions: Sequence[Prediction] | Mapping[int, Prediction],
    output_dir: str | Path,
    *,
    metadata: Mapping[str, object] | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    filled = _fill_predictions(sequence, predictions)
    rows: list[dict[str, object]] = []
    for frame, prediction in zip(sequence.frames, filled):
        de = float(prediction.easting) - frame.easting
        dn = float(prediction.northing) - frame.northing
        yaw_error = normalize_angle_deg(float(prediction.yaw_deg) - frame.yaw_deg)
        rows.append(
            {
                "method": method,
                "sequence": sequence.name,
                "motion": sequence.motion,
                "scene": sequence.scene,
                "lighting": sequence.lighting,
                "frame": frame.name,
                "frame_index": frame.index,
                "image_path": str(frame.image_path),
                "gt_easting": frame.easting,
                "gt_northing": frame.northing,
                "gt_yaw_deg": frame.yaw_deg,
                "pred_easting": float(prediction.easting),
                "pred_northing": float(prediction.northing),
                "pred_yaw_deg": float(prediction.yaw_deg),
                "pred_height_m": (
                    float(prediction.height_m) if _finite(prediction.height_m) else math.nan
                ),
                "gt_height_m": frame.abs_height_m,
                "height_error_m": (
                    float(prediction.height_m) - frame.abs_height_m
                    if _finite(prediction.height_m)
                    else math.nan
                ),
                "pred_pitch_deg": (
                    float(prediction.pitch_deg) if _finite(prediction.pitch_deg) else math.nan
                ),
                "gt_pitch_deg": frame.pitch_deg,
                "pitch_error_deg": (
                    float(prediction.pitch_deg) - frame.pitch_deg
                    if _finite(prediction.pitch_deg)
                    else math.nan
                ),
                "pred_roll_deg": (
                    float(prediction.roll_deg) if _finite(prediction.roll_deg) else math.nan
                ),
                "gt_roll_deg": frame.roll_deg,
                "roll_error_deg": (
                    normalize_angle_deg(float(prediction.roll_deg) - frame.roll_deg)
                    if _finite(prediction.roll_deg)
                    else math.nan
                ),
                "delta_east_m": de,
                "delta_north_m": dn,
                "position_error_m": math.hypot(de, dn),
                "yaw_error_deg": yaw_error,
                "native_success": bool(prediction.success),
                "prediction_source": prediction.source,
                "runtime_sec": float(prediction.runtime_sec),
                "failure_reason": prediction.failure_reason,
            }
        )
    table = pd.DataFrame(rows)
    summary = _summary_from_rows(table, f"{method}:{sequence.name}")
    summary.update(
        {
            "method": method,
            "sequence": sequence.name,
            "motion": sequence.motion,
            "scene": sequence.scene,
            "lighting": sequence.lighting,
            "fill_policy": "first_frame_gt_seed_then_hold_last",
            "metadata": dict(metadata or {}),
        }
    )
    table.to_csv(output / "trajectory_per_frame.csv", index=False, encoding="utf-8-sig")
    table.to_csv(output / "trajectory.csv", index=False, encoding="utf-8-sig")
    (output / "sequence_metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    pd.DataFrame([{k: v for k, v in summary.items() if k != "metadata"}]).to_csv(
        output / "sequence_metrics.csv", index=False, encoding="utf-8-sig"
    )
    return table, summary


def summarize_result_root(result_root: str | Path, method: str | None = None) -> dict[str, object]:
    root = Path(result_root)
    files = sorted(root.glob("*/trajectory_per_frame.csv"))
    if not files:
        raise FileNotFoundError(f"No sequence trajectory_per_frame.csv files under {root}")
    all_rows = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    if method is None:
        methods = sorted(str(value) for value in all_rows["method"].dropna().unique())
        if len(methods) != 1:
            raise ValueError(f"Expected one method under {root}, found {methods}")
        method = methods[0]
    summaries = [_summary_from_rows(all_rows, f"{method}:overall")]
    summaries[0].update({"method": method, "group": "overall", "sequence_count": len(files)})
    for motion, rows in all_rows.groupby("motion", sort=True):
        item = _summary_from_rows(rows, f"{method}:{motion}")
        item.update(
            {
                "method": method,
                "group": str(motion),
                "sequence_count": int(rows["sequence"].nunique()),
            }
        )
        summaries.append(item)
    summary_table = pd.DataFrame(summaries)
    summary_table.to_csv(root / "batch_metrics_summary.csv", index=False, encoding="utf-8-sig")
    all_rows.to_csv(root / "batch_per_frame.csv", index=False, encoding="utf-8-sig")
    payload = {
        "method": method,
        "trajectory_count": len(files),
        "successful_trajectory_count": len(files),
        "all_trajectories_successful": True,
        "sequence_count": len(files),
        "frame_count": int(len(all_rows)),
        "statistics_are_frame_weighted": True,
        "failure_fill_policy": "first_frame_gt_seed_then_hold_last",
        "groups": summaries,
    }
    payload.update({key: value for key, value in summaries[0].items() if key != "method"})
    (root / "batch_metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return payload


def summarize_comparison_root(result_root: str | Path) -> dict[str, object]:
    root = Path(result_root)
    files = sorted(root.rglob("batch_per_frame.csv"))
    files = [
        path
        for path in files
        if path.parent != root and "archive" not in path.relative_to(root).parts
    ]
    if not files:
        raise FileNotFoundError(f"No method batch_per_frame.csv files under {root}")
    all_rows = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    summaries: list[dict[str, object]] = []
    for method, method_rows in all_rows.groupby("method", sort=True):
        overall = _summary_from_rows(method_rows, f"{method}:overall")
        overall.update(
            {
                "method": str(method),
                "group": "overall",
                "sequence_count": int(method_rows["sequence"].nunique()),
            }
        )
        summaries.append(overall)
        for motion, rows in method_rows.groupby("motion", sort=True):
            item = _summary_from_rows(rows, f"{method}:{motion}")
            item.update(
                {
                    "method": str(method),
                    "group": str(motion),
                    "sequence_count": int(rows["sequence"].nunique()),
                }
            )
            summaries.append(item)
    table = pd.DataFrame(summaries)
    table.to_csv(root / "comparison_metrics.csv", index=False, encoding="utf-8-sig")
    payload = {
        "methods": sorted(str(value) for value in all_rows["method"].unique()),
        "statistics_are_frame_weighted": True,
        "failure_fill_policy": "first_frame_gt_seed_then_hold_last",
        "groups": summaries,
    }
    (root / "comparison_metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return payload
