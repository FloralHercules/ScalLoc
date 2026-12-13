from __future__ import annotations

import glob
import importlib.util
import io
import json
import math
import os
import random
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = str(2 ** 40)
os.environ.setdefault("PYTHONHASHSEED", "42")

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from contextlib import redirect_stdout
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as SciRotation
from tqdm.auto import tqdm

    
ROOT = Path(os.environ.get("SCALLOC_PROJECT_ROOT", "/root/autodl-tmp")).resolve()
from revision_hooks import apply_initial_prior, apply_frame_bias, record_start, record_window
REVISION_CONFIG = {}
GLOBAL_RANDOM_SEED = 42


# -----------------------------------------------------------------------------
# Experiment configuration
# -----------------------------------------------------------------------------
# DATASET_NAME = "DJI_20260520103322_0008" # 学院
# DATASET_NAME = "DJI_20260520105258_0002" # 直线
# DATASET_NAME = "DJI_farm" # 农田
# DATASET_NAME = "DJI_city" # 城市
# DATASET_NAME = "城市-直线" # 城市
# DATASET_NAME = "城市-曲线" # 城市
# DATASET_NAME = "城市-直线-大倾角" # 城市
# DATASET_NAME = "草地-直线" # 草地
# DATASET_NAME = "草地-掉头" # 草地
DATASET_NAME = "草地-直线-长" # 草地
# DATASET_NAME = "草地-曲线-长" # 草地
# DATASET_NAME = "城市-曲线-长" # 城市
# DATASET_NAME = "草地-250-25" # 草地
# DATASET_NAME = "城市-150-25" # 城市
# DATASET_NAME = "城市-120-40" # 城市

DATASET_ROOT = Path(
    os.environ.get(
        "THERMAL_UAV_DATASET_ROOT",
        str(ROOT / "data" / "Thermal-UAV-v2" / "test" / "changsha"),
    )
)
REGION_NAME = "changsha"
REF_TYPE = "HIGH"
# BATCH_DATASET_NAMES = ["Urban_Night_Curve_H250_P30_S01"]
BATCH_DATASET_NAMES = [
    name.strip()
    for name in os.environ.get("BATCH_DATASET_NAMES", "").split(",")
    if name.strip()
]
BATCH_MAX_DATASETS = int(os.environ.get("BATCH_MAX_DATASETS", "0"))
# Optional per-frame robustness perturbation.  Disabled by default.
ENABLE_FRAME_PITCH_HEIGHT_PERTURBATION = (
    os.environ.get("ENABLE_FRAME_PITCH_HEIGHT_PERTURBATION", "0")
    .strip().lower() in {"1", "true", "yes", "on"}
)
USE_VGGT_PITCH_HEIGHT = (
    os.environ.get("USE_VGGT_PITCH_HEIGHT", "0")
    .strip().lower() in {"1", "true", "yes", "on"}
)
PITCH_NOISE_MAX_ABS_DEG = float(
    os.environ.get("PITCH_NOISE_MAX_ABS_DEG", "0")
)
HEIGHT_NOISE_MAX_ABS_FRACTION = float(
    os.environ.get("HEIGHT_NOISE_MAX_ABS_FRACTION", "0")
)
if PITCH_NOISE_MAX_ABS_DEG < 0 or HEIGHT_NOISE_MAX_ABS_FRACTION < 0:
    raise ValueError("noise amplitudes must be non-negative")
# Debug subset switch.  When True, batch execution is restricted to the
# datasets recorded in DEBUG_FAILURE_DATASETS_JSON.  If BATCH_DATASET_NAMES
# is also set, the two lists are intersected (preserving its explicit order).
RUN_DEBUG_FAILURE_DATASETS_ONLY = False
DEBUG_FAILURE_DATASETS_JSON = (
    ROOT / "Result" / "216-3_debug_failures_20260725_130022"
    / "debug_failure_datasets.json"
)

# Large-scale experiment mode.  True suppresses verbose per-window logs and
# nonessential structured outputs, and shows tqdm progress instead.  Visual
# artifacts are controlled independently and exclusively by the master switch
# below.
BATCH_EXPERIMENT_COMPACT_MODE = True

# Master switch for every visual/debug artifact: direct/BEV match images,
# per-window point clouds and intrinsics, and the final trajectory map.  Metric
# JSON/CSV/PKL files are always saved regardless of this value.
SAVE_ALL_VISUALIZATIONS = False

# Reproduce ly/ObliqueLoc's direct oblique-image -> satellite -> SWG chain
# while retaining the current MINIMA matcher.
ENABLE_LY_DIRECT_ANCHOR_PIPELINE = True
# True reproduces LY's VGGT point-surface settings exactly (2nd-percentile
# confidence + depth unprojection, without fixed-K track BA).  It is kept for
# ablation, but was substantially worse on the current thermal dataset.
LY_STRICT_VGGT_SURFACE_PROFILE = False

VGGT_WINDOW_SIZE = 12 if ENABLE_LY_DIRECT_ANCHOR_PIPELINE else 15
# Dense overlap is an independent ablation.  It changes every VGGT window's
# image composition, so keep the established one-frame schedule by default and
# evaluate overlap=5 separately from the dual-anchor change.
ENABLE_DENSE_WINDOW_OVERLAP = False
VGGT_WINDOW_OVERLAP = (
    1 if ENABLE_LY_DIRECT_ANCHOR_PIPELINE
    else (5 if ENABLE_DENSE_WINDOW_OVERLAP else 1) # 7
)
VGGT_WINDOW_STRIDE = VGGT_WINDOW_SIZE - VGGT_WINDOW_OVERLAP
# 0: fit Sim(2) from at least two overlap frames.
# 1: directly place the current window on the previous window's shared last pose.
VGGT_WINDOW_STITCH_MODE = (
    1 if (ENABLE_LY_DIRECT_ANCHOR_PIPELINE or ENABLE_DENSE_WINDOW_OVERLAP) else 1
)
VGGT_MAX_WINDOWS = int(os.environ.get("VGGT_MAX_WINDOWS", "0"))
VGGT_TARGET_SIZE = 518
VGGT_CONF_PERCENTILE = (
    2.0 if ENABLE_LY_DIRECT_ANCHOR_PIPELINE and LY_STRICT_VGGT_SURFACE_PROFILE else 25.0
)
# VGGT_MAX_POINTS = 350_000
VGGT_MAX_POINTS = 0
VGGT_USE_DEPTH_UNPROJECT = bool(
    ENABLE_LY_DIRECT_ANCHOR_PIPELINE and LY_STRICT_VGGT_SURFACE_PROFILE
)
# Physical thermal-camera calibration at the 1280 x 1024 source resolution.
# 9.83 mm is the sensor diagonal (not its width): f=12 mm gives fx=fy=2001.06 px,
# and its 35.47-degree horizontal FOV agrees with the supplied 35.4-degree value.
# VGGT cannot consume a known K directly. When enabled, its output point rays are
# recast through this K while retaining VGGT's predicted per-pixel depth.
VGGT_FIXED_SOURCE_INTRINSICS_ENABLED = False
# Experimental multi-view calibration refinement. This uses VGGT's native
# cross-frame tracks and fixed K, but deliberately does not use the dense
# per-frame ray-recast above.
VGGT_FIXED_K_TRACK_BA_ENABLED = not bool(
    ENABLE_LY_DIRECT_ANCHOR_PIPELINE and LY_STRICT_VGGT_SURFACE_PROFILE
)
VGGT_TRACK_BA_QUERY_COLUMNS = 18
VGGT_TRACK_BA_QUERY_ROWS = 14
VGGT_FIXED_SOURCE_INTRINSICS = {
    "fx": 2001.0577474459521,
    "fy": 2001.0577474459521,
    "cx": 640.0,
    "cy": 512.0,
    "width": 1280.0,
    "height": 1024.0,
    "focal_len_mm": 12.0,
    "sensor_diagonal_mm": 9.83,
    "horizontal_fov_deg": 35.4,
}
# True: rasterize every finite point returned by the window reconstruction.
# False: use the legacy radius/percentile/side-length crop below.


BEV_USE_FULL_POINT_CLOUD = True
BEV_MAX_RADIUS_M = 360.0
BEV_MAX_SIDE_PX = 1800
# Extra satellite-map context around every side of the BEV footprint, in metres.
SATELLITE_FOOTPRINT_EXPAND_M = 20
SATELLITE_MAX_PITCH_GROUND_RANGE_M = 1200.0
SATELLITE_BEV_OVERLAY_ALPHA = 0.45

ANCHOR_MATCH_METHOD = "minima"  # "template": template_match_optimizer peak-shape; "minima": MINIMA_Roma
# Two logically parallel satellite observations.  Both branches estimate a
# candidate for the same window; the fused result is applied exactly once.
ENABLE_BEV_ANCHOR = False
ENABLE_MULTIFRAME_3D_UTM_ANCHOR = True
ENABLE_DUAL_ANCHOR_FUSION = True
# Conditional cross-check/relocalization: LY remains the primary branch.  BEV
# runs only when LY is rejected, makes a large innovation, or the sequence has
# already lost recent anchors.  Set False to restore the original behavior.
ENABLE_BEV_RESCUE_MODE = True
BEV_RESCUE_LOST_AFTER_REJECTIONS = 2
# Keep BEV and satellite crops at their original metric scale.  Rescue may
# change the estimated pose, but it must not enlarge the search footprint.
BEV_RESCUE_EXTRA_MARGIN_STEP_M = 0.0
BEV_RESCUE_MAX_EXTRA_MARGIN_M = 0.0
BEV_RESCUE_AGREEMENT_POSITION_M = 20.0
BEV_RESCUE_AGREEMENT_YAW_DEG = 6.0
BEV_RESCUE_AGREEMENT_SCALE_LOG = 0.15
# A BEV-only rescue is not allowed to rewrite the sequential anchor state from
# one match.  The first hypothesis is kept pending and must agree with a later
# overlapping window.  Set False to restore the former one-shot lost recovery.
ENABLE_BEV_RESCUE_TEMPORAL_CONFIRMATION = False
BEV_RESCUE_CONFIRM_MIN_OVERLAP_FRAMES = 3
BEV_RESCUE_CONFIRM_POSITION_M = 20.0
BEV_RESCUE_CONFIRM_YAW_DEG = 6.0
BEV_RESCUE_CONFIRM_SCALE_LOG = 0.15
BEV_RESCUE_PENDING_MAX_AGE_WINDOWS = 1
BEV_RESCUE_CONFIRMED_APPLY_BLEND = 0.65
# When the direct LY oblique crop has drifted, use an accepted same-scale BEV
# match to recenter the oblique satellite tiles, then run LY once more as the
# geometric verifier.
ENABLE_BEV_GUIDED_LY_RETRY = True
BEV_GUIDED_LY_USE_TEMPLATE_COARSE = False
BEV_GUIDED_LY_EXTRA_MARGIN_M = 0.0
BEV_GUIDED_LY_MIN_INLIERS = 30
BEV_GUIDED_LY_MIN_INLIER_RATIO = 0.08
BEV_GUIDED_LY_MAX_RMSE_M = 6.5
BEV_GUIDED_LY_MAX_SCALE_LOG = 0.35
# Sequence-level state machine.  The existing LY + BEV-rescue path stays
# untouched for ordinary flights.  If the first reconstructed window moves
# tangentially to its camera/view direction (the typical centre-facing orbit),
# the whole sequence instead uses the legacy per-window BEV anchor behaviour.
ENABLE_ORBIT_LEGACY_BEV_PIPELINE = True
ORBIT_LEGACY_BEV_MIN_VALID_PAIRS = 5
ORBIT_LEGACY_BEV_MIN_SUPPORT_RATIO = 0.70
ORBIT_LEGACY_BEV_MIN_PERPENDICULAR_ANGLE_DEG = 65.0
ORBIT_LEGACY_BEV_MIN_NET_YAW_CHANGE_DEG = 12.0
ORBIT_LEGACY_BEV_MIN_TOTAL_YAW_CHANGE_DEG = 18.0
# Multi-frame image -> satellite -> VGGT point-map correspondence branch.
# A non-positive count uses every frame, matching ly's window-level solve.
# MULTIFRAME_KEYFRAME_COUNT = 0 if ENABLE_LY_DIRECT_ANCHOR_PIPELINE else 5
MULTIFRAME_KEYFRAME_COUNT =  3
# Follow ly/ObliqueLoc: crop a fixed 512 px square around each propagated
# optical-axis ground point.  At 0.3 m/px this is 153.6 m per side.
MULTIFRAME_SATELLITE_TILE_SIZE_PX = 1024
MULTIFRAME_ROTATION_CONTEXT_RATIO = 0.25
MULTIFRAME_POINT_LOOKUP_RADIUS_PX = 5.0
MULTIFRAME_USE_RAYCAST = False
MULTIFRAME_RAYCAST_EXCLUDE_QUERY_FRAME_POINTS = False
MULTIFRAME_RAYCAST_DEPTH_EPSILON = 0.0
MULTIFRAME_RAYCAST_DEPTH_WEIGHT = 0.0
MULTIFRAME_GRID_SIZE = 12 if ENABLE_LY_DIRECT_ANCHOR_PIPELINE else 6
MULTIFRAME_MAX_MATCHES_PER_GRID_PAIR = 8 if ENABLE_LY_DIRECT_ANCHOR_PIPELINE else 4
MULTIFRAME_MAX_CORRESPONDENCES_PER_FRAME = 1000 if ENABLE_LY_DIRECT_ANCHOR_PIPELINE else 450
MULTIFRAME_MIN_CORRESPONDENCES = 20 if ENABLE_LY_DIRECT_ANCHOR_PIPELINE else 36
MULTIFRAME_MIN_INLIERS = 80 if ENABLE_LY_DIRECT_ANCHOR_PIPELINE else 24
MULTIFRAME_MIN_INLIER_RATIO = 0.01 if ENABLE_LY_DIRECT_ANCHOR_PIPELINE else 0.08
MULTIFRAME_RANSAC_THRESHOLD_M = 12.0 if ENABLE_LY_DIRECT_ANCHOR_PIPELINE else 10.0
MULTIFRAME_MAX_RMSE_M = 15.0 if ENABLE_LY_DIRECT_ANCHOR_PIPELINE else 8.0
# A weak/occluded selected keyframe must not reject a robust consensus from
# the other frames.  Keep this only for strict all-views ablations.
MULTIFRAME_REQUIRE_ALL_SELECTED_INLIER_FRAMES = False
MULTIFRAME_RANSAC_ITERATIONS = 5000
MULTIFRAME_RANSAC_SAMPLE_SIZE = 4
MULTIFRAME_RANSAC_MIN_UAV_GRIDS = 4
MULTIFRAME_RANSAC_MIN_SAT_GRIDS = 4
MULTIFRAME_RANSAC_MIN_HULL_AREA_FRAC = 0.01
MULTIFRAME_RANSAC_COLLINEAR_EPS = 0.03
MULTIFRAME_RANSAC_MIN_LATERAL_SPAN_FRAC = 0.08
MULTIFRAME_RANSAC_MAX_SAMPLE_RETRIES = 100
MULTIFRAME_ROBUST_ITERS = 5
MULTIFRAME_HUBER_DELTA_M = 6.0
# Do not retry the direct UAV-to-satellite match with alternative yaw angles.
# Each window now runs MINIMA once for each selected keyframe at the propagated
# yaw only.
MULTIFRAME_YAW_OFFSETS_DEG = (0.0,)
MULTIFRAME_MAX_ACCEPTED_YAW_OFFSET_DEG = 15.0
MULTIFRAME_GATE_STRONG_DISTANCE_M = 10.0
MULTIFRAME_GATE_WEAK_DISTANCE_M = 30.0
MULTIFRAME_GATE_WEAK_MIN_INLIERS = 150
MULTIFRAME_GATE_WEAK_MAX_RMSE_M = 10.0
MULTIFRAME_GATE_WEAK_MIN_SAT_GRIDS = 6
MULTIFRAME_GATE_OVERRIDE_MAX_DISTANCE_M = 180
MULTIFRAME_GATE_OVERRIDE_MIN_SAT_GRIDS = 80
# MINIMA can keep excellent positional support while its window-level SWG yaw
# becomes ambiguous on repetitive thermal texture.  Position still uses full
# SWG; attitude is fused independently around the stable no-anchor VGGT yaw.
LY_DIRECT_YAW_CORRECTION_LIMIT_DEG = 8.0

# Agreement thresholds decide whether two valid candidates may be averaged.
# They are not hard rejection gates: disagreement selects the better-supported
# branch conservatively instead of averaging incompatible transforms.
DUAL_ANCHOR_AGREEMENT_POSITION_M = 35.0
DUAL_ANCHOR_AGREEMENT_YAW_DEG = 8.0
DUAL_ANCHOR_AGREEMENT_SCALE_LOG = 0.25
DUAL_ANCHOR_CONFLICT_MULTIFRAME_SCORE_RATIO = 0.85
ANCHOR_APPLY_SATELLITE_YAW = True
# LY applies the complete accepted SWG Sim(2) to the current window.  Keep the
# legacy causal scale filter only for the original BEV pipeline, where scale
# was intentionally withheld from each individual satellite observation.
ANCHOR_APPLY_SATELLITE_SCALE = bool(ENABLE_LY_DIRECT_ANCHOR_PIPELINE)
SEQUENTIAL_ANCHOR_SCALE_FILTER_ENABLED = not bool(ENABLE_LY_DIRECT_ANCHOR_PIPELINE)
SEQUENTIAL_ANCHOR_SCALE_MIN_RAW = 0.65
SEQUENTIAL_ANCHOR_SCALE_MAX_RAW = 1.35
SEQUENTIAL_ANCHOR_SCALE_MIN_MULTIPLIER = 0.60
SEQUENTIAL_ANCHOR_SCALE_MAX_MULTIPLIER = 1.60
SEQUENTIAL_ANCHOR_SCALE_INITIAL_STD_LOG = 0.35
SEQUENTIAL_ANCHOR_SCALE_PROCESS_STD_LOG = 0.015
SEQUENTIAL_ANCHOR_SCALE_MIN_MEASUREMENT_STD_LOG = 0.065
SEQUENTIAL_ANCHOR_SCALE_MAX_MEASUREMENT_STD_LOG = 0.25
# Do not start changing metric scale from a lone plausible match.  First
# collect several high-quality, mutually consistent anchors in one direction.
SEQUENTIAL_ANCHOR_SCALE_WARMUP_REQUIRED = 3
SEQUENTIAL_ANCHOR_SCALE_WARMUP_MIN_RATIO = 0.20
SEQUENTIAL_ANCHOR_SCALE_WARMUP_MIN_INLIERS = 500
SEQUENTIAL_ANCHOR_SCALE_WARMUP_MAX_RMSE_M = 5.4
SEQUENTIAL_ANCHOR_SCALE_WARMUP_MIN_DEVIATION = 0.06
SEQUENTIAL_ANCHOR_SCALE_WARMUP_MAX_LOG_SPREAD = 0.12
# A sequence-level correction of the height-derived metric scale.  `1.0`
# preserves the original behaviour.  It is intentionally independent from
# `ANCHOR_APPLY_SATELLITE_SCALE`: the former corrects the local VGGT-to-metre
# conversion once, whereas the latter applies a fresh Sim(2) scale at every
# satellite anchor.
SEQUENCE_METRIC_SCALE_MULTIPLIER = float(
    os.environ.get("SEQUENCE_METRIC_SCALE_MULTIPLIER", "1.0")
)
if not np.isfinite(SEQUENCE_METRIC_SCALE_MULTIPLIER) or SEQUENCE_METRIC_SCALE_MULTIPLIER <= 0.0:
    raise ValueError("SEQUENCE_METRIC_SCALE_MULTIPLIER must be finite and > 0")
# Optional second-pass map, e.g. {"DJI_..._0007": 1.2048}.  This lets one
# batch use a distinct, sequence-level scale without confusing it with a
# global correction shared by every flight.
SEQUENCE_METRIC_SCALE_MAP_PATH = os.environ.get("SEQUENCE_METRIC_SCALE_MAP_PATH", "").strip()
SEQUENCE_METRIC_SCALE_MAP: dict[str, float] = {}
if SEQUENCE_METRIC_SCALE_MAP_PATH:
    with open(SEQUENCE_METRIC_SCALE_MAP_PATH, "r", encoding="utf-8") as file:
        raw_scale_map = json.load(file)
    if not isinstance(raw_scale_map, dict):
        raise ValueError("SEQUENCE_METRIC_SCALE_MAP_PATH must contain a JSON object")
    for _name, _scale in raw_scale_map.items():
        _value = float(_scale)
        if not np.isfinite(_value) or _value <= 0.0:
            raise ValueError(f"Invalid sequence metric scale for {_name}: {_scale}")
        SEQUENCE_METRIC_SCALE_MAP[str(_name)] = _value
# A per-window scale estimate is the least stable part of a satellite Sim(2)
# match.  It must agree with earlier accepted anchors before it can alter the
# propagated VGGT trajectory.  Translation is always retained at the window
# pivot, and yaw remains independently controlled by its own consistency test.
# The full 19-sequence ablation is currently worse with this enabled.  Keep
# the implementation and diagnostics available for targeted experiments, but
# preserve the established Sim(2) behaviour as the default.
ANCHOR_ROBUST_COMPONENT_FUSION = False
ANCHOR_COMPONENT_CONSENSUS_MIN_HISTORY = 2
ANCHOR_SCALE_CONSENSUS_REL_TOLERANCE = 0.05
ANCHOR_YAW_CONSENSUS_DEG = 3.0
ANCHOR_MAX_APPLIED_YAW_DEG = 5.0
# Evaluation-only ablation: keep the VGGT height/yaw but replace its pitch
# when back-projecting a satellite-matched ground point to the camera center.
# Leave this False for normal inference.
USE_GT_PITCH_FOR_ANCHOR_BACKPROJECTION = False
USE_GT_HEIGHT_FOR_ANCHOR_BACKPROJECTION = False
MINIMA_METHOD = "MINIMA_Roma"
MINIMA_MIN_CONF = 0.0
MINIMA_MIN_MATCHES = 12
MINIMA_INLIER_RATIO_GATE_ENABLED = True
MINIMA_MIN_INLIER_RATIO = 0.16
MINIMA_RANSAC_THRESHOLD_M = 8.0
MINIMA_MAX_RMSE_M = 5.5
# Normal-scale anchors may correct position/yaw.  A high-quality match outside
# this narrow range is not discarded: it becomes a scale-only observation for
# the causal filter, never a current-window pose correction.
MINIMA_RESIDUAL_SCALE_MIN = 0.85
MINIMA_RESIDUAL_SCALE_MAX = 1.42
MINIMA_SCALE_OBSERVATION_MIN = 0.65
MINIMA_SCALE_OBSERVATION_MAX = 1.55

TEMPLATE_SEARCH_MARGIN_M = 160.0
TEMPLATE_YAW_MIN_DEG = -18.0
TEMPLATE_YAW_MAX_DEG = 18.0
TEMPLATE_YAW_STEP_DEG = 3.0
TEMPLATE_TOPK_PER_YAW = 5
TEMPLATE_NMS_RADIUS_M = 45.0
TEMPLATE_MIN_NCC_SCORE = -1.0
OVERLAP_MAX_RMSE_M = 20.0
ANCHOR_CONTINUITY_GATE_ENABLED = True
TEMPLATE_ANCHOR_CONTINUITY_GATE_ENABLED = True
MINIMA_ANCHOR_CONTINUITY_GATE_ENABLED = True
# Position innovation is diagnostic-only. Large corrections are blended into
# later windows instead of being rejected outright.
ANCHOR_LARGE_POSITION_INNOVATION_M = 60.0
ANCHOR_LARGE_POSITION_INNOVATION_BLEND = 0.50
ANCHOR_MAX_YAW_INNOVATION_DEG = 8.0
# Ablation switch: when False, a large yaw innovation is recorded but does not
# reject the whole anchor.  Keep the threshold itself for diagnostics/blending.
ANCHOR_YAW_INNOVATION_HARD_REJECT_ENABLED = False
ANCHOR_LARGE_YAW_INNOVATION_BLEND = 0.50
# Keep extrapolation diagnostics, but do not hard-reject satellite anchors
# from an already drifting propagated trajectory.
ANCHOR_EXTRAPOLATION_GATE_ENABLED = False
ANCHOR_EXTRAPOLATION_HISTORY = 3
ANCHOR_EXTRAPOLATION_MIN_HISTORY = 2
ANCHOR_EXTRAPOLATION_MAX_POSITION_ERROR_M = 45.0
ANCHOR_EXTRAPOLATION_MAX_YAW_ERROR_DEG = 10.0

ANCHOR_ACCEPTED_WEIGHT = 5.0
PROPAGATED_WINDOW_WEIGHT = 1.0
# Final global position-graph refinement. Set to True to enable it.
USE_FINAL_GLOBAL_POSE_GRAPH = False
# True: keep VGGT-only relative motion as odometry and use satellite matches only
# as soft anchor observations. False restores the previous behavior, where each
# anchor Sim(2) scale also changes the odometry inside its window.
POSE_GRAPH_USE_ANCHOR_FREE_ODOMETRY = True
POSE_GRAPH_ODOM_SIGMA_M = 1.5
POSE_GRAPH_ANCHOR_SIGMA_M = 6.0
POSE_GRAPH_OPTIMIZE_GLOBAL_SCALE = True
POSE_GRAPH_GLOBAL_SCALE_PRIOR_SIGMA = 0.25
POSE_GRAPH_GLOBAL_SCALE_WARN_MIN = 0.55
POSE_GRAPH_GLOBAL_SCALE_WARN_MAX = 1.80


def seed_everything(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    cv2.setRNGSeed(int(seed))


def record_stage_timing(
    totals: dict[str, dict[str, float | int]],
    stage: str,
    started_at: float,
    window_row: dict[str, Any] | None = None,
) -> float:
    """Accumulate a coarse pipeline-stage wall time."""
    elapsed = float(time.perf_counter() - started_at)
    stats = totals.setdefault(stage, {"total_sec": 0.0, "call_count": 0})
    stats["total_sec"] = float(stats["total_sec"]) + elapsed
    stats["call_count"] = int(stats["call_count"]) + 1
    if window_row is not None:
        window_row[f"{stage}_sec"] = elapsed
    return elapsed


def build_stage_timing_rows(
    totals: dict[str, dict[str, float | int]],
    sequence_total_sec: float,
    window_count: int,
    frame_count: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    denominator = max(float(sequence_total_sec), 1e-12)
    for stage, stats in totals.items():
        total_sec = float(stats["total_sec"])
        call_count = int(stats["call_count"])
        rows.append({
            "stage": stage,
            "total_sec": total_sec,
            "percent_of_sequence": 100.0 * total_sec / denominator,
            "call_count": call_count,
            "mean_sec_per_call": total_sec / max(call_count, 1),
            "mean_sec_per_window": total_sec / max(int(window_count), 1),
            "mean_sec_per_frame": total_sec / max(int(frame_count), 1),
        })
    measured_sec = float(sum(float(row["total_sec"]) for row in rows))
    unattributed_sec = max(0.0, float(sequence_total_sec) - measured_sec)
    rows.append({
        "stage": "other_unattributed_overhead",
        "total_sec": unattributed_sec,
        "percent_of_sequence": 100.0 * unattributed_sec / denominator,
        "call_count": 1,
        "mean_sec_per_call": unattributed_sec,
        "mean_sec_per_window": unattributed_sec / max(int(window_count), 1),
        "mean_sec_per_frame": unattributed_sec / max(int(frame_count), 1),
    })
    rows.sort(key=lambda row: float(row["total_sec"]), reverse=True)
    return rows


def load_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def template_match_optimizer_path() -> Path:
    preferred = [
        path for path in sorted(ROOT.glob("template_match_optimizer-*.py"))
        if "back" not in path.stem.lower()
    ]
    if preferred:
        return preferred[0]
    fallback = ROOT / "template_match_optimizer.py"
    if fallback.exists():
        return fallback
    raise FileNotFoundError("Cannot find template_match_optimizer module")


def wrap_deg(value: float) -> float:
    return float((float(value) + 180.0) % 360.0 - 180.0)


def apply_sim2(matrix: np.ndarray, points_xy: np.ndarray) -> np.ndarray:
    pts = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
    mat = np.asarray(matrix, dtype=np.float64).reshape(2, 3)
    return pts @ mat[:, :2].T + mat[:, 2]


def compose_sim2(outer: np.ndarray, inner: np.ndarray) -> np.ndarray:
    """Return outer(inner(x)) for two 2x3 similarities."""
    a = np.asarray(outer, dtype=np.float64).reshape(2, 3)
    b = np.asarray(inner, dtype=np.float64).reshape(2, 3)
    out = np.zeros((2, 3), dtype=np.float64)
    out[:, :2] = a[:, :2] @ b[:, :2]
    out[:, 2] = a[:, :2] @ b[:, 2] + a[:, 2]
    return out


def invert_sim2(matrix: np.ndarray) -> np.ndarray:
    """Return the inverse of a non-degenerate 2x3 similarity."""
    mat = np.asarray(matrix, dtype=np.float64).reshape(2, 3)
    linear_inv = np.linalg.inv(mat[:, :2])
    out = np.zeros((2, 3), dtype=np.float64)
    out[:, :2] = linear_inv
    out[:, 2] = -linear_inv @ mat[:, 2]
    return out


def sim2_from_pivot(
    pivot_local_xy: np.ndarray,
    pivot_utm_xy: np.ndarray,
    scale: float,
    yaw_deg: float,
) -> np.ndarray:
    """Build local->UTM Sim(2) from its mapping at a shared local pivot."""
    theta = math.radians(float(yaw_deg))
    linear = float(scale) * np.array([
        [math.cos(theta), -math.sin(theta)],
        [math.sin(theta), math.cos(theta)],
    ], dtype=np.float64)
    pivot_local = np.asarray(pivot_local_xy, dtype=np.float64).reshape(2)
    pivot_utm = np.asarray(pivot_utm_xy, dtype=np.float64).reshape(2)
    matrix = np.zeros((2, 3), dtype=np.float64)
    matrix[:, :2] = linear
    matrix[:, 2] = pivot_utm - linear @ pivot_local
    return matrix


def blend_sim2_at_local_pivot(
    start_matrix: np.ndarray,
    end_matrix: np.ndarray,
    pivot_local_xy: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Blend two similarities in position/yaw/log-scale without matrix collapse."""
    weight = float(np.clip(alpha, 0.0, 1.0))
    pivot = np.asarray(pivot_local_xy, dtype=np.float64).reshape(1, 2)
    start_position = apply_sim2(start_matrix, pivot)[0]
    end_position = apply_sim2(end_matrix, pivot)[0]
    start_scale, start_yaw = sim2_scale_yaw(start_matrix)
    end_scale, end_yaw = sim2_scale_yaw(end_matrix)
    position = (1.0 - weight) * start_position + weight * end_position
    log_scale = (1.0 - weight) * math.log(max(start_scale, 1e-12)) + weight * math.log(max(end_scale, 1e-12))
    yaw = circular_weighted_mean([start_yaw, end_yaw], [1.0 - weight, weight])
    return sim2_from_pivot(pivot_local_xy, position, math.exp(log_scale), yaw)


def sim2_scale_yaw(matrix: np.ndarray) -> tuple[float, float]:
    mat = np.asarray(matrix, dtype=np.float64).reshape(2, 3)
    scale = float(math.sqrt(max(abs(np.linalg.det(mat[:, :2])), 0.0)))
    theta = float(math.degrees(math.atan2(mat[1, 0], mat[0, 0])))
    return scale, wrap_deg(theta)


def satellite_residual_for_pose(
    residual: np.ndarray,
    pivot_utm: np.ndarray,
    apply_yaw: bool | None = None,
    apply_scale: bool | None = None,
) -> np.ndarray:
    """Keep enabled Sim(2) components while preserving the raw mapping at a UTM pivot."""
    raw_scale, raw_yaw = sim2_scale_yaw(residual)
    use_yaw = ANCHOR_APPLY_SATELLITE_YAW if apply_yaw is None else bool(apply_yaw)
    use_scale = ANCHOR_APPLY_SATELLITE_SCALE if apply_scale is None else bool(apply_scale)
    scale = float(raw_scale) if use_scale else 1.0
    yaw_deg = float(raw_yaw) if use_yaw else 0.0
    yaw_rad = math.radians(yaw_deg)
    raw = np.asarray(residual, dtype=np.float64).reshape(2, 3)
    pivot = np.asarray(pivot_utm, dtype=np.float64).reshape(2)
    result = np.zeros((2, 3), dtype=np.float64)
    result[:, :2] = scale * np.array([
        [math.cos(yaw_rad), -math.sin(yaw_rad)],
        [math.sin(yaw_rad), math.cos(yaw_rad)],
    ])
    # The raw translation is tied to raw scale/yaw and cannot be reused after
    # disabling either component. Keep the raw residual's mapping at pivot.
    target_at_pivot = raw[:, :2] @ pivot + raw[:, 2]
    result[:, 2] = target_at_pivot - result[:, :2] @ pivot
    return result


def accepted_anchor_component_history(
    states: list["WindowState"],
    key: str,
    limit: int,
) -> list[float]:
    """Return recent finite raw satellite components from accepted windows."""
    values: list[float] = []
    for state in reversed(states):
        if not state.anchor_accepted:
            continue
        value = state.anchor_stats.get(key)
        try:
            value = float(value)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(value):
            continue
        values.append(value)
        if len(values) >= limit:
            break
    return list(reversed(values))


def component_consensus(
    current: float,
    history: list[float],
    min_history: int,
    tolerance: float,
    circular: bool = False,
) -> tuple[bool, float | None, float | None]:
    """Check whether a component agrees with enough accepted anchor history."""
    if len(history) < int(min_history):
        return False, None, None
    reference = float(np.median(np.asarray(history, dtype=np.float64)))
    if circular:
        deviation = abs(wrap_deg(float(current) - reference))
    else:
        deviation = abs(float(current) / max(abs(reference), 1e-9) - 1.0)
    return bool(deviation <= float(tolerance)), reference, float(deviation)


def update_sequential_anchor_scale(
    current_multiplier: float,
    current_log_variance: float,
    raw_anchor_scale: float,
    inlier_ratio: float,
    inlier_count: float,
    rmse_m: float,
    enabled: bool | None = None,
) -> tuple[float, float, dict[str, Any]]:
    """One causal scale update; its result is used from the next window only."""
    current = float(current_multiplier)
    raw = float(raw_anchor_scale)
    filter_enabled = (
        bool(SEQUENTIAL_ANCHOR_SCALE_FILTER_ENABLED)
        if enabled is None else bool(enabled)
    )
    diagnostics: dict[str, Any] = {
        "enabled": filter_enabled,
        "multiplier_before": current,
        "log_variance_before": float(current_log_variance),
        "raw_anchor_scale": raw,
    }
    if not filter_enabled:
        diagnostics["reason"] = "disabled"
        return current, float(current_log_variance), diagnostics
    if not (np.isfinite(current) and current > 0.0 and np.isfinite(raw) and raw > 0.0):
        diagnostics["reason"] = "invalid_scale"
        return current, float(current_log_variance), diagnostics
    if not (SEQUENTIAL_ANCHOR_SCALE_MIN_RAW <= raw <= SEQUENTIAL_ANCHOR_SCALE_MAX_RAW):
        diagnostics["reason"] = "raw_scale_outside_causal_filter_range"
        return current, float(current_log_variance), diagnostics
    # Scalar Kalman update in log-scale.  The state begins uncertain, so an
    # early high-quality anchor can establish metric scale; later anchors only
    # refine it.  Low-support/high-RMSE matches receive larger R automatically.
    ratio_quality = float(np.clip((float(inlier_ratio) - MINIMA_MIN_INLIER_RATIO) / 0.45, 0.0, 1.0))
    count_quality = float(np.clip(float(inlier_count) / 1200.0, 0.0, 1.0))
    quality = float(math.sqrt(ratio_quality * count_quality))
    rmse_fraction = float(np.clip(float(rmse_m) / max(MINIMA_MAX_RMSE_M, 1e-6), 0.0, 1.0))
    measurement_std = float(np.clip(
        SEQUENTIAL_ANCHOR_SCALE_MIN_MEASUREMENT_STD_LOG
        + 0.14 * (1.0 - quality)
        + 0.035 * rmse_fraction,
        SEQUENTIAL_ANCHOR_SCALE_MIN_MEASUREMENT_STD_LOG,
        SEQUENTIAL_ANCHOR_SCALE_MAX_MEASUREMENT_STD_LOG,
    ))
    predicted_variance = max(float(current_log_variance), 1e-12) + (
        SEQUENTIAL_ANCHOR_SCALE_PROCESS_STD_LOG ** 2
    )
    measurement_variance = measurement_std ** 2
    gain = float(predicted_variance / (predicted_variance + measurement_variance))
    updated_log = math.log(current) + gain * math.log(raw)
    proposed = math.exp(updated_log)
    updated = float(np.clip(
        proposed,
        SEQUENTIAL_ANCHOR_SCALE_MIN_MULTIPLIER,
        SEQUENTIAL_ANCHOR_SCALE_MAX_MULTIPLIER,
    ))
    updated_variance = float((1.0 - gain) * predicted_variance)
    diagnostics.update({
        "accepted_for_scale_update": True,
        "kalman_gain": gain,
        "ratio_quality": ratio_quality,
        "count_quality": count_quality,
        "combined_quality": quality,
        "measurement_std_log": measurement_std,
        "log_variance_after": updated_variance,
        "multiplier_after": updated,
        "clamped": bool(updated != proposed),
    })
    return updated, updated_variance, diagnostics


def sequential_scale_warmup_observation(
    raw_anchor_scale: float,
    inlier_ratio: float,
    inlier_count: float,
    rmse_m: float,
) -> dict[str, float] | None:
    """Return a trustworthy pre-filter scale observation, else None."""
    raw = float(raw_anchor_scale)
    if not (
        np.isfinite(raw)
        and SEQUENTIAL_ANCHOR_SCALE_MIN_RAW <= raw <= SEQUENTIAL_ANCHOR_SCALE_MAX_RAW
        and float(inlier_ratio) >= SEQUENTIAL_ANCHOR_SCALE_WARMUP_MIN_RATIO
        and float(inlier_count) >= SEQUENTIAL_ANCHOR_SCALE_WARMUP_MIN_INLIERS
        and float(rmse_m) <= SEQUENTIAL_ANCHOR_SCALE_WARMUP_MAX_RMSE_M
        and abs(math.log(raw)) >= math.log(1.0 + SEQUENTIAL_ANCHOR_SCALE_WARMUP_MIN_DEVIATION)
    ):
        return None
    weight = float(max(inlier_ratio, 0.01) * max(inlier_count, 1.0) / max(rmse_m, 0.5))
    return {"raw_scale": raw, "log_scale": float(math.log(raw)), "weight": weight}


def bootstrap_sequential_anchor_scale(
    current_multiplier: float,
    observations: list[dict[str, float]],
) -> tuple[float, float, dict[str, Any]]:
    """Initialize the causal filter from consistent warm-up observations."""
    logs = np.asarray([item["log_scale"] for item in observations], dtype=np.float64)
    weights = np.asarray([item["weight"] for item in observations], dtype=np.float64)
    average_log = float(np.sum(logs * weights) / max(float(weights.sum()), 1e-12))
    multiplier = float(np.clip(
        float(current_multiplier) * math.exp(average_log),
        SEQUENTIAL_ANCHOR_SCALE_MIN_MULTIPLIER,
        SEQUENTIAL_ANCHOR_SCALE_MAX_MULTIPLIER,
    ))
    # Keep a finite posterior variance: later anchors may refine this initial
    # estimate but cannot immediately overwrite it.
    variance = max(float(np.var(logs)), SEQUENTIAL_ANCHOR_SCALE_MIN_MEASUREMENT_STD_LOG ** 2)
    return multiplier, variance, {
        "enabled": True,
        "activated": True,
        "reason": "consistent_high_quality_warmup",
        "warmup_count": int(len(observations)),
        "warmup_raw_scales": [float(item["raw_scale"]) for item in observations],
        "multiplier_after": multiplier,
        "log_variance_after": variance,
    }


def estimate_sequence_metric_scale(window_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    """Robustly summarize the *one* scale correction supported by a sequence.

    This is a calibration diagnostic, not another per-window correction.  The
    returned multiplier is meant for a second, normal inference pass with
    `ANCHOR_APPLY_SATELLITE_SCALE=False`, so the only metric-scale change is
    made at `sim2_from_first_gt`.
    """
    samples: list[dict[str, float]] = []
    for summary in window_summaries:
        if not bool(summary.get("anchor_accepted", False)):
            continue
        # Window summaries store this record under ``anchor``.  Keep the legacy
        # key as a fallback for older cached summaries.
        stats = summary.get("anchor", summary.get("anchor_stats", {})) or {}
        try:
            scale = float(stats.get("satellite_raw_scale"))
            inlier_ratio = float(stats.get("inlier_ratio"))
            inlier_count = float(stats.get("inlier_count"))
            rmse = float(stats.get("rmse"))
        except (TypeError, ValueError):
            continue
        if not (np.isfinite(scale) and scale > 0.0 and np.isfinite(rmse) and rmse > 0.0):
            continue
        # Accepted anchors already pass the geometric gates.  Weight remaining
        # evidence by support and inverse reprojection/map residual.
        weight = max(inlier_ratio, 0.01) * max(inlier_count, 1.0) / max(rmse, 0.5)
        samples.append({
            "window_idx": float(summary.get("window_idx", -1)),
            "raw_scale": scale,
            "log_scale": float(math.log(scale)),
            "weight": float(weight),
        })
    if not samples:
        return {
            "available": False,
            "reason": "no_accepted_anchor_with_finite_scale",
            "recommended_multiplier": 1.0,
        }
    logs = np.asarray([s["log_scale"] for s in samples], dtype=np.float64)
    median_log = float(np.median(logs))
    mad = float(np.median(np.abs(logs - median_log)))
    # Never make the filter narrower than a 6% scale discrepancy.  This keeps
    # normal satellite-match noise from turning one sequence into one sample.
    keep_log_deviation = max(math.log(1.06), 2.5 * 1.4826 * mad)
    kept = [s for s in samples if abs(s["log_scale"] - median_log) <= keep_log_deviation]
    weights = np.asarray([s["weight"] for s in kept], dtype=np.float64)
    kept_logs = np.asarray([s["log_scale"] for s in kept], dtype=np.float64)
    robust_log = float(np.sum(weights * kept_logs) / max(float(weights.sum()), 1e-12))
    return {
        "available": True,
        "method": "accepted_anchor_weighted_log_mean_after_mad_trim",
        "sample_count": int(len(samples)),
        "kept_sample_count": int(len(kept)),
        "raw_scale_median": float(math.exp(median_log)),
        "raw_scale_mad_log": mad,
        "trim_log_deviation": keep_log_deviation,
        "recommended_multiplier": float(math.exp(robust_log)),
        "samples": samples,
        "kept_window_indices": [int(s["window_idx"]) for s in kept],
    }


def camera_target_from_ground_anchor_with_pitch(
    residual_for_pose: np.ndarray,
    ground_prior: dict[str, Any],
    pitch_deg: float,
    height_m: float | None = None,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Back-project a matched ground point using a replacement pitch value.

    The satellite residual constrains a ground point.  This helper is only for
    controlled ablations: it preserves the VGGT height and yaw, replacing the
    pitch used to recover the camera center from that matched ground point.
    """
    try:
        valid = bool(ground_prior.get("valid", False))
        ground_before = np.asarray(ground_prior["center_utm"], dtype=np.float64).reshape(2)
        vggt_height_m = float(ground_prior["height_m"])
        yaw_deg = float(ground_prior["pred_yaw_deg"])
        vggt_pitch_deg = float(ground_prior["pred_pitch_deg"])
        replacement_pitch_deg = float(pitch_deg)
    except (KeyError, TypeError, ValueError):
        return None, {"valid": False, "reason": "missing_ground_backprojection_inputs"}
    down_deg = abs(replacement_pitch_deg)
    if not (
        valid
        and np.isfinite(ground_before).all()
        and np.isfinite(vggt_height_m)
        and np.isfinite(yaw_deg)
        and np.isfinite(vggt_pitch_deg)
        and np.isfinite(replacement_pitch_deg)
        and vggt_height_m > 0.0
        and 0.1 < down_deg < 89.9
    ):
        return None, {"valid": False, "reason": "invalid_ground_backprojection_inputs"}
    replacement_height_m = float(height_m) if height_m is not None else vggt_height_m
    if not np.isfinite(replacement_height_m) or replacement_height_m <= 0.0:
        return None, {"valid": False, "reason": "invalid_replacement_height"}
    ground_after = apply_sim2(residual_for_pose, ground_before.reshape(1, 2))[0]
    ground_range_m = replacement_height_m / max(math.tan(math.radians(down_deg)), 1e-12)
    ground_range_m = min(float(ground_range_m), float(SATELLITE_MAX_PITCH_GROUND_RANGE_M))
    yaw_rad = math.radians(yaw_deg)
    offset = np.array([
        math.sin(yaw_rad) * ground_range_m,
        math.cos(yaw_rad) * ground_range_m,
    ], dtype=np.float64)
    target_camera = ground_after - offset
    vggt_down_deg = abs(vggt_pitch_deg)
    vggt_range_m = (
        vggt_height_m / max(math.tan(math.radians(vggt_down_deg)), 1e-12)
        if 0.1 < vggt_down_deg < 89.9
        else float("nan")
    )
    return target_camera, {
        "valid": True,
        "ground_prior_utm": ground_before.tolist(),
        "ground_matched_utm": ground_after.tolist(),
        "vggt_pitch_deg": vggt_pitch_deg,
        "replacement_pitch_deg": replacement_pitch_deg,
        "vggt_height_m": vggt_height_m,
        "replacement_height_m": replacement_height_m,
        "vggt_ground_range_m": float(vggt_range_m),
        "replacement_pitch_ground_range_m": float(ground_range_m),
        "ground_range_delta_m": float(ground_range_m - vggt_range_m),
    }


def fit_similarity(src_xy: np.ndarray, dst_xy: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray | None:
    src = np.asarray(src_xy, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst_xy, dtype=np.float64).reshape(-1, 2)
    if len(src) < 2 or src.shape != dst.shape:
        return None
    if weights is None:
        w = np.ones(len(src), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        if len(w) != len(src):
            w = np.ones(len(src), dtype=np.float64)
    w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
    if float(w.sum()) <= 1e-12:
        w[:] = 1.0
    w /= float(w.sum())
    src_mean = np.sum(src * w[:, None], axis=0)
    dst_mean = np.sum(dst * w[:, None], axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean
    variance = float(np.sum(w * np.sum(src_c ** 2, axis=1)))
    if variance <= 1e-12:
        return None
    covariance = (dst_c * w[:, None]).T @ src_c
    try:
        u, singular, vt = np.linalg.svd(covariance)
    except np.linalg.LinAlgError:
        return None
    sign = np.eye(2, dtype=np.float64)
    if np.linalg.det(u @ vt) < 0:
        sign[-1, -1] = -1
    rotation = u @ sign @ vt
    scale = float(np.sum(singular * np.diag(sign)) / variance)
    if not np.isfinite(scale) or scale <= 1e-12:
        return None
    matrix = np.zeros((2, 3), dtype=np.float64)
    matrix[:, :2] = scale * rotation
    matrix[:, 2] = dst_mean - scale * rotation @ src_mean
    return matrix


def similarity_ransac(
    src_xy: np.ndarray,
    dst_xy: np.ndarray,
    confidences: np.ndarray | None,
    threshold: float,
    min_inliers: int,
    iterations: int = 1800,
) -> tuple[np.ndarray | None, np.ndarray, dict[str, Any]]:
    src = np.asarray(src_xy, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst_xy, dtype=np.float64).reshape(-1, 2)
    finite = np.isfinite(src).all(axis=1) & np.isfinite(dst).all(axis=1)
    src, dst = src[finite], dst[finite]
    if confidences is None:
        conf = np.ones(len(src), dtype=np.float64)
    else:
        conf = np.asarray(confidences, dtype=np.float64).reshape(-1)[:len(finite)][finite]
        conf = np.where(np.isfinite(conf) & (conf > 0), conf, 1.0)
    if len(src) < max(3, int(min_inliers)):
        return None, np.zeros(len(src), dtype=bool), {
            "reason": "too_few_correspondences",
            "candidate_count": int(len(src)),
        }
    rng = np.random.default_rng(GLOBAL_RANDOM_SEED + len(src))
    order = np.argsort(-conf)
    pool = order[:min(len(order), 1000)]
    best_mask = None
    best_matrix = None
    best_score = (-1, float("inf"))
    for _ in range(max(1, int(iterations))):
        ids = rng.choice(pool, 3, replace=False)
        matrix = fit_similarity(src[ids], dst[ids], conf[ids])
        if matrix is None:
            continue
        residual = np.linalg.norm(apply_sim2(matrix, src) - dst, axis=1)
        mask = residual <= float(threshold)
        count = int(mask.sum())
        if count < 2:
            continue
        rmse = float(np.sqrt(np.mean(residual[mask] ** 2)))
        if count > best_score[0] or (count == best_score[0] and rmse < best_score[1]):
            best_score = (count, rmse)
            best_mask = mask
            best_matrix = matrix
    if best_mask is None or int(best_mask.sum()) < int(min_inliers):
        return None, np.zeros(len(src), dtype=bool), {
            "reason": "ransac_failed_or_low_inliers",
            "candidate_count": int(len(src)),
            "inlier_count": int(0 if best_mask is None else best_mask.sum()),
        }
    refined = fit_similarity(src[best_mask], dst[best_mask], conf[best_mask])
    if refined is not None:
        best_matrix = refined
    residual = np.linalg.norm(apply_sim2(best_matrix, src) - dst, axis=1)
    best_mask = residual <= float(threshold)
    count = int(best_mask.sum())
    scale, yaw = sim2_scale_yaw(best_matrix)
    return best_matrix, best_mask, {
        "candidate_count": int(len(src)),
        "inlier_count": count,
        "inlier_ratio": float(count / max(len(src), 1)),
        "rmse": float(np.sqrt(np.mean(residual[best_mask] ** 2))) if count else float("nan"),
        "median_residual": float(np.median(residual[best_mask])) if count else float("nan"),
        "scale": scale,
        "yaw_deg": yaw,
        "threshold": float(threshold),
    }


def fit_similarity_anchored(
    src_xy: np.ndarray,
    dst_xy: np.ndarray,
    anchor_src: np.ndarray,
    anchor_dst: np.ndarray,
    weights: np.ndarray | None = None,
) -> np.ndarray | None:
    """LY constrained Sim(2): the propagated camera anchor is mapped exactly."""
    src = np.asarray(src_xy, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst_xy, dtype=np.float64).reshape(-1, 2)
    anchor_src = np.asarray(anchor_src, dtype=np.float64).reshape(2)
    anchor_dst = np.asarray(anchor_dst, dtype=np.float64).reshape(2)
    if len(src) < 1 or src.shape != dst.shape:
        return None
    if weights is None:
        weight = np.ones(len(src), dtype=np.float64)
    else:
        weight = np.asarray(weights, dtype=np.float64).reshape(-1)
        if len(weight) != len(src):
            weight = np.ones(len(src), dtype=np.float64)
    weight = np.where(np.isfinite(weight) & (weight > 0.0), weight, 0.0)
    if float(weight.sum()) <= 1e-12:
        weight[:] = 1.0
    weight /= float(weight.sum())
    src_centered = src - anchor_src
    dst_centered = dst - anchor_dst
    variance = float(np.sum(weight * np.sum(src_centered ** 2, axis=1)))
    if variance <= 1e-12 or not np.isfinite(variance):
        return None
    covariance = (dst_centered * weight[:, None]).T @ src_centered
    try:
        u, singular, vt = np.linalg.svd(covariance)
    except np.linalg.LinAlgError:
        return None
    sign = np.eye(2, dtype=np.float64)
    if np.linalg.det(u @ vt) < 0.0:
        sign[-1, -1] = -1.0
    rotation = u @ sign @ vt
    scale = float(np.sum(singular * np.diag(sign)) / variance)
    if not np.isfinite(scale) or scale <= 1e-12:
        return None
    matrix = np.zeros((2, 3), dtype=np.float64)
    matrix[:, :2] = scale * rotation
    matrix[:, 2] = anchor_dst - matrix[:, :2] @ anchor_src
    return matrix


def _convex_hull_area(points_xy: np.ndarray) -> float:
    points = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < 3:
        return 0.0
    return float(abs(cv2.contourArea(cv2.convexHull(points.astype(np.float32)))))


def _bbox_area(points_xy: np.ndarray) -> float:
    points = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
    if len(points) < 2:
        return 0.0
    span = np.ptp(points, axis=0)
    return float(max(span[0] * span[1], 0.0))


def _spread_ratio(points_xy: np.ndarray) -> float:
    points = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
    if len(points) < 3:
        return 0.0
    singular = np.linalg.svd(points - np.mean(points, axis=0), compute_uv=False)
    if len(singular) < 2 or float(singular[0]) <= 1e-12:
        return 0.0
    return float(singular[-1] / singular[0])


def _lateral_span_ratio(
    sample_xy: np.ndarray,
    all_xy: np.ndarray,
    camera_center_xy: np.ndarray,
) -> float:
    sample = np.asarray(sample_xy, dtype=np.float64).reshape(-1, 2)
    points = np.asarray(all_xy, dtype=np.float64).reshape(-1, 2)
    center = np.asarray(camera_center_xy, dtype=np.float64).reshape(2)
    relative = sample - center
    direction = np.mean(relative, axis=0)
    norm = float(np.linalg.norm(direction))
    if norm <= 1e-9:
        return 0.0
    lateral = np.array([-direction[1], direction[0]], dtype=np.float64) / norm
    return float(np.ptp(sample @ lateral) / max(np.linalg.norm(np.ptp(points, axis=0)), 1e-9))


def similarity_ransac_anchored_like_ly(
    src_xy: np.ndarray,
    dst_xy: np.ndarray,
    confidences: np.ndarray,
    uav_grid_ids: np.ndarray,
    sat_grid_ids: np.ndarray,
    camera_center_xy: np.ndarray,
    anchor_src_xy: np.ndarray,
    anchor_dst_xy: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray, dict[str, Any]]:
    src = np.asarray(src_xy, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst_xy, dtype=np.float64).reshape(-1, 2)
    confidence = np.asarray(confidences, dtype=np.float64).reshape(-1)
    uav_grid = np.asarray(uav_grid_ids, dtype=np.int32).reshape(-1)
    sat_grid = np.asarray(sat_grid_ids, dtype=np.int32).reshape(-1)
    finite = np.isfinite(src).all(axis=1) & np.isfinite(dst).all(axis=1) & np.isfinite(confidence)
    src, dst, confidence = src[finite], dst[finite], confidence[finite]
    uav_grid, sat_grid = uav_grid[finite], sat_grid[finite]
    count = len(src)
    failed_mask = np.zeros(count, dtype=bool)
    if count < int(MULTIFRAME_MIN_CORRESPONDENCES):
        return None, failed_mask, {"reason": "too_few_correspondences", "candidate_count": count}
    if (
        np.unique(uav_grid).size < int(MULTIFRAME_RANSAC_MIN_UAV_GRIDS)
        or np.unique(sat_grid).size < int(MULTIFRAME_RANSAC_MIN_SAT_GRIDS)
    ):
        return None, failed_mask, {"reason": "insufficient_grid_diversity", "candidate_count": count}
    order = np.argsort(-confidence)
    sample_pool = order[:min(count, 500)]
    score_ids = order[:min(count, 2000)]
    sample_size = min(
        max(
            3,
            int(MULTIFRAME_RANSAC_SAMPLE_SIZE),
            int(MULTIFRAME_RANSAC_MIN_UAV_GRIDS),
            int(MULTIFRAME_RANSAC_MIN_SAT_GRIDS),
        ),
        len(sample_pool),
    )
    rng = np.random.default_rng(GLOBAL_RANDOM_SEED + count)
    src_area = max(_bbox_area(src), 1e-12)
    dst_area = max(_bbox_area(dst), 1e-12)
    best_matrix: np.ndarray | None = None
    best_score = (-1, float("inf"), -1.0)
    valid_sets = 0
    for _ in range(int(MULTIFRAME_RANSAC_ITERATIONS)):
        chosen: np.ndarray | None = None
        for _retry in range(int(MULTIFRAME_RANSAC_MAX_SAMPLE_RETRIES)):
            candidate_ids = rng.choice(sample_pool, size=sample_size, replace=False)
            sample_src, sample_dst = src[candidate_ids], dst[candidate_ids]
            valid_sample = (
                np.unique(uav_grid[candidate_ids]).size >= int(MULTIFRAME_RANSAC_MIN_UAV_GRIDS)
                and np.unique(sat_grid[candidate_ids]).size >= int(MULTIFRAME_RANSAC_MIN_SAT_GRIDS)
                and _convex_hull_area(sample_src) / src_area >= float(MULTIFRAME_RANSAC_MIN_HULL_AREA_FRAC)
                and _convex_hull_area(sample_dst) / dst_area >= float(MULTIFRAME_RANSAC_MIN_HULL_AREA_FRAC)
                and _spread_ratio(sample_src) >= float(MULTIFRAME_RANSAC_COLLINEAR_EPS)
                and _spread_ratio(sample_dst) >= float(MULTIFRAME_RANSAC_COLLINEAR_EPS)
                and _lateral_span_ratio(sample_src, src, camera_center_xy)
                >= float(MULTIFRAME_RANSAC_MIN_LATERAL_SPAN_FRAC)
            )
            if valid_sample:
                chosen = candidate_ids
                valid_sets += 1
                break
        if chosen is None:
            continue
        matrix = fit_similarity_anchored(
            src[chosen], dst[chosen], anchor_src_xy, anchor_dst_xy, confidence[chosen]
        )
        if matrix is None:
            continue
        residual = np.linalg.norm(apply_sim2(matrix, src[score_ids]) - dst[score_ids], axis=1)
        inliers = residual <= float(MULTIFRAME_RANSAC_THRESHOLD_M)
        inlier_count = int(np.count_nonzero(inliers))
        if inlier_count <= 0:
            continue
        rmse = float(np.sqrt(np.mean(residual[inliers] ** 2)))
        conf_sum = float(np.sum(confidence[score_ids][inliers]))
        score = (inlier_count, -rmse, conf_sum)
        if score > (best_score[0], -best_score[1], best_score[2]):
            best_matrix = matrix
            best_score = (inlier_count, rmse, conf_sum)
    if best_matrix is None:
        return None, failed_mask, {
            "reason": "no_valid_minimal_sets" if valid_sets == 0 else "ransac_no_model",
            "candidate_count": count,
        }
    residual = np.linalg.norm(apply_sim2(best_matrix, src) - dst, axis=1)
    inliers = residual <= float(MULTIFRAME_RANSAC_THRESHOLD_M)
    if np.any(inliers):
        refined = fit_similarity_anchored(
            src[inliers], dst[inliers], anchor_src_xy, anchor_dst_xy, confidence[inliers]
        )
        if refined is not None:
            best_matrix = refined
    for _ in range(int(MULTIFRAME_ROBUST_ITERS)):
        residual = np.linalg.norm(apply_sim2(best_matrix, src) - dst, axis=1)
        support = residual <= 3.0 * float(MULTIFRAME_RANSAC_THRESHOLD_M)
        huber = np.ones_like(residual)
        large = residual > float(MULTIFRAME_HUBER_DELTA_M)
        huber[large] = float(MULTIFRAME_HUBER_DELTA_M) / np.maximum(residual[large], 1e-12)
        weights = np.maximum(confidence, 1e-6) * huber
        weights[~support] = 0.0
        refined = fit_similarity_anchored(src, dst, anchor_src_xy, anchor_dst_xy, weights)
        if refined is None:
            break
        best_matrix = refined
    residual = np.linalg.norm(apply_sim2(best_matrix, src) - dst, axis=1)
    inliers = residual <= float(MULTIFRAME_RANSAC_THRESHOLD_M)
    inlier_count = int(np.count_nonzero(inliers))
    scale, yaw = sim2_scale_yaw(best_matrix)
    return best_matrix, inliers, {
        "candidate_count": count,
        "inlier_count": inlier_count,
        "inlier_ratio": float(inlier_count / max(count, 1)),
        "rmse": float(np.sqrt(np.mean(residual[inliers] ** 2))) if inlier_count else float("nan"),
        "median_residual": float(np.median(residual[inliers])) if inlier_count else float("nan"),
        "scale": float(scale),
        "yaw_deg": float(yaw),
        "threshold": float(MULTIFRAME_RANSAC_THRESHOLD_M),
        "valid_minimal_sets": int(valid_sets),
        "uav_unique_grids": int(np.unique(uav_grid[inliers]).size) if inlier_count else 0,
        "sat_unique_grids": int(np.unique(sat_grid[inliers]).size) if inlier_count else 0,
        "anchored": True,
    }


@dataclass
class GroundGeometry:
    origin: np.ndarray
    basis_x: np.ndarray
    basis_y: np.ndarray
    up: np.ndarray
    camera_xy: np.ndarray
    camera_height: np.ndarray
    camera_forward_xy: np.ndarray
    point_xy: np.ndarray
    point_height: np.ndarray


@dataclass
class WindowState:
    window_idx: int
    frame_indices: list[int]
    frame_names: list[str]
    geometry: GroundGeometry
    local_to_utm: np.ndarray
    camera_utm: np.ndarray
    camera_yaw: np.ndarray
    height_scale_m_per_local: float
    anchor_accepted: bool
    anchor_stats: dict[str, Any] = field(default_factory=dict)


def predict_window_center_from_history(
    states: list[WindowState],
    target_frame_idx: float,
    history: int,
    min_history: int,
) -> dict[str, Any] | None:
    usable: list[tuple[float, np.ndarray, float, int]] = []
    for state in states[-max(int(history), 1):]:
        if not state.frame_indices or len(state.camera_utm) == 0:
            continue
        center_local_idx = len(state.frame_indices) // 2
        center_local_idx = min(center_local_idx, len(state.camera_utm) - 1)
        center_frame_idx = float(state.frame_indices[center_local_idx])
        center_xy = np.asarray(state.camera_utm[center_local_idx], dtype=np.float64)
        center_yaw = float(state.camera_yaw[center_local_idx])
        if np.isfinite(center_frame_idx) and np.isfinite(center_xy).all() and np.isfinite(center_yaw):
            usable.append((center_frame_idx, center_xy, center_yaw, int(state.window_idx)))
    if len(usable) < max(int(min_history), 1):
        return None
    t = np.asarray([item[0] for item in usable], dtype=np.float64)
    xy = np.asarray([item[1] for item in usable], dtype=np.float64)
    yaw_unwrapped = np.degrees(np.unwrap(np.radians([item[2] for item in usable])))
    if len(usable) >= 2 and float(np.ptp(t)) > 1e-6:
        pred_e = float(np.polyval(np.polyfit(t, xy[:, 0], 1), float(target_frame_idx)))
        pred_n = float(np.polyval(np.polyfit(t, xy[:, 1], 1), float(target_frame_idx)))
        pred_yaw = wrap_deg(float(np.polyval(np.polyfit(t, yaw_unwrapped, 1), float(target_frame_idx))))
        mode = "linear_fit"
    else:
        pred_e = float(xy[-1, 0])
        pred_n = float(xy[-1, 1])
        pred_yaw = wrap_deg(float(yaw_unwrapped[-1]))
        mode = "hold_last"
    return {
        "mode": mode,
        "history_count": int(len(usable)),
        "history_window_indices": [int(item[3]) for item in usable],
        "target_frame_idx": float(target_frame_idx),
        "predicted_center_utm": [pred_e, pred_n],
        "predicted_yaw_deg": float(pred_yaw),
    }


def camera_centers(extrinsics: np.ndarray) -> np.ndarray:
    r = np.asarray(extrinsics, dtype=np.float64)[:, :3, :3]
    t = np.asarray(extrinsics, dtype=np.float64)[:, :3, 3]
    return -np.einsum("nij,nj->ni", np.transpose(r, (0, 2, 1)), t)


def local_xy_from_xyz_canon(points_xyz: np.ndarray, pitch_deg: float) -> np.ndarray:
    """LY ground-plane canonicalization using allowed metadata pitch."""
    points = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
    if not np.isfinite(pitch_deg):
        return np.column_stack([points[:, 0], points[:, 2]])
    angle = math.radians(abs(float(pitch_deg)))
    z_canon = -math.sin(angle) * points[:, 1] + math.cos(angle) * points[:, 2]
    return np.column_stack([points[:, 0], z_canon])


def estimate_ground_plane(points: np.ndarray, cameras: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < 100:
        raise ValueError("Too few VGGT points for ground-plane estimation")
    rng = np.random.default_rng(seed)
    if len(pts) > 60_000:
        pts = pts[rng.choice(len(pts), 60_000, replace=False)]
    q05, q95 = np.percentile(pts, [5, 95], axis=0)
    scene_span = float(np.linalg.norm(q95 - q05))
    threshold = max(1e-4, 0.006 * scene_span)
    best_mask = None
    best_count = -1
    best_normal = None
    best_d = None
    for _ in range(420):
        ids = rng.choice(len(pts), 3, replace=False)
        p0, p1, p2 = pts[ids]
        normal = np.cross(p1 - p0, p2 - p0)
        norm = float(np.linalg.norm(normal))
        if norm < 1e-9:
            continue
        normal /= norm
        d = -float(normal @ p0)
        distance = np.abs(pts @ normal + d)
        mask = distance <= threshold
        count = int(mask.sum())
        if count > best_count:
            best_count = count
            best_mask = mask
            best_normal = normal
            best_d = d
    if best_mask is None or best_count < 100:
        raise ValueError("Ground-plane RANSAC failed")
    plane_pts = pts[best_mask]
    center = np.mean(plane_pts, axis=0)
    _, _, vt = np.linalg.svd(plane_pts - center, full_matrices=False)
    normal = vt[-1]
    normal /= max(float(np.linalg.norm(normal)), 1e-12)
    signed_camera = (np.asarray(cameras, dtype=np.float64) - center) @ normal
    if float(np.median(signed_camera)) < 0:
        normal = -normal
        signed_camera = -signed_camera
    return center, normal, {
        "sample_count": int(len(pts)),
        "inlier_count": int(best_count),
        "inlier_ratio": float(best_count / max(len(pts), 1)),
        "threshold_local": float(threshold),
        "scene_span_local": float(scene_span),
        "camera_height_local_median": float(np.median(signed_camera)),
    }


def build_ground_geometry(
    prediction: Any,
    seed: int,
    canonical_pitch_deg: float | None = None,
) -> tuple[GroundGeometry, dict[str, Any]]:
    points = np.asarray(prediction.points, dtype=np.float64)
    cameras = camera_centers(prediction.extrinsics)
    origin, up, stats = estimate_ground_plane(points, cameras, seed)
    trajectory = cameras[-1] - cameras[0] if len(cameras) > 1 else np.zeros(3)
    basis_x = trajectory - up * float(trajectory @ up)
    if float(np.linalg.norm(basis_x)) < 1e-7:
        first_c2w = np.asarray(prediction.extrinsics[0, :3, :3], dtype=np.float64).T
        basis_x = first_c2w[:, 0] - up * float(first_c2w[:, 0] @ up)
    basis_x /= max(float(np.linalg.norm(basis_x)), 1e-12)
    basis_y = np.cross(up, basis_x)
    basis_y /= max(float(np.linalg.norm(basis_y)), 1e-12)
    camera_delta = cameras - origin
    point_delta = points - origin
    camera_xy = np.column_stack([camera_delta @ basis_x, camera_delta @ basis_y])
    point_xy = np.column_stack([point_delta @ basis_x, point_delta @ basis_y])
    camera_h = camera_delta @ up
    point_h = point_delta @ up
    forward_xy = []
    for ext in np.asarray(prediction.extrinsics, dtype=np.float64):
        forward = ext[:3, :3].T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        forward_xy.append([float(forward @ basis_x), float(forward @ basis_y)])
    if canonical_pitch_deg is not None and np.isfinite(float(canonical_pitch_deg)):
        camera_xy = local_xy_from_xyz_canon(cameras, float(canonical_pitch_deg))
        point_xy = local_xy_from_xyz_canon(points, float(canonical_pitch_deg))
        forward_world = np.asarray([
            ext[:3, :3].T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
            for ext in np.asarray(prediction.extrinsics, dtype=np.float64)
        ])
        forward_xy = local_xy_from_xyz_canon(forward_world, float(canonical_pitch_deg))
        stats["horizontal_coordinate_mode"] = "ly_pitch_canonical_xz"
        stats["canonical_pitch_deg"] = float(canonical_pitch_deg)
    else:
        stats["horizontal_coordinate_mode"] = "estimated_ground_plane"
    return GroundGeometry(
        origin=origin,
        basis_x=basis_x,
        basis_y=basis_y,
        up=up,
        camera_xy=camera_xy,
        camera_height=camera_h,
        camera_forward_xy=np.asarray(forward_xy, dtype=np.float64),
        point_xy=point_xy,
        point_height=point_h,
    ), stats


def _multiframe_keyframe_indices(frame_count: int) -> list[int]:
    if int(MULTIFRAME_KEYFRAME_COUNT) <= 0:
        return list(range(max(0, int(frame_count))))
    count = min(max(1, int(MULTIFRAME_KEYFRAME_COUNT)), max(1, int(frame_count)))
    return sorted({int(round(value)) for value in np.linspace(0, frame_count - 1, count)})


def _source_pixels_to_vggt(
    points_px: np.ndarray,
    source_width: int,
    source_height: int,
) -> np.ndarray:
    sx, sy, pad_left, pad_top, _rw, _rh = _vggt_pad_preprocess_affine(
        int(source_width), int(source_height), int(VGGT_TARGET_SIZE)
    )
    points = np.asarray(points_px, dtype=np.float64).reshape(-1, 2)
    return np.column_stack([
        points[:, 0] * float(sx) + float(pad_left),
        points[:, 1] * float(sy) + float(pad_top),
    ])


def _dual_grid_balanced_indices(
    uav_px: np.ndarray,
    sat_px: np.ndarray,
    confidence: np.ndarray,
    uav_shape: tuple[int, int],
    sat_shape: tuple[int, int],
) -> np.ndarray:
    """Keep confident matches while preventing one texture patch dominating a frame."""
    uav = np.asarray(uav_px, dtype=np.float64).reshape(-1, 2)
    sat = np.asarray(sat_px, dtype=np.float64).reshape(-1, 2)
    conf = np.asarray(confidence, dtype=np.float64).reshape(-1)
    if len(uav) == 0:
        return np.zeros((0,), dtype=np.int64)
    grid = max(1, int(MULTIFRAME_GRID_SIZE))
    uh, uw = max(1, int(uav_shape[0])), max(1, int(uav_shape[1]))
    sh, sw = max(1, int(sat_shape[0])), max(1, int(sat_shape[1]))
    ugx = np.clip((uav[:, 0] / uw * grid).astype(np.int32), 0, grid - 1)
    ugy = np.clip((uav[:, 1] / uh * grid).astype(np.int32), 0, grid - 1)
    sgx = np.clip((sat[:, 0] / sw * grid).astype(np.int32), 0, grid - 1)
    sgy = np.clip((sat[:, 1] / sh * grid).astype(np.int32), 0, grid - 1)
    uav_grid = ugy * grid + ugx
    sat_grid = sgy * grid + sgx
    order = np.argsort(-np.where(np.isfinite(conf), conf, -np.inf))
    uav_counts = np.zeros(grid * grid, dtype=np.int32)
    sat_counts = np.zeros(grid * grid, dtype=np.int32)
    selected: list[int] = []
    for idx in order:
        uav_id = int(uav_grid[idx])
        sat_id = int(sat_grid[idx])
        if (
            uav_counts[uav_id] >= int(MULTIFRAME_MAX_MATCHES_PER_GRID_PAIR)
            or sat_counts[sat_id] >= int(MULTIFRAME_MAX_MATCHES_PER_GRID_PAIR)
        ):
            continue
        uav_counts[uav_id] += 1
        sat_counts[sat_id] += 1
        selected.append(int(idx))
        if len(selected) >= int(MULTIFRAME_MAX_CORRESPONDENCES_PER_FRAME):
            break
    return np.asarray(selected, dtype=np.int64)


def _grid_ids_for_points(
    points_px: np.ndarray,
    shape_hw: tuple[int, int],
) -> np.ndarray:
    points = np.asarray(points_px, dtype=np.float64).reshape(-1, 2)
    height, width = max(1, int(shape_hw[0])), max(1, int(shape_hw[1]))
    grid = max(1, int(MULTIFRAME_GRID_SIZE))
    gx = np.floor(np.clip(points[:, 0], 0.0, width - 1.0) / width * grid).astype(np.int32)
    gy = np.floor(np.clip(points[:, 1], 0.0, height - 1.0) / height * grid).astype(np.int32)
    return np.clip(gy, 0, grid - 1) * grid + np.clip(gx, 0, grid - 1)


def _candidate_quality_score(stats: dict[str, Any], multiframe: bool = False) -> float:
    if not bool(stats.get("accepted", False)):
        return 0.0
    count = max(0.0, float(stats.get("inlier_count", 0.0)))
    ratio = max(0.0, float(stats.get("inlier_ratio", 0.0)))
    rmse = float(stats.get("rmse", stats.get("rmse_m", float("inf"))))
    if not np.isfinite(rmse):
        return 0.0
    count_score = min(1.0, math.log1p(count) / math.log1p(500.0))
    ratio_score = min(1.0, ratio / 0.20)
    rmse_score = math.exp(-rmse / 8.0)
    score = 0.35 * count_score + 0.35 * ratio_score + 0.30 * rmse_score
    if multiframe:
        required_frame_count = max(
            len(stats.get("selected_local_indices", [])), 1
        )
        frame_score = min(
            1.0,
            float(stats.get("inlier_frame_count", 0.0))
            / float(required_frame_count),
        )
        score *= 0.65 + 0.35 * frame_score
    return float(np.clip(score, 1e-6, 1.0))


def crop_satellite_tile_at_utm_like_ly(
    ref_map_full: np.ndarray,
    region_config: dict[str, Any],
    center_e: float,
    center_n: float,
    tile_size_px: int,
) -> tuple[np.ndarray, float, float, float, bool, dict[str, Any]]:
    """Fixed-pixel satellite crop used by ly/ObliqueLoc's anchor branch."""
    resolution = float(region_config[f"{REGION_NAME}_{REF_TYPE}_REF_resolution"])
    init_e = float(region_config[f"{REGION_NAME}_{REF_TYPE}_REF_initialX"])
    init_n = float(region_config[f"{REGION_NAME}_{REF_TYPE}_REF_initialY"])
    map_h, map_w = ref_map_full.shape[:2]
    size = int(tile_size_px)
    if size <= 0:
        raise ValueError(f"tile_size_px must be positive, got {size}")
    if size > map_w or size > map_h:
        raise ValueError(
            f"tile_size_px={size} exceeds satellite map size {map_w}x{map_h}"
        )

    center_x = (float(center_e) - init_e) / resolution
    center_y = (init_n - float(center_n)) / resolution
    half = size // 2
    x0_raw = int(round(center_x - half))
    y0_raw = int(round(center_y - half))
    x0 = int(np.clip(x0_raw, 0, map_w - size))
    y0 = int(np.clip(y0_raw, 0, map_h - size))
    x1, y1 = x0 + size, y0 + size
    crop = ref_map_full[y0:y1, x0:x1].copy()
    if crop.shape[:2] != (size, size):
        raise ValueError(f"fixed satellite crop has shape {crop.shape[:2]}, expected {(size, size)}")

    origin_e = init_e + x0 * resolution
    origin_n = init_n - y0 * resolution
    actual_center_e = origin_e + 0.5 * size * resolution
    actual_center_n = origin_n - 0.5 * size * resolution
    fully_inside = bool(
        x0_raw >= 0 and y0_raw >= 0
        and x0_raw + size <= map_w and y0_raw + size <= map_h
    )
    meta: dict[str, Any] = {
        "crop_strategy": "ly_fixed_pixel_tile",
        "tile_size_px": int(size),
        "source_x0_px": int(x0),
        "source_y0_px": int(y0),
        "source_x1_px": int(x1),
        "source_y1_px": int(y1),
        "requested_center_e": float(center_e),
        "requested_center_n": float(center_n),
        "actual_center_e": float(actual_center_e),
        "actual_center_n": float(actual_center_n),
        "center_shift_m": float(math.hypot(actual_center_e - center_e, actual_center_n - center_n)),
        "min_e": float(origin_e),
        "max_e": float(origin_e + size * resolution),
        "min_n": float(origin_n - size * resolution),
        "max_n": float(origin_n),
        "width_m": float(size * resolution),
        "height_m": float(size * resolution),
        "gsd_m_per_px": float(resolution),
    }
    return crop, float(origin_e), float(origin_n), float(resolution), fully_inside, meta


def rotate_satellite_tile_with_ly_context(
    legacy: Any,
    ref_map_full: np.ndarray,
    north_up_tile: np.ndarray,
    crop_meta: dict[str, Any],
    rotation_deg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Rotate a padded real-map patch, then center-crop to the fixed tile size."""
    height, width = north_up_tile.shape[:2]
    center = (width * 0.5, height * 0.5)
    forward = cv2.getRotationMatrix2D(center, float(rotation_deg), 1.0).astype(np.float64)
    inverse = cv2.invertAffineTransform(forward).astype(np.float64)
    if abs(float(rotation_deg) % 360.0) < 1e-9:
        return legacy.make_satellite_thermal_gray(north_up_tile), forward, inverse, 0

    pad_each = int(math.ceil(max(width, height) * float(MULTIFRAME_ROTATION_CONTEXT_RATIO)))
    x0 = int(crop_meta["source_x0_px"])
    y0 = int(crop_meta["source_y0_px"])
    desired_x0, desired_y0 = x0 - pad_each, y0 - pad_each
    desired_x1, desired_y1 = x0 + width + pad_each, y0 + height + pad_each
    padded_w, padded_h = desired_x1 - desired_x0, desired_y1 - desired_y0
    padded_shape = (padded_h, padded_w) + tuple(ref_map_full.shape[2:])
    padded = np.zeros(padded_shape, dtype=ref_map_full.dtype)
    map_h, map_w = ref_map_full.shape[:2]
    source_x0, source_y0 = max(0, desired_x0), max(0, desired_y0)
    source_x1, source_y1 = min(map_w, desired_x1), min(map_h, desired_y1)
    if source_x1 > source_x0 and source_y1 > source_y0:
        padded[
            source_y0 - desired_y0:source_y1 - desired_y0,
            source_x0 - desired_x0:source_x1 - desired_x0,
        ] = ref_map_full[source_y0:source_y1, source_x0:source_x1]

    padded_input = legacy.make_satellite_thermal_gray(padded)
    padded_forward = cv2.getRotationMatrix2D(
        (padded_w * 0.5, padded_h * 0.5), float(rotation_deg), 1.0
    )
    rotated_padded = cv2.warpAffine(
        padded_input,
        padded_forward,
        (padded_w, padded_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    start_x = (padded_w - width) // 2
    start_y = (padded_h - height) // 2
    rotated = rotated_padded[start_y:start_y + height, start_x:start_x + width].copy()
    return rotated, forward, inverse, int(pad_each)


def build_multiframe_raycast_surface(
    prediction: Any,
    selected_local_indices: list[int],
) -> tuple[
    dict[int, np.ndarray],
    dict[int, np.ndarray],
    dict[int, np.ndarray],
    dict[int, np.ndarray],
    list[dict[str, Any]],
]:
    """Project the shared VGGT cloud only into selected keyframes."""
    points = np.asarray(prediction.points, dtype=np.float64).reshape(-1, 3)
    confidence = np.asarray(prediction.confidences, dtype=np.float64).reshape(-1)
    extrinsics = np.asarray(prediction.extrinsics, dtype=np.float64)
    intrinsics = np.asarray(prediction.intrinsics, dtype=np.float64)
    image_h, image_w = [int(value) for value in prediction.images_hw]
    point_frame_ids = np.asarray(prediction.point_frame_ids, dtype=np.int32).reshape(-1)
    finite_surface = np.isfinite(points).all(axis=1) & np.isfinite(confidence)
    index_maps: dict[int, np.ndarray] = {}
    depth_maps: dict[int, np.ndarray] = {}
    projected_xy_by_frame: dict[int, np.ndarray] = {}
    projected_depth_by_frame: dict[int, np.ndarray] = {}
    stats: list[dict[str, Any]] = []
    frame_count = int(len(extrinsics))
    selected = sorted({int(value) for value in selected_local_indices})
    invalid = [value for value in selected if value < 0 or value >= frame_count]
    if invalid:
        raise IndexError(
            f"Raycast keyframe indices out of range for {frame_count} frames: {invalid}"
        )
    for local_idx in selected:
        index_map = np.full((image_h, image_w), -1, dtype=np.int32)
        depth_map = np.full((image_h, image_w), np.inf, dtype=np.float32)
        ext = extrinsics[local_idx]
        intr = intrinsics[local_idx]
        camera = points @ ext[:3, :3].T + ext[:3, 3]
        depth = camera[:, 2]
        valid = finite_surface & np.isfinite(camera).all(axis=1) & (depth > 1e-8)
        projected_xy = np.full((len(points), 2), np.nan, dtype=np.float64)
        projected_xy[valid, 0] = (
            intr[0, 0] * camera[valid, 0] / depth[valid] + intr[0, 2]
        )
        projected_xy[valid, 1] = (
            intr[1, 1] * camera[valid, 1] / depth[valid] + intr[1, 2]
        )
        if MULTIFRAME_RAYCAST_EXCLUDE_QUERY_FRAME_POINTS and len(point_frame_ids) == len(valid):
            valid &= point_frame_ids != int(local_idx)
        ids = np.flatnonzero(valid)
        if len(ids):
            x = intr[0, 0] * camera[ids, 0] / depth[ids] + intr[0, 2]
            y = intr[1, 1] * camera[ids, 1] / depth[ids] + intr[1, 2]
            xi = np.rint(x).astype(np.int32)
            yi = np.rint(y).astype(np.int32)
            inside = (xi >= 0) & (xi < image_w) & (yi >= 0) & (yi < image_h)
            ids, xi, yi = ids[inside], xi[inside], yi[inside]
            z = depth[ids]
            if len(ids):
                flat = yi.astype(np.int64) * image_w + xi.astype(np.int64)
                order = np.lexsort((z, flat))
                flat_sorted = flat[order]
                first = np.ones(len(order), dtype=bool)
                first[1:] = flat_sorted[1:] != flat_sorted[:-1]
                chosen = order[first]
                chosen_flat = flat[chosen]
                index_map.reshape(-1)[chosen_flat] = ids[chosen].astype(np.int32)
                depth_map.reshape(-1)[chosen_flat] = z[chosen].astype(np.float32)
        index_maps[local_idx] = index_map
        depth_maps[local_idx] = depth_map
        projected_xy_by_frame[local_idx] = projected_xy.astype(np.float32)
        projected_depth_by_frame[local_idx] = depth.astype(np.float32)
        stats.append({
            "frame_local_idx": int(local_idx),
            "surface_points": int(np.count_nonzero(finite_surface)),
            "occupied_pixels": int(np.count_nonzero(index_map >= 0)),
        })
    return (
        index_maps,
        depth_maps,
        projected_xy_by_frame,
        projected_depth_by_frame,
        stats,
    )


def query_multiframe_raycast(
    index_map: np.ndarray,
    depth_map: np.ndarray,
    projected_xy: np.ndarray,
    projected_depth: np.ndarray,
    mapped_px: np.ndarray,
    radius_px: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return z-buffer point ids and pixel distances near each query pixel."""
    points = np.asarray(mapped_px, dtype=np.float64).reshape(-1, 2)
    output_ids = np.full(len(points), -1, dtype=np.int64)
    output_dist = np.full(len(points), np.inf, dtype=np.float64)
    height, width = index_map.shape[:2]
    radius = max(0, int(math.ceil(float(radius_px))))
    for query_idx, (x, y) in enumerate(points):
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        xi, yi = int(round(float(x))), int(round(float(y)))
        if xi < 0 or xi >= width or yi < 0 or yi >= height:
            continue
        x0, x1 = max(0, xi - radius), min(width, xi + radius + 1)
        y0, y1 = max(0, yi - radius), min(height, yi + radius + 1)
        local_ids = index_map[y0:y1, x0:x1]
        valid = local_ids >= 0
        if not np.any(valid):
            continue
        ids = local_ids[valid].astype(np.int64)
        ids = np.unique(ids)
        depths = np.asarray(projected_depth[ids], dtype=np.float64)
        px = np.asarray(projected_xy[ids], dtype=np.float64)
        finite = np.isfinite(px).all(axis=1) & np.isfinite(depths) & (depths > 1e-8)
        ids, depths, px = ids[finite], depths[finite], px[finite]
        if len(ids) == 0:
            continue
        distance_sq = np.sum((px - np.array([x, y])) ** 2, axis=1)
        inside = distance_sq <= float(radius_px) ** 2 + 1e-9
        if np.any(inside):
            ids, depths, distance_sq = ids[inside], depths[inside], distance_sq[inside]
        if float(MULTIFRAME_RAYCAST_DEPTH_WEIGHT) > 0.0:
            normalized_depth = (depths - np.min(depths)) / max(float(np.ptp(depths)), 1e-9)
            best = int(np.argmin(distance_sq + float(MULTIFRAME_RAYCAST_DEPTH_WEIGHT) * normalized_depth))
        else:
            min_depth = float(np.min(depths))
            near = depths <= min_depth + max(1e-6, float(MULTIFRAME_RAYCAST_DEPTH_EPSILON))
            near_ids = np.flatnonzero(near)
            best = int(near_ids[int(np.argmin(distance_sq[near]))])
        output_ids[query_idx] = int(ids[best])
        output_dist[query_idx] = float(math.sqrt(float(distance_sq[best])))
    return output_ids, output_dist


def _estimate_multiframe_3d_utm_anchor_attempt(
    legacy: Any,
    matcher: Any,
    prediction: Any,
    geometry: GroundGeometry,
    window_idx: int,
    image_paths: list[Path],
    frame_names: list[str],
    prior: np.ndarray,
    camera_utm_prior: np.ndarray,
    camera_yaw_prior: np.ndarray,
    predicted_ypr: list[dict[str, float]],
    frame_metadata: list[dict[str, float]],
    height_scale_m_per_local: float,
    ref_map_full: np.ndarray,
    region_config: dict[str, Any],
    out_dir: Path,
    save_visualizations: bool,
    yaw_offset_deg: float,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Estimate one absolute local->UTM Sim(2) from several original UAV frames."""
    summary: dict[str, Any] = {
        "enabled": bool(ENABLE_MULTIFRAME_3D_UTM_ANCHOR),
        "accepted": False,
        "match_method": "multiframe_original_image_3d_to_utm",
        "selected_local_indices": [],
        "selected_frames": [],
        "per_frame": [],
        "yaw_offset_deg": float(yaw_offset_deg),
        "timing": {
            "raycast_surface_sec": 0.0,
            "minima_matching_sec": 0.0,
            "similarity_ransac_sec": 0.0,
            "minima_call_count": 0,
        },
    }
    if not ENABLE_MULTIFRAME_3D_UTM_ANCHOR:
        summary["reason"] = "disabled"
        return None, summary
    if matcher is None:
        summary["reason"] = "requires_minima_matcher"
        return None, summary

    point_frame_ids = getattr(prediction, "point_frame_ids", None)
    point_xs = getattr(prediction, "point_xs", None)
    point_ys = getattr(prediction, "point_ys", None)
    if point_frame_ids is None or point_xs is None or point_ys is None:
        summary["reason"] = "vggt_point_pixel_provenance_unavailable"
        return None, summary
    point_frame_ids = np.asarray(point_frame_ids, dtype=np.int32).reshape(-1)
    point_xs = np.asarray(point_xs, dtype=np.int32).reshape(-1)
    point_ys = np.asarray(point_ys, dtype=np.int32).reshape(-1)
    point_confidence = np.asarray(prediction.confidences, dtype=np.float64).reshape(-1)
    if not (
        len(point_frame_ids) == len(point_xs) == len(point_ys)
        == len(geometry.point_xy) == len(point_confidence)
    ):
        summary["reason"] = "vggt_point_provenance_shape_mismatch"
        return None, summary

    from Matching_Models.MINIMA.MINIMA_match1 import MINIMA_match

    src_parts: list[np.ndarray] = []
    dst_parts: list[np.ndarray] = []
    conf_parts: list[np.ndarray] = []
    frame_parts: list[np.ndarray] = []
    uav_grid_parts: list[np.ndarray] = []
    sat_grid_parts: list[np.ndarray] = []
    visualization_parts: list[dict[str, Any]] = []
    selected_local = _multiframe_keyframe_indices(len(image_paths))
    summary["selected_local_indices"] = [int(value) for value in selected_local]
    summary["selected_frames"] = [str(frame_names[value]) for value in selected_local]
    summary["required_inlier_frame_count"] = (
        int(len(selected_local))
        if MULTIFRAME_REQUIRE_ALL_SELECTED_INLIER_FRAMES
        else 0
    )
    summary["require_all_selected_inlier_frames"] = bool(
        MULTIFRAME_REQUIRE_ALL_SELECTED_INLIER_FRAMES
    )
    prior_scale, _prior_yaw = sim2_scale_yaw(prior)
    raycast_index_maps: dict[int, np.ndarray] = {}
    raycast_depth_maps: dict[int, np.ndarray] = {}
    raycast_projected_xy: dict[int, np.ndarray] = {}
    raycast_projected_depth: dict[int, np.ndarray] = {}
    if ENABLE_LY_DIRECT_ANCHOR_PIPELINE and MULTIFRAME_USE_RAYCAST:
        raycast_started = time.perf_counter()
        (
            raycast_index_maps,
            raycast_depth_maps,
            raycast_projected_xy,
            raycast_projected_depth,
            raycast_stats,
        ) = (
            build_multiframe_raycast_surface(prediction, selected_local)
        )
        summary["timing"]["raycast_surface_sec"] = float(
            time.perf_counter() - raycast_started
        )
        summary["vggt_query_mode"] = "raycast"
        summary["raycast_stats"] = raycast_stats
        summary["raycast_selected_local_indices"] = [
            int(value) for value in selected_local
        ]
        summary["raycast_frame_count"] = int(len(raycast_stats))
    else:
        summary["vggt_query_mode"] = "pointmap_nearest"

    for local_idx in selected_local:
        frame_record: dict[str, Any] = {
            "local_idx": int(local_idx),
            "frame": str(frame_names[local_idx]),
            "status": "failed",
        }
        image = cv2.imread(str(image_paths[local_idx]), cv2.IMREAD_UNCHANGED)
        if image is None:
            frame_record["reason"] = "image_read_failed"
            summary["per_frame"].append(frame_record)
            continue
        source_h, source_w = image.shape[:2]
        ypr = predicted_ypr[local_idx]
        if ENABLE_LY_DIRECT_ANCHOR_PIPELINE and not USE_VGGT_PITCH_HEIGHT:
            metadata = frame_metadata[local_idx] if local_idx < len(frame_metadata) else {}
            yaw_deg = float(camera_yaw_prior[local_idx])
            pitch_deg = float(metadata.get("pitch_deg", float("nan")))
            height_m = float(metadata.get("rel_height_m", float("nan")))
            if not np.isfinite(height_m) or height_m <= 0.0:
                height_m = float(metadata.get("abs_height_m", float("nan")))
            crop_center_source = "ly_propagated_camera_metadata_pitch_rel_height"
        else:
            yaw_deg = float(ypr.get("yaw_deg", float("nan")))
            pitch_deg = float(ypr.get("pitch_deg", float("nan")))
            height_m = abs(float(geometry.camera_height[local_idx])) * float(height_scale_m_per_local)
            crop_center_source = "prior_camera_vggt_pitch_ground_intersection"
        camera_center = np.asarray(camera_utm_prior[local_idx], dtype=np.float64)
        down_deg = abs(pitch_deg)
        if (
            np.isfinite(yaw_deg) and np.isfinite(down_deg) and np.isfinite(height_m)
            and 0.1 < down_deg < 89.9 and height_m > 0.0
        ):
            ground_range = min(
                height_m / max(math.tan(math.radians(down_deg)), 1e-12),
                float(SATELLITE_MAX_PITCH_GROUND_RANGE_M),
            )
            yaw_rad = math.radians(yaw_deg)
            crop_center = camera_center + np.array([
                math.sin(yaw_rad) * ground_range,
                math.cos(yaw_rad) * ground_range,
            ], dtype=np.float64)
        else:
            ground_range = float("nan")
            crop_center = camera_center.copy()
            crop_center_source = "prior_camera_fallback"
        try:
            sat, sat_origin_e, sat_origin_n, sat_gsd, inside, crop_bounds = (
                crop_satellite_tile_at_utm_like_ly(
                    ref_map_full,
                    region_config,
                    float(crop_center[0]),
                    float(crop_center[1]),
                    int(MULTIFRAME_SATELLITE_TILE_SIZE_PX),
                )
            )
        except ValueError as exc:
            frame_record["reason"] = f"satellite_crop_failed:{exc}"
            summary["per_frame"].append(frame_record)
            continue
        uav_input = legacy.make_raw_thermal_bgr(
            image, np.full((source_h, source_w), 255, dtype=np.uint8)
        )
        rotation_deg = (
            float(yaw_deg) + float(yaw_offset_deg)
            if np.isfinite(yaw_deg) else float(yaw_offset_deg)
        )
        sat_north_input = legacy.make_satellite_thermal_gray(sat)
        sat_input, rotation_forward, rotation_inverse, rotation_context_px = (
            rotate_satellite_tile_with_ly_context(
                legacy,
                ref_map_full,
                sat,
                crop_bounds,
                rotation_deg,
            )
        )
        # Keep the on-disk path short.  With the full DJI stem this directory
        # pushed the satellite/match filenames beyond Win32's common 260-char
        # limit; cv2.imwrite then silently saved only the shortest UAV filename.
        # The full frame name remains available in summary["per_frame"].
        frame_out_dir = out_dir / "multiframe_3d_utm" / f"frame_{local_idx:02d}"
        if save_visualizations:
            frame_out_dir.mkdir(parents=True, exist_ok=True)
        match_started = time.perf_counter()
        raw0, raw1, raw_conf = MINIMA_match(
            uav_input,
            sat_input,
            matcher,
            str(frame_out_dir),
            "raw_matches.jpg",
            need_ransac=False,
            show_matches=False,
        )
        summary["timing"]["minima_matching_sec"] = float(
            summary["timing"]["minima_matching_sec"]
        ) + float(time.perf_counter() - match_started)
        summary["timing"]["minima_call_count"] = int(
            summary["timing"]["minima_call_count"]
        ) + 1
        p0 = np.asarray(raw0, dtype=np.float64).reshape(-1, 2)
        p1_rotated = np.asarray(raw1, dtype=np.float64).reshape(-1, 2)
        p1 = (
            p1_rotated @ rotation_inverse[:, :2].T + rotation_inverse[:, 2]
            if len(p1_rotated) else p1_rotated.copy()
        )
        confidence = np.asarray(raw_conf, dtype=np.float64).reshape(-1)
        finite = (
            np.isfinite(p0).all(axis=1) & np.isfinite(p1).all(axis=1)
            & np.isfinite(p1_rotated).all(axis=1)
            & np.isfinite(confidence) & (confidence >= float(MINIMA_MIN_CONF))
        )
        finite &= (
            (p0[:, 0] >= 0.0) & (p0[:, 0] < source_w)
            & (p0[:, 1] >= 0.0) & (p0[:, 1] < source_h)
            & (p1_rotated[:, 0] >= 0.0) & (p1_rotated[:, 0] < sat_input.shape[1])
            & (p1_rotated[:, 1] >= 0.0) & (p1_rotated[:, 1] < sat_input.shape[0])
            & (p1[:, 0] >= 0.0) & (p1[:, 0] < sat_north_input.shape[1])
            & (p1[:, 1] >= 0.0) & (p1[:, 1] < sat_north_input.shape[0])
        )
        p0, p1, p1_rotated, confidence = (
            p0[finite], p1[finite], p1_rotated[finite], confidence[finite]
        )
        balanced = _dual_grid_balanced_indices(
            p0, p1, confidence, (source_h, source_w), sat_north_input.shape[:2]
        )
        p0, p1, p1_rotated, confidence = (
            p0[balanced], p1[balanced], p1_rotated[balanced], confidence[balanced]
        )
        if save_visualizations:
            cv2.imwrite(str(frame_out_dir / "uav_match_input.jpg"), uav_input)
            cv2.imwrite(str(frame_out_dir / "satellite_match_input.jpg"), sat_input)
            save_matches(
                uav_input,
                sat_input,
                p0,
                p1_rotated,
                frame_out_dir / "direct_balanced_matches.jpg",
            )

        if len(p0) == 0:
            frame_record.update({
                "reason": "no_balanced_matches_or_pointmap_points",
                "raw_matches": int(len(raw0)),
                "balanced_matches": int(len(p0)),
            })
            summary["per_frame"].append(frame_record)
            continue
        mapped_px = _source_pixels_to_vggt(p0, source_w, source_h)
        if local_idx in raycast_index_maps:
            mapped_point_ids, lookup_distance = query_multiframe_raycast(
                raycast_index_maps[local_idx],
                raycast_depth_maps[local_idx],
                raycast_projected_xy[local_idx],
                raycast_projected_depth[local_idx],
                mapped_px,
                float(MULTIFRAME_POINT_LOOKUP_RADIUS_PX),
            )
        else:
            frame_point_ids = np.flatnonzero(
                (point_frame_ids == int(local_idx)) & (point_xs >= 0) & (point_ys >= 0)
            )
            if len(frame_point_ids) == 0:
                frame_record.update({
                    "reason": "no_pointmap_points_for_frame",
                    "raw_matches": int(len(raw0)),
                    "balanced_matches": int(len(p0)),
                })
                summary["per_frame"].append(frame_record)
                continue
            lookup_px = np.column_stack([point_xs[frame_point_ids], point_ys[frame_point_ids]])
            tree = cKDTree(lookup_px.astype(np.float64))
            lookup_distance, lookup_index = tree.query(mapped_px, k=1)
            mapped_point_ids = frame_point_ids[np.asarray(lookup_index, dtype=np.int64)]
        valid_lookup = (
            np.isfinite(lookup_distance)
            & (lookup_distance <= float(MULTIFRAME_POINT_LOOKUP_RADIUS_PX))
            & (mapped_point_ids >= 0)
        )
        valid_ids = np.flatnonzero(valid_lookup)
        if len(valid_ids):
            valid_lookup[valid_ids] &= np.isfinite(
                geometry.point_xy[mapped_point_ids[valid_ids]]
            ).all(axis=1)
        if not np.any(valid_lookup):
            frame_record.update({
                "reason": "no_vggt_points_within_lookup_radius",
                "raw_matches": int(len(raw0)),
                "balanced_matches": int(len(p0)),
            })
            summary["per_frame"].append(frame_record)
            continue
        mapped_point_ids = mapped_point_ids[valid_lookup]
        p0_valid = p0[valid_lookup]
        p1_valid = p1[valid_lookup]
        p1_rotated_valid = p1_rotated[valid_lookup]
        match_conf = confidence[valid_lookup]
        if ENABLE_LY_DIRECT_ANCHOR_PIPELINE:
            # LY ranks and refines SWG using matcher confidence only.  VGGT
            # confidence controls the reconstructed surface, not match weight.
            combined_conf = match_conf
        else:
            point_conf = np.maximum(point_confidence[mapped_point_ids], 1e-6)
            point_conf /= max(float(np.median(point_conf)), 1e-6)
            combined_conf = match_conf * np.clip(point_conf, 0.25, 4.0)
        src_parts.append(np.asarray(geometry.point_xy[mapped_point_ids], dtype=np.float64))
        dst_parts.append(pixels_to_utm(p1_valid, sat_origin_e, sat_origin_n, sat_gsd))
        conf_parts.append(np.asarray(combined_conf, dtype=np.float64))
        frame_parts.append(np.full(len(mapped_point_ids), int(local_idx), dtype=np.int32))
        uav_grid_parts.append(_grid_ids_for_points(p0_valid, (source_h, source_w)))
        sat_grid_parts.append(_grid_ids_for_points(p1_valid, sat_north_input.shape[:2]))
        if save_visualizations:
            visualization_parts.append({
                "out_dir": frame_out_dir,
                "uav_input": uav_input,
                "satellite_input": sat_input,
                "uav_points": p0_valid,
                "satellite_points": p1_rotated_valid,
                "count": int(len(mapped_point_ids)),
            })
        frame_record.update({
            "status": "ok",
            "reason": "",
            "raw_matches": int(len(raw0)),
            "balanced_matches": int(len(p0)),
            "mapped_correspondences": int(len(mapped_point_ids)),
            "lookup_distance_median_px": float(np.median(lookup_distance[valid_lookup])),
            "crop_center_utm": crop_center.tolist(),
            "crop_center_source": crop_center_source,
            "ground_range_m": float(ground_range) if np.isfinite(ground_range) else None,
            "satellite_rotation_deg": float(rotation_deg),
            "satellite_crop_strategy": str(crop_bounds.get("crop_strategy", "")),
            "satellite_tile_size_px": int(MULTIFRAME_SATELLITE_TILE_SIZE_PX),
            "satellite_rotation_context_px": int(rotation_context_px),
            "satellite_rotation_inverse": rotation_inverse.tolist(),
            "satellite_crop_inside_map": bool(inside),
            "satellite_crop_bounds_utm": crop_bounds,
        })
        if save_visualizations:
            save_matches(
                uav_input,
                sat_input,
                p0_valid,
                p1_rotated_valid,
                frame_out_dir / "pointmap_mapped_matches.jpg",
            )
        summary["per_frame"].append(frame_record)

    summary["raw_matches"] = int(sum(
        int(record.get("raw_matches", 0)) for record in summary["per_frame"]
    ))
    summary["valid_matches"] = int(sum(
        int(record.get("mapped_correspondences", 0)) for record in summary["per_frame"]
    ))
    if not src_parts:
        summary["reason"] = "no_mapped_correspondences"
        return None, summary
    src = np.concatenate(src_parts, axis=0)
    dst = np.concatenate(dst_parts, axis=0)
    confidence = np.concatenate(conf_parts, axis=0)
    frame_ids = np.concatenate(frame_parts, axis=0)
    uav_grid_ids = np.concatenate(uav_grid_parts, axis=0)
    sat_grid_ids = np.concatenate(sat_grid_parts, axis=0)
    summary["candidate_count"] = int(len(src))
    summary["mapped_frame_count"] = int(np.unique(frame_ids).size)
    summary["candidate_uav_unique_grids"] = int(np.unique(uav_grid_ids).size)
    summary["candidate_sat_unique_grids"] = int(np.unique(sat_grid_ids).size)
    if len(src) < int(MULTIFRAME_MIN_CORRESPONDENCES):
        summary["reason"] = "too_few_correspondences"
        return None, summary

    ransac_started = time.perf_counter()
    if ENABLE_LY_DIRECT_ANCHOR_PIPELINE:
        candidate, inliers, ransac_stats = similarity_ransac_anchored_like_ly(
            src,
            dst,
            confidence,
            uav_grid_ids,
            sat_grid_ids,
            geometry.camera_xy[min(len(geometry.camera_xy) - 1, len(image_paths) // 2)],
            geometry.camera_xy[0],
            camera_utm_prior[0],
        )
    else:
        candidate, inliers, ransac_stats = similarity_ransac(
            src,
            dst,
            confidence,
            float(MULTIFRAME_RANSAC_THRESHOLD_M),
            int(MULTIFRAME_MIN_INLIERS),
        )
    summary["timing"]["similarity_ransac_sec"] = float(
        time.perf_counter() - ransac_started
    )
    summary.update(ransac_stats)
    if save_visualizations and len(inliers) == len(src):
        offset = 0
        inliers = np.asarray(inliers, dtype=bool)
        for visual in visualization_parts:
            count = int(visual["count"])
            frame_inliers = inliers[offset:offset + count]
            offset += count
            if np.any(frame_inliers):
                save_matches(
                    visual["uav_input"],
                    visual["satellite_input"],
                    np.asarray(visual["uav_points"])[frame_inliers],
                    np.asarray(visual["satellite_points"])[frame_inliers],
                    Path(visual["out_dir"]) / "ransac_inlier_matches.jpg",
                )
    if candidate is None:
        summary["reason"] = str(ransac_stats.get("reason", "similarity_failed"))
        return None, summary
    inlier_frames = np.unique(frame_ids[inliers])
    summary["inlier_frame_count"] = int(len(inlier_frames))
    summary["inlier_local_indices"] = [int(value) for value in inlier_frames]
    reasons: list[str] = []
    if float(summary.get("inlier_ratio", 0.0)) < float(MULTIFRAME_MIN_INLIER_RATIO):
        reasons.append("low_inlier_ratio")
    if int(summary.get("inlier_count", 0)) < int(MULTIFRAME_MIN_INLIERS):
        reasons.append("too_few_inliers")
    if (
        MULTIFRAME_REQUIRE_ALL_SELECTED_INLIER_FRAMES
        and len(inlier_frames) < len(selected_local)
    ):
        reasons.append("too_few_inlier_frames")
    if float(summary.get("rmse", float("inf"))) > float(MULTIFRAME_MAX_RMSE_M):
        reasons.append("high_rmse")
    visual_gate_pass = bool(not reasons)
    position_gate_distance_m = float("nan")
    position_gate_decision = "disabled"
    if ENABLE_LY_DIRECT_ANCHOR_PIPELINE and int(window_idx) > 0:
        gate_local_idx = min(
            len(geometry.camera_xy) - 1,
            max(0, int(VGGT_WINDOW_OVERLAP) - 1),
        )
        visual_overlap_position = apply_sim2(
            candidate, geometry.camera_xy[gate_local_idx:gate_local_idx + 1]
        )[0]
        position_gate_distance_m = float(
            np.linalg.norm(visual_overlap_position - camera_utm_prior[gate_local_idx])
        )
        sat_unique_grids = int(summary.get("candidate_sat_unique_grids", 0))
        if position_gate_distance_m <= float(MULTIFRAME_GATE_STRONG_DISTANCE_M):
            position_gate_decision = "strong_accept"
        elif (
            position_gate_distance_m <= float(MULTIFRAME_GATE_WEAK_DISTANCE_M)
            and int(summary.get("inlier_count", 0)) >= int(MULTIFRAME_GATE_WEAK_MIN_INLIERS)
            and float(summary.get("rmse", float("inf"))) <= float(MULTIFRAME_GATE_WEAK_MAX_RMSE_M)
            and sat_unique_grids >= int(MULTIFRAME_GATE_WEAK_MIN_SAT_GRIDS)
        ):
            position_gate_decision = "weak_accept"
        elif (
            visual_gate_pass
            and position_gate_distance_m <= float(MULTIFRAME_GATE_OVERRIDE_MAX_DISTANCE_M)
            and int(summary.get("inlier_count", 0)) >= 80
            and float(summary.get("rmse", float("inf"))) <= 10.0
            and sat_unique_grids >= int(MULTIFRAME_GATE_OVERRIDE_MIN_SAT_GRIDS)
            and abs(wrap_deg(float(yaw_offset_deg))) <= 15.0
        ):
            position_gate_decision = "override_visual_strong"
        else:
            position_gate_decision = "reject"
            reasons.append("ly_overlap_position_gate")
    elif ENABLE_LY_DIRECT_ANCHOR_PIPELINE:
        position_gate_decision = "window0_skip"
    residual = compose_sim2(candidate, invert_sim2(prior))
    residual_scale, residual_yaw = sim2_scale_yaw(residual)
    absolute_scale, absolute_yaw = sim2_scale_yaw(candidate)
    summary.update({
        "accepted": bool(not reasons),
        "reason": ";".join(reasons),
        "absolute_scale_m_per_local": float(absolute_scale),
        "absolute_yaw_deg": float(absolute_yaw),
        "residual_scale": float(residual_scale),
        "residual_yaw_deg": float(residual_yaw),
        "prior_scale_m_per_local": float(prior_scale),
        "quality_score": _candidate_quality_score({**summary, "accepted": not reasons}, multiframe=True),
        "ly_overlap_position_gate_distance_m": (
            float(position_gate_distance_m) if np.isfinite(position_gate_distance_m) else None
        ),
        "ly_overlap_position_gate_decision": position_gate_decision,
        "visual_gate_pass": bool(visual_gate_pass),
        # Keep the valid geometric hypothesis even when a branch-local gate
        # rejects it, so an independent BEV candidate can verify it later.
        "raw_candidate_matrix": candidate.tolist(),
    })
    return (candidate if not reasons else None), summary


def estimate_multiframe_3d_utm_anchor(
    legacy: Any,
    matcher: Any,
    prediction: Any,
    geometry: GroundGeometry,
    window_idx: int,
    image_paths: list[Path],
    frame_names: list[str],
    prior: np.ndarray,
    camera_utm_prior: np.ndarray,
    camera_yaw_prior: np.ndarray,
    predicted_ypr: list[dict[str, float]],
    frame_metadata: list[dict[str, float]],
    height_scale_m_per_local: float,
    ref_map_full: np.ndarray,
    region_config: dict[str, Any],
    out_dir: Path,
    save_visualizations: bool,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """LY ordered yaw attempts around the propagated compass heading."""
    offsets = (
        MULTIFRAME_YAW_OFFSETS_DEG
        if ENABLE_LY_DIRECT_ANCHOR_PIPELINE else (0.0,)
    )
    attempt_log: list[dict[str, Any]] = []
    selected_result: np.ndarray | None = None
    selected_stats: dict[str, Any] | None = None
    for attempt_idx, yaw_offset in enumerate(offsets):
        attempt_started = time.perf_counter()
        attempt_dir = (
            out_dir / f"ly_yaw_attempt_{attempt_idx:02d}_{float(yaw_offset):+06.1f}deg"
            if ENABLE_LY_DIRECT_ANCHOR_PIPELINE else out_dir
        )
        result, stats = _estimate_multiframe_3d_utm_anchor_attempt(
            legacy=legacy,
            matcher=matcher,
            prediction=prediction,
            geometry=geometry,
            window_idx=window_idx,
            image_paths=image_paths,
            frame_names=frame_names,
            prior=prior,
            camera_utm_prior=camera_utm_prior,
            camera_yaw_prior=camera_yaw_prior,
            predicted_ypr=predicted_ypr,
            frame_metadata=frame_metadata,
            height_scale_m_per_local=height_scale_m_per_local,
            ref_map_full=ref_map_full,
            region_config=region_config,
            out_dir=attempt_dir,
            save_visualizations=save_visualizations,
            yaw_offset_deg=float(yaw_offset),
        )
        attempt_runtime_sec = float(time.perf_counter() - attempt_started)
        attempt_timing = stats.get("timing", {})
        attempt_log.append({
            "attempt_idx": int(attempt_idx),
            "yaw_offset_deg": float(yaw_offset),
            "visual_gate_pass": bool(stats.get("visual_gate_pass", False)),
            "accepted": bool(stats.get("accepted", False)),
            "reason": str(stats.get("reason", "")),
            "inlier_count": int(stats.get("inlier_count", 0)),
            "inlier_ratio": float(stats.get("inlier_ratio", 0.0)),
            "rmse_m": stats.get("rmse"),
            "runtime_sec": attempt_runtime_sec,
            "raycast_surface_sec": float(attempt_timing.get("raycast_surface_sec", 0.0)),
            "minima_matching_sec": float(attempt_timing.get("minima_matching_sec", 0.0)),
            "similarity_ransac_sec": float(attempt_timing.get("similarity_ransac_sec", 0.0)),
            "minima_call_count": int(attempt_timing.get("minima_call_count", 0)),
        })
        selected_result, selected_stats = result, stats
        if bool(stats.get("visual_gate_pass", False)):
            break
    if selected_stats is None:
        return None, {"accepted": False, "reason": "no_yaw_attempt_executed"}
    chosen_offset = float(selected_stats.get("yaw_offset_deg", 0.0))
    if (
        ENABLE_LY_DIRECT_ANCHOR_PIPELINE
        and abs(wrap_deg(chosen_offset)) > float(MULTIFRAME_MAX_ACCEPTED_YAW_OFFSET_DEG)
    ):
        selected_result = None
        selected_stats["accepted"] = False
        selected_stats["reason"] = "large_yaw_offset_fallback"
    selected_stats["yaw_attempts"] = attempt_log
    selected_stats["chosen_yaw_offset_deg"] = float(chosen_offset)
    selected_stats["all_yaw_attempt_timing"] = {
        "attempt_count": int(len(attempt_log)),
        "runtime_sec": float(sum(item["runtime_sec"] for item in attempt_log)),
        "raycast_surface_sec": float(sum(item["raycast_surface_sec"] for item in attempt_log)),
        "minima_matching_sec": float(sum(item["minima_matching_sec"] for item in attempt_log)),
        "similarity_ransac_sec": float(sum(item["similarity_ransac_sec"] for item in attempt_log)),
        "minima_call_count": int(sum(item["minima_call_count"] for item in attempt_log)),
    }
    return selected_result, selected_stats


def fuse_bev_and_multiframe_candidates(
    prior: np.ndarray,
    pivot_local_xy: np.ndarray,
    bev_residual: np.ndarray | None,
    bev_stats: dict[str, Any],
    multiframe_candidate: np.ndarray | None,
    multiframe_stats: dict[str, Any],
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Fuse independent candidates, returning one residual to apply exactly once."""
    bev_scale_only = bool(bev_stats.get("scale_observation_only", False))
    bev_candidate = (
        compose_sim2(bev_residual, prior)
        if bev_residual is not None and not bev_scale_only else None
    )
    raw_bev_candidate: np.ndarray | None = None
    raw_bev_residual = bev_stats.get("raw_residual_sim2")
    if raw_bev_residual is not None:
        try:
            raw_bev_candidate = compose_sim2(
                np.asarray(raw_bev_residual, dtype=np.float64).reshape(2, 3),
                prior,
            )
        except (TypeError, ValueError):
            raw_bev_candidate = None
    raw_multiframe_candidate: np.ndarray | None = None
    raw_multiframe = multiframe_stats.get("raw_candidate_matrix")
    if raw_multiframe is not None:
        try:
            raw_multiframe_candidate = np.asarray(
                raw_multiframe, dtype=np.float64
            ).reshape(2, 3)
        except (TypeError, ValueError):
            raw_multiframe_candidate = None

    rescue_consensus: dict[str, Any] = {
        "enabled": bool(ENABLE_BEV_RESCUE_MODE),
        "activated": False,
        "raw_bev_candidate_available": bool(raw_bev_candidate is not None),
        "raw_multiframe_candidate_available": bool(raw_multiframe_candidate is not None),
    }
    if (
        ENABLE_BEV_RESCUE_MODE
        and raw_bev_candidate is not None
        and raw_multiframe_candidate is not None
        and (bev_candidate is None or multiframe_candidate is None)
    ):
        pivot = np.asarray(pivot_local_xy, dtype=np.float64).reshape(1, 2)
        raw_bev_position = apply_sim2(raw_bev_candidate, pivot)[0]
        raw_multi_position = apply_sim2(raw_multiframe_candidate, pivot)[0]
        raw_bev_scale, raw_bev_yaw = sim2_scale_yaw(raw_bev_candidate)
        raw_multi_scale, raw_multi_yaw = sim2_scale_yaw(raw_multiframe_candidate)
        raw_position_difference = float(
            np.linalg.norm(raw_bev_position - raw_multi_position)
        )
        raw_yaw_difference = abs(wrap_deg(raw_bev_yaw - raw_multi_yaw))
        raw_scale_log_difference = abs(math.log(
            max(raw_bev_scale, 1e-12) / max(raw_multi_scale, 1e-12)
        ))
        raw_agreement = bool(
            raw_position_difference <= float(BEV_RESCUE_AGREEMENT_POSITION_M)
            and raw_yaw_difference <= float(BEV_RESCUE_AGREEMENT_YAW_DEG)
            and raw_scale_log_difference <= float(BEV_RESCUE_AGREEMENT_SCALE_LOG)
        )
        rescue_consensus.update({
            "agreement": raw_agreement,
            "position_difference_m": raw_position_difference,
            "yaw_difference_deg": raw_yaw_difference,
            "scale_log_difference": raw_scale_log_difference,
        })
        if raw_agreement:
            bev_candidate = raw_bev_candidate
            multiframe_candidate = raw_multiframe_candidate
            rescue_consensus["activated"] = True

    bev_score = _candidate_quality_score(bev_stats, multiframe=False) if bev_candidate is not None else 0.0
    multi_score = (
        _candidate_quality_score(multiframe_stats, multiframe=True)
        if multiframe_candidate is not None else 0.0
    )
    fusion: dict[str, Any] = {
        "enabled": bool(ENABLE_DUAL_ANCHOR_FUSION),
        "bev_enabled": bool(ENABLE_BEV_ANCHOR),
        "multiframe_enabled": bool(ENABLE_MULTIFRAME_3D_UTM_ANCHOR),
        "bev_candidate_available": bool(bev_candidate is not None),
        "multiframe_candidate_available": bool(multiframe_candidate is not None),
        "bev_quality_score": float(bev_score),
        "multiframe_quality_score": float(multi_score),
        "bev": bev_stats,
        "multiframe": multiframe_stats,
        "bev_rescue_consensus": rescue_consensus,
    }

    representative: dict[str, Any]
    candidate: np.ndarray | None
    if bev_candidate is not None and multiframe_candidate is not None:
        pivot = np.asarray(pivot_local_xy, dtype=np.float64).reshape(1, 2)
        bev_position = apply_sim2(bev_candidate, pivot)[0]
        multi_position = apply_sim2(multiframe_candidate, pivot)[0]
        bev_scale, bev_yaw = sim2_scale_yaw(bev_candidate)
        multi_scale, multi_yaw = sim2_scale_yaw(multiframe_candidate)
        position_difference = float(np.linalg.norm(bev_position - multi_position))
        yaw_difference = abs(wrap_deg(bev_yaw - multi_yaw))
        scale_log_difference = abs(math.log(max(bev_scale, 1e-12) / max(multi_scale, 1e-12)))
        agreement = bool(
            position_difference <= float(DUAL_ANCHOR_AGREEMENT_POSITION_M)
            and yaw_difference <= float(DUAL_ANCHOR_AGREEMENT_YAW_DEG)
            and scale_log_difference <= float(DUAL_ANCHOR_AGREEMENT_SCALE_LOG)
        )
        fusion.update({
            "position_difference_m": position_difference,
            "yaw_difference_deg": yaw_difference,
            "scale_log_difference": scale_log_difference,
            "agreement": agreement,
        })
        if ENABLE_DUAL_ANCHOR_FUSION and agreement:
            weights = np.asarray([max(bev_score, 1e-6), max(multi_score, 1e-6)], dtype=np.float64)
            weights /= float(weights.sum())
            pivot_position = weights[0] * bev_position + weights[1] * multi_position
            fused_log_scale = weights[0] * math.log(bev_scale) + weights[1] * math.log(multi_scale)
            fused_yaw = circular_weighted_mean([bev_yaw, multi_yaw], weights.tolist())
            candidate = sim2_from_pivot(
                pivot_local_xy,
                pivot_position,
                math.exp(fused_log_scale),
                fused_yaw,
            )
            representative = multiframe_stats if multi_score >= bev_score else bev_stats
            fusion.update({
                "decision": (
                    "bev_rescue_consensus_weighted_fusion"
                    if rescue_consensus["activated"]
                    else "consensus_weighted_fusion"
                ),
                "bev_weight": float(weights[0]),
                "multiframe_weight": float(weights[1]),
            })
        else:
            rescue_conflict_prefers_multiframe = bool(
                ENABLE_BEV_RESCUE_MODE
                and not ENABLE_BEV_ANCHOR
                and bev_stats.get("rescue_triggered", False)
            )
            choose_multiframe = bool(
                rescue_conflict_prefers_multiframe
                or multi_score
                >= float(DUAL_ANCHOR_CONFLICT_MULTIFRAME_SCORE_RATIO)
                * max(bev_score, 1e-6)
            )
            candidate = multiframe_candidate if choose_multiframe else bev_candidate
            representative = multiframe_stats if choose_multiframe else bev_stats
            if rescue_conflict_prefers_multiframe:
                fusion["decision"] = "conflict_prefer_multiframe_during_bev_rescue"
            else:
                fusion["decision"] = (
                    "conflict_selected_multiframe"
                    if choose_multiframe
                    else "conflict_selected_bev"
                )
    elif multiframe_candidate is not None:
        candidate = multiframe_candidate
        representative = multiframe_stats
        fusion.update({"decision": "multiframe_only", "agreement": None})
    elif bev_candidate is not None:
        temporal_confirmation_required = bool(
            ENABLE_BEV_RESCUE_TEMPORAL_CONFIRMATION
            and ENABLE_BEV_RESCUE_MODE
            and not ENABLE_BEV_ANCHOR
            and bev_stats.get("rescue_triggered", False)
        )
        temporal_confirmation_passed = bool(
            bev_stats.get("bev_rescue_temporal_confirmed", False)
        )
        bev_rescue_waiting = bool(
            ENABLE_BEV_RESCUE_MODE
            and not ENABLE_BEV_ANCHOR
            and bev_stats.get("rescue_triggered", False)
            and (
                (
                    temporal_confirmation_required
                    and not temporal_confirmation_passed
                )
                or (
                    not temporal_confirmation_required
                    and not bev_stats.get("bev_rescue_lost_mode", False)
                )
            )
        )
        if bev_rescue_waiting:
            failed = dict(bev_stats)
            fusion["decision"] = (
                "bev_rescue_waiting_for_temporal_confirmation"
                if temporal_confirmation_required
                else "bev_rescue_waiting_for_lost_or_consensus"
            )
            failed.update({
                "accepted": False,
                "reason": fusion["decision"],
                "match_method": "dual_bev_multiframe_pending",
                "scale_observation_only": False,
                "dual_anchor_fusion": fusion,
            })
            return None, failed
        candidate = bev_candidate
        representative = bev_stats
        fusion.update({
            "decision": (
                "bev_rescue_temporally_confirmed_relocalization"
                if temporal_confirmation_passed
                else "bev_rescue_lost_relocalization"
                if bev_stats.get("bev_rescue_lost_mode", False)
                else "bev_only"
            ),
            "agreement": None,
        })
    elif bev_residual is not None and bev_scale_only:
        # Preserve the existing scale-filter-only observation when neither branch
        # has a full pose candidate.
        preserved = dict(bev_stats)
        preserved["dual_anchor_fusion"] = fusion
        preserved["match_method"] = "bev_scale_observation_only"
        fusion["decision"] = "bev_scale_observation_only"
        return bev_residual, preserved
    else:
        failed = dict(bev_stats)
        failed.update({
            "accepted": False,
            "reason": "bev_and_multiframe_failed",
            "match_method": "dual_bev_multiframe_failed",
            "scale_observation_only": False,
            "dual_anchor_fusion": fusion,
        })
        fusion["decision"] = "no_candidate"
        return None, failed

    residual = compose_sim2(candidate, invert_sim2(prior))
    residual_scale, residual_yaw = sim2_scale_yaw(residual)
    output = dict(representative)
    output.update({
        "accepted": True,
        "reason": "",
        "match_method": "dual_bev_multiframe",
        "scale_observation_only": False,
        "scale": float(residual_scale),
        "theta_deg": float(residual_yaw),
        "dual_anchor_fusion": fusion,
        "dual_anchor_decision": fusion.get("decision"),
    })
    return residual, output


def metric_scale_multiplier_for_dataset(dataset_name: str) -> float:
    """Return the configured once-per-sequence metric scale correction."""
    return float(SEQUENCE_METRIC_SCALE_MAP.get(str(dataset_name), SEQUENCE_METRIC_SCALE_MULTIPLIER))


def sim2_from_first_gt(
    geometry: GroundGeometry,
    gt_e: float,
    gt_n: float,
    gt_yaw: float,
    gt_height: float,
    metric_scale_multiplier: float = SEQUENCE_METRIC_SCALE_MULTIPLIER,
) -> tuple[np.ndarray, dict[str, float]]:
    local_height = abs(float(geometry.camera_height[0]))
    if local_height < 1e-6:
        local_height = float(np.median(np.abs(geometry.camera_height)))
    if local_height < 1e-6:
        raise ValueError("Cannot recover VGGT scale from first-frame height")
    height_only_scale = float(gt_height) / local_height
    scale = height_only_scale * float(metric_scale_multiplier)
    forward = geometry.camera_forward_xy[0]
    if float(np.linalg.norm(forward)) < 1e-8 and len(geometry.camera_xy) > 1:
        forward = geometry.camera_xy[1] - geometry.camera_xy[0]
    local_angle = math.atan2(float(forward[1]), float(forward[0]))
    global_forward = np.array([math.sin(math.radians(gt_yaw)), math.cos(math.radians(gt_yaw))])
    global_angle = math.atan2(float(global_forward[1]), float(global_forward[0]))
    theta = global_angle - local_angle
    rotation = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    matrix = np.zeros((2, 3), dtype=np.float64)
    matrix[:, :2] = scale * rotation
    matrix[:, 2] = np.array([gt_e, gt_n]) - matrix[:, :2] @ geometry.camera_xy[0]
    return matrix, {
        "scale_m_per_local": float(scale),
        "height_only_scale_m_per_local": float(height_only_scale),
        "sequence_metric_scale_multiplier": float(metric_scale_multiplier),
        "theta_deg": wrap_deg(math.degrees(theta)),
        "first_camera_height_local": float(local_height),
    }


def prior_from_shared_last_pose(
    geometry: GroundGeometry,
    frame_indices: list[int],
    previous: WindowState,
    scale_m_per_local: float,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    if not frame_indices or not previous.frame_indices:
        return None, {"reason": "empty_window_at_direct_stitch"}
    current_shared_idx = int(frame_indices[0])
    previous_shared_idx = int(previous.frame_indices[-1])
    if current_shared_idx != previous_shared_idx:
        return None, {
            "reason": "direct_stitch_boundary_frame_mismatch",
            "current_first_frame": current_shared_idx,
            "previous_last_frame": previous_shared_idx,
        }
    target_position = np.asarray(previous.camera_utm[-1], dtype=np.float64)
    target_yaw_deg = float(previous.camera_yaw[-1])
    local_forward = np.asarray(geometry.camera_forward_xy[0], dtype=np.float64)
    if float(np.linalg.norm(local_forward)) < 1e-8:
        return None, {
            "reason": "direct_stitch_first_frame_forward_is_degenerate",
            "shared_frame": current_shared_idx,
        }
    local_angle = math.atan2(float(local_forward[1]), float(local_forward[0]))
    target_forward = np.array([
        math.sin(math.radians(target_yaw_deg)),
        math.cos(math.radians(target_yaw_deg)),
    ], dtype=np.float64)
    target_angle = math.atan2(float(target_forward[1]), float(target_forward[0]))
    theta = target_angle - local_angle
    rotation = np.array([
        [math.cos(theta), -math.sin(theta)],
        [math.sin(theta), math.cos(theta)],
    ], dtype=np.float64)
    matrix = np.zeros((2, 3), dtype=np.float64)
    matrix[:, :2] = float(scale_m_per_local) * rotation
    matrix[:, 2] = target_position - matrix[:, :2] @ geometry.camera_xy[0]
    return matrix, {
        "source": "previous_last_pose_direct_stitch",
        "accepted": True,
        "shared_frame": current_shared_idx,
        "scale_m_per_local": float(scale_m_per_local),
        "theta_deg": wrap_deg(math.degrees(theta)),
        "target_position_utm": target_position.tolist(),
        "target_yaw_deg": target_yaw_deg,
        "position_residual_m": 0.0,
        "yaw_residual_deg": 0.0,
    }


def prior_from_overlap(
    geometry: GroundGeometry,
    frame_indices: list[int],
    previous: WindowState,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    previous_index = {int(idx): i for i, idx in enumerate(previous.frame_indices)}
    src, dst, shared = [], [], []
    for local_idx, global_idx in enumerate(frame_indices):
        if int(global_idx) not in previous_index:
            continue
        src.append(geometry.camera_xy[local_idx])
        dst.append(previous.camera_utm[previous_index[int(global_idx)]])
        shared.append(int(global_idx))
    if len(src) < 2:
        return None, {"reason": "too_few_overlap_frames", "overlap_frames": shared}
    matrix = fit_similarity(np.asarray(src), np.asarray(dst))
    if matrix is None:
        return None, {"reason": "overlap_similarity_failed", "overlap_frames": shared}
    residual = np.linalg.norm(apply_sim2(matrix, np.asarray(src)) - np.asarray(dst), axis=1)
    rmse = float(np.sqrt(np.mean(residual ** 2)))
    scale, yaw = sim2_scale_yaw(matrix)
    return matrix, {
        "overlap_frames": shared,
        "overlap_count": int(len(shared)),
        "rmse_m": rmse,
        "scale_m_per_local": scale,
        "theta_deg": yaw,
        "accepted": bool(np.isfinite(rmse) and rmse <= OVERLAP_MAX_RMSE_M),
    }


def prior_from_ly_accepted_anchor_map(
    geometry: GroundGeometry,
    frame_indices: list[int],
    accepted_anchor_by_frame: dict[int, np.ndarray],
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """LY first-write-wins overlap fit using only accepted-window anchors."""
    src: list[np.ndarray] = []
    dst: list[np.ndarray] = []
    shared: list[int] = []
    for local_idx, global_idx in enumerate(frame_indices):
        anchor = accepted_anchor_by_frame.get(int(global_idx))
        if anchor is None:
            continue
        local_xy = np.asarray(geometry.camera_xy[local_idx], dtype=np.float64)
        anchor_xy = np.asarray(anchor, dtype=np.float64).reshape(2)
        if not (np.isfinite(local_xy).all() and np.isfinite(anchor_xy).all()):
            continue
        src.append(local_xy)
        dst.append(anchor_xy)
        shared.append(int(global_idx))
    if len(src) < 2:
        return None, {
            "reason": "too_few_accepted_overlap_anchors",
            "overlap_frames": shared,
            "overlap_count": int(len(shared)),
            "accepted": False,
        }
    matrix = fit_similarity(np.asarray(src), np.asarray(dst))
    if matrix is None:
        return None, {
            "reason": "accepted_overlap_similarity_failed",
            "overlap_frames": shared,
            "overlap_count": int(len(shared)),
            "accepted": False,
        }
    residual = np.linalg.norm(apply_sim2(matrix, np.asarray(src)) - np.asarray(dst), axis=1)
    rmse = float(np.sqrt(np.mean(residual ** 2)))
    scale, yaw = sim2_scale_yaw(matrix)
    return matrix, {
        "source": "ly_first_write_accepted_anchor_map",
        "overlap_frames": shared,
        "overlap_count": int(len(shared)),
        "rmse_m": rmse,
        "scale_m_per_local": float(scale),
        "theta_deg": float(yaw),
        "accepted": bool(np.isfinite(rmse)),
    }


def interpolate_orthophoto_for_matching(
    img_bgr: np.ndarray,
    mask_img: np.ndarray,
    inpaint_radius: int = 3,
    blur_sigma: float = 0.75,
    blend_alpha: float = 0.55,
) -> np.ndarray:
    """Densify the orthophoto inside its valid footprint without using its border."""
    if img_bgr is None or mask_img is None:
        return img_bgr
    mask_bool = np.asarray(mask_img) > 127
    if not np.any(mask_bool):
        return img_bgr
    out = np.asarray(img_bgr).copy()
    gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY) if out.ndim == 3 else out.copy()
    valid_gray = gray[mask_bool]
    fill_value = int(np.median(valid_gray)) if valid_gray.size > 0 else 0
    work = out.copy()
    work[~mask_bool] = fill_value
    dark_holes = (gray <= 2) & mask_bool
    if np.any(dark_holes):
        work = cv2.inpaint(
            work,
            dark_holes.astype(np.uint8) * 255,
            int(inpaint_radius),
            cv2.INPAINT_TELEA,
        )
    height, width = work.shape[:2]
    upsampled = cv2.resize(
        work, (width * 2, height * 2), interpolation=cv2.INTER_LANCZOS4
    )
    interpolated = cv2.resize(
        upsampled, (width, height), interpolation=cv2.INTER_AREA
    )
    if blur_sigma is not None and blur_sigma > 0:
        smooth = cv2.GaussianBlur(
            interpolated, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma
        )
    else:
        smooth = interpolated
    blended = cv2.addWeighted(work, 1.0 - blend_alpha, smooth, blend_alpha, 0)
    out[mask_bool] = blended[mask_bool]
    out[~mask_bool] = 0
    return out


def postprocess_orthophoto_for_matching(
    img_bgr: np.ndarray,
    mask_img: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Port of the morphology, inpaint and interpolation path in generate_orthophoto."""
    mask_raw = (np.asarray(mask_img) > 0).astype(np.uint8) * 255
    if img_bgr is None or not np.any(mask_raw > 0):
        return img_bgr, mask_raw, {"applied": False, "reason": "empty_input_or_mask"}
    image = np.asarray(img_bgr).copy()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    valid = mask_raw > 0
    valid_gray = gray[valid]
    if valid_gray.size > 0:
        p_min, p_max = np.percentile(valid_gray, [1, 99])
        if p_max > p_min:
            gray_norm = np.clip(
                (gray.astype(np.float32) - p_min) / (p_max - p_min) * 255.0,
                0,
                255,
            ).astype(np.uint8)
            image = cv2.merge([gray_norm, gray_norm, gray_norm])
            image[~valid] = 0
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask_dilated = cv2.dilate(mask_raw, kernel_dilate, iterations=1)
    mask_final = cv2.morphologyEx(mask_dilated, cv2.MORPH_CLOSE, kernel_close)
    hole_mask = cv2.bitwise_and(mask_final, cv2.bitwise_not(mask_raw))
    image_closed = cv2.bitwise_and(image, image, mask=mask_raw)
    if np.any(hole_mask > 0):
        image_closed = cv2.inpaint(
            image_closed, hole_mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA
        )
    image_closed[mask_final == 0] = 0
    image_interpolated = interpolate_orthophoto_for_matching(
        image_closed,
        mask_final,
        inpaint_radius=3,
        blur_sigma=0.75,
        blend_alpha=0.55,
    )
    return image_interpolated, mask_final, {
        "applied": True,
        "method": "mask_dilate_close_telea_lanczos_gaussian_blend",
        "dilate_kernel": [9, 9],
        "close_kernel": [15, 15],
        "telea_inpaint_radius": 5,
        "interpolation_inpaint_radius": 3,
        "blur_sigma": 0.75,
        "blend_alpha": 0.55,
        "raw_valid_pixels": int(np.count_nonzero(mask_raw)),
        "processed_valid_pixels": int(np.count_nonzero(mask_final)),
        "filled_hole_pixels": int(np.count_nonzero(hole_mask)),
    }


def rasterize_prior_bev(
    geometry: GroundGeometry,
    colors_rgb: np.ndarray,
    local_to_utm: np.ndarray,
    satellite_gsd: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    point_utm = apply_sim2(local_to_utm, geometry.point_xy)
    camera_utm = apply_sim2(local_to_utm, geometry.camera_xy)
    camera_center = np.median(camera_utm, axis=0)
    distance = np.linalg.norm(point_utm - camera_center, axis=1)
    finite = np.isfinite(point_utm).all(axis=1) & np.isfinite(geometry.point_height)
    if not BEV_USE_FULL_POINT_CLOUD:
        finite &= distance <= float(BEV_MAX_RADIUS_M)
        if int(finite.sum()) < 1000:
            finite = np.isfinite(point_utm).all(axis=1) & np.isfinite(geometry.point_height)
    pts = point_utm[finite]
    height = geometry.point_height[finite]
    colors = np.asarray(colors_rgb, dtype=np.uint8).reshape(-1, 3)[finite]
    if len(pts) == 0:
        raise ValueError("No finite VGGT points are available for BEV rasterization")
    if BEV_USE_FULL_POINT_CLOUD:
        low = np.min(pts, axis=0)
        high = np.max(pts, axis=0)
    else:
        low = np.percentile(pts, 0.5, axis=0)
        high = np.percentile(pts, 99.5, axis=0)
    margin = max(8.0, 8.0 * float(satellite_gsd))
    min_e, min_n = low - margin
    max_e, max_n = high + margin
    footprint_center = np.array([(min_e + max_e) * 0.5, (min_n + max_n) * 0.5], dtype=np.float64)
    width = max(32, int(math.ceil((max_e - min_e) / satellite_gsd)) + 1)
    height_px = max(32, int(math.ceil((max_n - min_n) / satellite_gsd)) + 1)
    spatial_cap_applied = False
    if not BEV_USE_FULL_POINT_CLOUD and max(width, height_px) > BEV_MAX_SIDE_PX:
        # For oblique imagery the ground footprint can be far ahead of the camera.
        # Keep the capped BEV around that footprint, not around the camera trajectory.
        center_e, center_n = footprint_center
        half = 0.5 * BEV_MAX_SIDE_PX * satellite_gsd
        min_e, max_e = center_e - half, center_e + half
        min_n, max_n = center_n - half, center_n + half
        width = height_px = BEV_MAX_SIDE_PX
        inside = (
            (pts[:, 0] >= min_e) & (pts[:, 0] <= max_e)
            & (pts[:, 1] >= min_n) & (pts[:, 1] <= max_n)
        )
        pts, height, colors = pts[inside], height[inside], colors[inside]
        footprint_center = np.array([center_e, center_n], dtype=np.float64)
        spatial_cap_applied = True
    col = np.floor((pts[:, 0] - min_e) / satellite_gsd).astype(np.int64)
    row = np.floor((max_n - pts[:, 1]) / satellite_gsd).astype(np.int64)
    inside = (col >= 0) & (col < width) & (row >= 0) & (row < height_px)
    col, row, height, colors = col[inside], row[inside], height[inside], colors[inside]
    flat = row * width + col
    order = np.lexsort((height, flat))
    flat_sorted = flat[order]
    keep = np.r_[flat_sorted[1:] != flat_sorted[:-1], True]
    selected = order[keep]
    image = np.zeros((height_px, width, 3), dtype=np.uint8)
    mask = np.zeros((height_px, width), dtype=np.uint8)
    image[row[selected], col[selected]] = colors[selected][:, ::-1]
    mask[row[selected], col[selected]] = 255
    image, mask, postprocess_stats = postprocess_orthophoto_for_matching(image, mask)
    prior_scale, prior_theta_deg = sim2_scale_yaw(local_to_utm)
    center_offset = footprint_center - camera_center
    return image, mask, {
        "origin_e": float(min_e),
        "origin_n": float(max_n),
        "gsd": float(satellite_gsd),
        "width": int(width),
        "height": int(height_px),
        # Kept as the crop-center compatibility key. It is intentionally the
        # visible ground footprint center, not the oblique camera position.
        "center_utm": [float(footprint_center[0]), float(footprint_center[1])],
        "footprint_center_utm": [float(footprint_center[0]), float(footprint_center[1])],
        "camera_center_utm": [float(camera_center[0]), float(camera_center[1])],
        "camera_to_footprint_center_offset_m": [float(center_offset[0]), float(center_offset[1])],
        "camera_to_footprint_center_distance_m": float(np.linalg.norm(center_offset)),
        "bounds_utm": {
            "min_e": float(min_e),
            "max_e": float(max_e),
            "min_n": float(min_n),
            "max_n": float(max_n),
        },
        "orientation": "north_up_utm",
        "rotation_source": "propagated_local_to_utm_sim2",
        "prior_sim2_scale": float(prior_scale),
        "prior_sim2_theta_deg": float(prior_theta_deg),
        "extent_m": [float(max_e - min_e), float(max_n - min_n)],
        "point_count": int(len(selected)),
        "source_point_count": int(len(point_utm)),
        "finite_point_count": int(np.count_nonzero(finite)),
        "use_full_point_cloud": bool(BEV_USE_FULL_POINT_CLOUD),
        "radius_filter_applied": bool(not BEV_USE_FULL_POINT_CLOUD),
        "percentile_extent_filter_applied": bool(not BEV_USE_FULL_POINT_CLOUD),
        "spatial_cap_applied": bool(spatial_cap_applied),
        "orthophoto_postprocess": postprocess_stats,
    }


def pixels_to_utm(points_px: np.ndarray, origin_e: float, origin_n: float, gsd: float) -> np.ndarray:
    pts = np.asarray(points_px, dtype=np.float64).reshape(-1, 2)
    return np.column_stack([origin_e + pts[:, 0] * gsd, origin_n - pts[:, 1] * gsd])


def mask_bbox_center_xy(mask: np.ndarray | None, fallback_shape: tuple[int, ...]) -> tuple[float, float]:
    if mask is not None and np.any(mask > 127):
        x, y, w, h = cv2.boundingRect((mask > 127).astype(np.uint8))
        return float(x + w * 0.5), float(y + h * 0.5)
    h, w = fallback_shape[:2]
    return float(w * 0.5), float(h * 0.5)


def save_rgb_point_cloud_ply(path: Path, points_xyz: np.ndarray, colors_rgb: np.ndarray) -> int:
    points = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
    colors = np.asarray(colors_rgb, dtype=np.uint8).reshape(-1, 3)
    if len(points) != len(colors):
        raise ValueError(f"Point/color count mismatch: {len(points)} != {len(colors)}")
    finite = np.isfinite(points).all(axis=1)
    points = points[finite]
    colors = colors[finite]
    vertices = np.empty(
        len(points),
        dtype=[
            ("x", "<f8"), ("y", "<f8"), ("z", "<f8"),
            ("red", "u1"), ("green", "u1"), ("blue", "u1"),
        ],
    )
    vertices["x"], vertices["y"], vertices["z"] = points.T
    vertices["red"], vertices["green"], vertices["blue"] = colors.T
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(vertices)}\n"
        "property double x\nproperty double y\nproperty double z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as file:
        file.write(header)
        vertices.tofile(file)
    return int(len(vertices))


def merge_utm_point_clouds_without_alignment(
    input_paths: list[Path],
    output_path: Path,
) -> int:
    """Concatenate same-layout binary PLYs; coordinates are left untouched."""
    payloads: list[bytes] = []
    total_vertices = 0
    for path in input_paths:
        if not path.exists():
            continue
        raw = path.read_bytes()
        header_end = raw.find(b"end_header\n")
        if header_end < 0:
            raise ValueError(f"Invalid PLY header: {path}")
        header_end += len(b"end_header\n")
        header = raw[:header_end].decode("ascii")
        count_line = next((line for line in header.splitlines() if line.startswith("element vertex ")), None)
        if count_line is None:
            raise ValueError(f"PLY has no vertex count: {path}")
        total_vertices += int(count_line.split()[-1])
        payloads.append(raw[header_end:])
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {total_vertices}\n"
        "property double x\nproperty double y\nproperty double z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    ).encode("ascii")
    with open(output_path, "wb") as file:
        file.write(header)
        for payload in payloads:
            file.write(payload)
    return int(total_vertices)


def save_matches(image0: np.ndarray, image1: np.ndarray, p0: np.ndarray, p1: np.ndarray, path: Path) -> None:
    if len(p0) == 0:
        return
    count = min(len(p0), 400)
    k0 = [cv2.KeyPoint(float(x), float(y), 1) for x, y in p0[:count]]
    k1 = [cv2.KeyPoint(float(x), float(y), 1) for x, y in p1[:count]]
    matches = [cv2.DMatch(i, i, 0) for i in range(count)]
    vis = cv2.drawMatches(image0, k0, image1, k1, matches, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    cv2.imwrite(str(path), vis)


def save_crop_alignment_debug(
    satellite: np.ndarray,
    sat_origin_e: float,
    sat_origin_n: float,
    sat_gsd: float,
    bev_meta: dict[str, Any],
    path: Path,
    bev_bgr: np.ndarray | None = None,
    bev_mask: np.ndarray | None = None,
    residual_sim2: np.ndarray | None = None,
    residual_accepted: bool | None = None,
    overlay_alpha: float = SATELLITE_BEV_OVERLAY_ALPHA,
) -> dict[str, Any]:
    debug = satellite.copy()
    if debug.ndim == 2:
        debug = cv2.cvtColor(debug, cv2.COLOR_GRAY2BGR)

    h, w = debug.shape[:2]

    def to_px(e: float, n: float) -> tuple[int, int]:
        return int(round((e - sat_origin_e) / sat_gsd)), int(round((sat_origin_n - n) / sat_gsd))

    bounds = bev_meta["bounds_utm"]
    overlay_applied = False
    overlay_affine = None
    corrected_footprint_px = None
    corrected_footprint_center_px = None
    corrected_camera_px = None
    if residual_sim2 is not None and bev_bgr is not None and bev_mask is not None:
        residual_matrix = np.asarray(residual_sim2, dtype=np.float64).reshape(2, 3)
        bev_h, bev_w = bev_bgr.shape[:2]
        source_px = np.asarray(
            [[0.0, 0.0], [float(bev_w - 1), 0.0], [0.0, float(bev_h - 1)]],
            dtype=np.float32,
        )
        source_utm = pixels_to_utm(
            source_px,
            float(bev_meta["origin_e"]),
            float(bev_meta["origin_n"]),
            float(bev_meta["gsd"]),
        )
        corrected_utm = apply_sim2(residual_matrix, source_utm)
        destination_px = np.column_stack([
            (corrected_utm[:, 0] - float(sat_origin_e)) / float(sat_gsd),
            (float(sat_origin_n) - corrected_utm[:, 1]) / float(sat_gsd),
        ]).astype(np.float32)
        overlay_affine = cv2.getAffineTransform(source_px, destination_px)
        warped_bev = cv2.warpAffine(
            bev_bgr,
            overlay_affine,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        warped_mask = cv2.warpAffine(
            (np.asarray(bev_mask) > 127).astype(np.uint8) * 255,
            overlay_affine,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        valid_overlay = warped_mask > 127
        if np.any(valid_overlay):
            alpha = float(np.clip(overlay_alpha, 0.0, 1.0))
            blended = cv2.addWeighted(debug, 1.0 - alpha, warped_bev, alpha, 0.0)
            debug[valid_overlay] = blended[valid_overlay]
            overlay_applied = True
            cv2.imwrite(str(path.with_name("bev_sim2_warped_to_satellite.png")), warped_bev)
            cv2.imwrite(str(path.with_name("bev_sim2_warped_mask.png")), warped_mask)

        footprint_corners_utm = np.asarray([
            [bounds["min_e"], bounds["max_n"]],
            [bounds["max_e"], bounds["max_n"]],
            [bounds["max_e"], bounds["min_n"]],
            [bounds["min_e"], bounds["min_n"]],
        ], dtype=np.float64)
        corrected_corners_utm = apply_sim2(residual_matrix, footprint_corners_utm)
        corrected_footprint_px = np.asarray([
            to_px(float(e), float(n)) for e, n in corrected_corners_utm
        ], dtype=np.int32)
        corrected_footprint_center = apply_sim2(
            residual_matrix,
            np.asarray(bev_meta["footprint_center_utm"], dtype=np.float64).reshape(1, 2),
        )[0]
        corrected_camera = apply_sim2(
            residual_matrix,
            np.asarray(bev_meta["camera_center_utm"], dtype=np.float64).reshape(1, 2),
        )[0]
        corrected_footprint_center_px = to_px(*corrected_footprint_center)
        corrected_camera_px = to_px(*corrected_camera)

    top_left = to_px(bounds["min_e"], bounds["max_n"])
    bottom_right = to_px(bounds["max_e"], bounds["min_n"])
    cv2.rectangle(debug, top_left, bottom_right, (0, 255, 255), 3)
    if corrected_footprint_px is not None:
        corrected_color = (0, 255, 0) if residual_accepted else (0, 165, 255)
        cv2.polylines(debug, [corrected_footprint_px], True, corrected_color, 4, cv2.LINE_AA)
        cv2.drawMarker(
            debug, corrected_footprint_center_px, corrected_color,
            cv2.MARKER_CROSS, 30, 3,
        )
        cv2.drawMarker(
            debug, corrected_camera_px, corrected_color,
            cv2.MARKER_TILTED_CROSS, 30, 3,
        )
        status = "accepted" if residual_accepted else "candidate/rejected"
        cv2.putText(
            debug,
            f"matched Sim(2) BEV overlay ({status}, alpha={float(overlay_alpha):.2f})",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            corrected_color,
            2,
            cv2.LINE_AA,
        )

    footprint_px = to_px(*bev_meta["footprint_center_utm"])
    camera_px = to_px(*bev_meta["camera_center_utm"])
    pitch_prior = bev_meta.get("middle_frame_pitch_crop_prior") or {}
    pitch_center = pitch_prior.get("center_utm")
    pitch_center_px = to_px(*pitch_center) if pitch_center is not None else None
    cv2.drawMarker(debug, footprint_px, (0, 255, 255), cv2.MARKER_CROSS, 28, 3)
    cv2.drawMarker(debug, camera_px, (255, 255, 0), cv2.MARKER_TILTED_CROSS, 28, 3)
    cv2.putText(debug, "BEV footprint center", (footprint_px[0] + 10, footprint_px[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(debug, "camera center", (camera_px[0] + 10, camera_px[1] + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2, cv2.LINE_AA)
    if pitch_center_px is not None:
        cv2.drawMarker(debug, pitch_center_px, (0, 255, 0), cv2.MARKER_STAR, 32, 3)
        cv2.putText(debug, "middle-frame pitch crop center", (pitch_center_px[0] + 10, pitch_center_px[1] + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
    arrow_x = max(35, w - 55)
    cv2.arrowedLine(debug, (arrow_x, 75), (arrow_x, 25), (0, 0, 255), 3, tipLength=0.25)
    cv2.putText(debug, "N", (arrow_x - 10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.putText(debug, "north-up; prior Sim(2) already applied", (20, max(30, h - 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), debug)

    crop_min_e = float(sat_origin_e)
    crop_max_e = float(sat_origin_e + w * sat_gsd)
    crop_max_n = float(sat_origin_n)
    crop_min_n = float(sat_origin_n - h * sat_gsd)
    footprint_inside = (
        bounds["min_e"] >= crop_min_e and bounds["max_e"] <= crop_max_e
        and bounds["min_n"] >= crop_min_n and bounds["max_n"] <= crop_max_n
    )
    return {
        "satellite_crop_bounds_utm": {
            "min_e": crop_min_e,
            "max_e": crop_max_e,
            "min_n": crop_min_n,
            "max_n": crop_max_n,
        },
        "bev_footprint_inside_satellite_crop": bool(footprint_inside),
        "bev_footprint_center_px": [int(footprint_px[0]), int(footprint_px[1])],
        "camera_center_px": [int(camera_px[0]), int(camera_px[1])],
        "middle_frame_pitch_crop_center_px": (
            [int(pitch_center_px[0]), int(pitch_center_px[1])]
            if pitch_center_px is not None else None
        ),
        "matched_sim2_bev_overlay_applied": bool(overlay_applied),
        "matched_sim2_bev_overlay_alpha": float(overlay_alpha),
        "matched_sim2_candidate_accepted": (
            None if residual_accepted is None else bool(residual_accepted)
        ),
        "matched_sim2_bev_to_satellite_affine_px": (
            overlay_affine.tolist() if overlay_affine is not None else None
        ),
        "corrected_bev_footprint_px": (
            corrected_footprint_px.tolist() if corrected_footprint_px is not None else None
        ),
    }


def crop_satellite_to_bev_footprint(
    ref_map_full: np.ndarray,
    region_config: dict[str, Any],
    bounds_utm: dict[str, float],
    extra_margin_m: float = 0.0,
) -> tuple[np.ndarray, float, float, float, tuple[int, int], bool, dict[str, float]]:
    resolution = float(region_config[f"{REGION_NAME}_{REF_TYPE}_REF_resolution"])
    init_e = float(region_config[f"{REGION_NAME}_{REF_TYPE}_REF_initialX"])
    init_n = float(region_config[f"{REGION_NAME}_{REF_TYPE}_REF_initialY"])
    if not np.isfinite(SATELLITE_FOOTPRINT_EXPAND_M) or SATELLITE_FOOTPRINT_EXPAND_M < 0.0:
        raise ValueError(
            "SATELLITE_FOOTPRINT_EXPAND_M must be finite and non-negative, "
            f"got {SATELLITE_FOOTPRINT_EXPAND_M}"
        )
    margin = float(SATELLITE_FOOTPRINT_EXPAND_M) + max(0.0, float(extra_margin_m))
    min_e = float(bounds_utm["min_e"]) - margin
    max_e = float(bounds_utm["max_e"]) + margin
    min_n = float(bounds_utm["min_n"]) - margin
    max_n = float(bounds_utm["max_n"]) + margin
    map_h, map_w = ref_map_full.shape[:2]
    col1_raw = int(math.floor((min_e - init_e) / resolution))
    col2_raw = int(math.ceil((max_e - init_e) / resolution)) + 1
    row1_raw = int(math.floor((init_n - max_n) / resolution))
    row2_raw = int(math.ceil((init_n - min_n) / resolution)) + 1
    col1 = int(np.clip(col1_raw, 0, map_w))
    col2 = int(np.clip(col2_raw, 0, map_w))
    row1 = int(np.clip(row1_raw, 0, map_h))
    row2 = int(np.clip(row2_raw, 0, map_h))
    if col2 <= col1 or row2 <= row1:
        raise ValueError("BEV-footprint satellite crop is empty")
    crop = ref_map_full[row1:row2, col1:col2].copy()
    crop_origin_e = init_e + col1 * resolution
    crop_origin_n = init_n - row1 * resolution
    center_e = 0.5 * (float(bounds_utm["min_e"]) + float(bounds_utm["max_e"]))
    center_n = 0.5 * (float(bounds_utm["min_n"]) + float(bounds_utm["max_n"]))
    center_px = (
        int(round((center_e - crop_origin_e) / resolution)),
        int(round((crop_origin_n - center_n) / resolution)),
    )
    fully_inside = bool(
        col1_raw >= 0 and row1_raw >= 0 and col2_raw <= map_w and row2_raw <= map_h
    )
    crop_bounds = {
        "min_e": float(crop_origin_e),
        "max_e": float(crop_origin_e + crop.shape[1] * resolution),
        "min_n": float(crop_origin_n - crop.shape[0] * resolution),
        "max_n": float(crop_origin_n),
        "width_m": float(crop.shape[1] * resolution),
        "height_m": float(crop.shape[0] * resolution),
        "expand_each_side_m": margin,
    }
    return crop, crop_origin_e, crop_origin_n, resolution, center_px, fully_inside, crop_bounds


def match_bev_anchor(
    legacy: Any,
    matcher: Any,
    bev_bgr: np.ndarray,
    bev_mask: np.ndarray,
    bev_meta: dict[str, Any],
    ref_map_full: np.ndarray,
    region_config: dict[str, Any],
    out_dir: Path,
    satellite_crop_prior: dict[str, Any] | None = None,
    save_visualizations: bool = True,
    extra_margin_m: float = 0.0,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    from Matching_Models.MINIMA.MINIMA_match1 import MINIMA_match

    if save_visualizations:
        out_dir.mkdir(parents=True, exist_ok=True)
    bounds = bev_meta["bounds_utm"]
    center_e = 0.5 * (float(bounds["min_e"]) + float(bounds["max_e"]))
    center_n = 0.5 * (float(bounds["min_n"]) + float(bounds["max_n"]))
    center_source = "bev_orthophoto_footprint_center"
    sat, sat_origin_e, sat_origin_n, sat_gsd, center_px, inside, sat_crop_bounds = (
        crop_satellite_to_bev_footprint(
            ref_map_full, region_config, bounds, extra_margin_m=extra_margin_m
        )
    )
    bev_input = legacy.make_raw_thermal_bgr(bev_bgr, bev_mask)
    sat_input = legacy.make_satellite_thermal_gray(sat)
    if save_visualizations:
        cv2.imwrite(str(out_dir / "bev_prior.png"), bev_bgr)
        cv2.imwrite(str(out_dir / "bev_mask.png"), bev_mask)
    if save_visualizations:
        cv2.imwrite(str(out_dir / "satellite_crop.jpg"), sat)
        cv2.imwrite(str(out_dir / "bev_match_input.jpg"), bev_input)
        cv2.imwrite(str(out_dir / "satellite_match_input.jpg"), sat_input)
        crop_debug = save_crop_alignment_debug(
            sat, sat_origin_e, sat_origin_n, sat_gsd, bev_meta, out_dir / "satellite_crop_debug.jpg"
        )
        save_crop_alignment_debug(
            sat,
            sat_origin_e,
            sat_origin_n,
            sat_gsd,
            bev_meta,
            out_dir / "satellite_crop_debug_prior.jpg",
        )
    else:
        crop_debug = {}
    raw0, raw1, raw_conf = MINIMA_match(
        bev_input, sat_input, matcher, str(out_dir), "minima_raw_matches.jpg", need_ransac=False, show_matches=False
    )
    p0, p1, conf = [], [], []
    h0, w0 = bev_input.shape[:2]
    h1, w1 = sat_input.shape[:2]
    for a, b, c in zip(raw0, raw1, raw_conf):
        x0, y0 = int(round(float(a[0]))), int(round(float(a[1])))
        x1, y1 = int(round(float(b[0]))), int(round(float(b[1])))
        if float(c) < MINIMA_MIN_CONF:
            continue
        if not (0 <= x0 < w0 and 0 <= y0 < h0 and 0 <= x1 < w1 and 0 <= y1 < h1):
            continue
        if bev_mask[y0, x0] <= 127:
            continue
        p0.append(a)
        p1.append(b)
        conf.append(float(c))
    p0 = np.asarray(p0, dtype=np.float64).reshape(-1, 2)
    p1 = np.asarray(p1, dtype=np.float64).reshape(-1, 2)
    conf = np.asarray(conf, dtype=np.float64)
    if save_visualizations:
        save_matches(bev_input, sat_input, p0, p1, out_dir / "minima_filtered_matches.jpg")
    if len(p0) < MINIMA_MIN_MATCHES:
        return None, {"accepted": False, "reason": "too_few_matches", "valid_matches": int(len(p0))}
    src_utm = pixels_to_utm(p0, bev_meta["origin_e"], bev_meta["origin_n"], bev_meta["gsd"])
    dst_utm = pixels_to_utm(p1, sat_origin_e, sat_origin_n, sat_gsd)
    residual, inliers, stats = similarity_ransac(
        src_utm, dst_utm, conf, MINIMA_RANSAC_THRESHOLD_M, MINIMA_MIN_MATCHES
    )
    if save_visualizations and residual is not None:
        save_matches(bev_input, sat_input, p0[inliers], p1[inliers], out_dir / "minima_inlier_matches.jpg")
    accepted = residual is not None
    reasons = []
    scale_observation_only = False
    if not accepted:
        reasons.append(str(stats.get("reason", "similarity_failed")))
    else:
        if (
            MINIMA_INLIER_RATIO_GATE_ENABLED
            and float(stats.get("inlier_ratio", 0.0)) < MINIMA_MIN_INLIER_RATIO
        ):
            reasons.append("low_inlier_ratio")
        if float(stats.get("rmse", float("inf"))) > MINIMA_MAX_RMSE_M:
            reasons.append("high_rmse")
        scale = float(stats.get("scale", 0.0))
        normal_scale = MINIMA_RESIDUAL_SCALE_MIN <= scale <= MINIMA_RESIDUAL_SCALE_MAX
        scale_observation_range = MINIMA_SCALE_OBSERVATION_MIN <= scale <= MINIMA_SCALE_OBSERVATION_MAX
        if not normal_scale:
            if not reasons and scale_observation_range:
                scale_observation_only = True
            else:
                reasons.append("residual_scale_out_of_range")
    accepted = accepted and not reasons and not scale_observation_only
    if save_visualizations:
        crop_debug = save_crop_alignment_debug(
            sat,
            sat_origin_e,
            sat_origin_n,
            sat_gsd,
            bev_meta,
            out_dir / "satellite_crop_debug.jpg",
            bev_bgr=bev_input,
            bev_mask=bev_mask,
            residual_sim2=residual,
            residual_accepted=bool(accepted or scale_observation_only),
            overlay_alpha=SATELLITE_BEV_OVERLAY_ALPHA,
        )
    summary = {
        "accepted": bool(accepted),
        "scale_observation_only": bool(scale_observation_only),
        "scale_observation_range_min": float(MINIMA_SCALE_OBSERVATION_MIN),
        "scale_observation_range_max": float(MINIMA_SCALE_OBSERVATION_MAX),
        "reason": "scale_observation_only" if scale_observation_only else ";".join(reasons),
        "raw_matches": int(len(raw0)),
        "valid_matches": int(len(p0)),
        "satellite_crop_center_utm": [float(center_e), float(center_n)],
        "satellite_crop_center_source": center_source,
        "satellite_crop_width_m": float(sat_crop_bounds["width_m"]),
        "satellite_crop_height_m": float(sat_crop_bounds["height_m"]),
        "satellite_footprint_expand_each_side_m": float(
            sat_crop_bounds["expand_each_side_m"]
        ),
        "bev_rescue_extra_margin_m": float(max(0.0, extra_margin_m)),
        "satellite_crop_bounds_utm": sat_crop_bounds,
        "middle_frame_pitch_crop_prior": satellite_crop_prior,
        "satellite_center_inside": bool(inside),
        "satellite_projected_center_px": [int(center_px[0]), int(center_px[1])],
        "minima_inlier_ratio_gate_enabled": bool(MINIMA_INLIER_RATIO_GATE_ENABLED),
        "minima_min_inlier_ratio": float(MINIMA_MIN_INLIER_RATIO),
        "minima_max_rmse_m": float(MINIMA_MAX_RMSE_M),
        "bev_orientation": str(bev_meta.get("orientation", "unknown")),
        "prior_sim2_theta_deg": float(bev_meta.get("prior_sim2_theta_deg", float("nan"))),
        "camera_to_footprint_center_distance_m": float(
            bev_meta.get("camera_to_footprint_center_distance_m", float("nan"))
        ),
        **crop_debug,
        **stats,
    }
    if residual is not None:
        summary["raw_residual_sim2"] = residual.tolist()
    # The caller distinguishes a full pose anchor from a scale-only
    # observation using summary['scale_observation_only'].
    return residual if (accepted or scale_observation_only) else None, summary


def _template_structure_gray(img: np.ndarray, valid_mask: np.ndarray | None = None) -> np.ndarray:
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()
    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if valid_mask is not None and np.any(valid_mask > 127):
        mask = valid_mask > 127
        gray = gray.copy()
        gray[~mask] = int(np.median(gray[mask]))
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    max_val = float(mag.max())
    if max_val <= 1e-6:
        return np.zeros_like(mag, dtype=np.float32)
    return (mag / max_val).astype(np.float32)


def _rotate_template_expanded(img: np.ndarray, mask: np.ndarray, angle_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    center = (w * 0.5, h * 0.5)
    matrix = cv2.getRotationMatrix2D(center, float(angle_deg), 1.0)
    cos_v = abs(matrix[0, 0])
    sin_v = abs(matrix[0, 1])
    new_w = int(round(h * sin_v + w * cos_v))
    new_h = int(round(h * cos_v + w * sin_v))
    matrix[0, 2] += new_w * 0.5 - center[0]
    matrix[1, 2] += new_h * 0.5 - center[1]
    rotated = cv2.warpAffine(
        img,
        matrix,
        (new_w, new_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    rotated_mask = cv2.warpAffine(
        mask,
        matrix,
        (new_w, new_h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return rotated, rotated_mask, matrix


def _extract_template_peaks(score_map: np.ndarray, topk: int, nms_radius_px: int) -> list[dict[str, float]]:
    score = np.asarray(score_map, dtype=np.float32).copy()
    peaks: list[dict[str, float]] = []
    radius = max(1, int(nms_radius_px))
    for _ in range(max(1, int(topk))):
        _, max_val, _, max_loc = cv2.minMaxLoc(score)
        if not np.isfinite(max_val) or max_val <= -1e5:
            break
        x, y = int(max_loc[0]), int(max_loc[1])
        y1, y2 = max(0, y - radius), min(score.shape[0], y + radius + 1)
        x1, x2 = max(0, x - radius), min(score.shape[1], x + radius + 1)
        local = np.asarray(score_map[y1:y2, x1:x2], dtype=np.float32)
        local_mean = float(local.mean()) if local.size else float(max_val)
        work = score.copy()
        work[y1:y2, x1:x2] = -np.inf
        next_val = float(np.nanmax(work)) if np.any(np.isfinite(work)) else float(max_val)
        peaks.append({
            "x": float(x),
            "y": float(y),
            "score": float(max_val),
            "peak_margin": float(max_val - next_val),
            "peak_sharpness": float(max_val - local_mean),
        })
        score[y1:y2, x1:x2] = -np.inf
    return peaks


def _save_template_anchor_overlay(
    sat: np.ndarray,
    template: np.ndarray,
    mask: np.ndarray,
    top_left_xy: tuple[float, float],
    center_px: tuple[int, int],
    matched_center_px: tuple[int, int],
    out_path: Path,
    alpha: float = 0.55,
) -> None:
    vis = sat.copy()
    if vis.ndim == 2:
        vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
    tmpl = template
    if tmpl.ndim == 2:
        tmpl = cv2.cvtColor(tmpl, cv2.COLOR_GRAY2BGR)
    x0 = int(round(float(top_left_xy[0])))
    y0 = int(round(float(top_left_xy[1])))
    x1, y1 = max(0, x0), max(0, y0)
    x2 = min(vis.shape[1], x0 + tmpl.shape[1])
    y2 = min(vis.shape[0], y0 + tmpl.shape[0])
    if x2 > x1 and y2 > y1:
        sx1 = x1 - x0
        sy1 = y1 - y0
        sx2 = sx1 + (x2 - x1)
        sy2 = sy1 + (y2 - y1)
        mask_crop = (mask[sy1:sy2, sx1:sx2] > 127).astype(np.float32)
        mask_crop = cv2.GaussianBlur(mask_crop, (0, 0), sigmaX=1.2)
        a = (mask_crop * float(alpha))[..., None]
        roi = vis[y1:y2, x1:x2].astype(np.float32)
        blend = roi * (1.0 - a) + tmpl[sy1:sy2, sx1:sx2].astype(np.float32) * a
        vis[y1:y2, x1:x2] = np.clip(blend, 0, 255).astype(np.uint8)
    cv2.drawMarker(vis, center_px, (0, 140, 255), cv2.MARKER_CROSS, 42, 4, cv2.LINE_AA)
    cv2.putText(vis, "crop center", (center_px[0] + 10, center_px[1] + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 140, 255), 2, cv2.LINE_AA)
    cv2.drawMarker(vis, matched_center_px, (255, 255, 0), cv2.MARKER_STAR, 42, 4, cv2.LINE_AA)
    cv2.putText(vis, "template matched center", (matched_center_px[0] + 10, matched_center_px[1] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 0), 2, cv2.LINE_AA)
    cv2.imwrite(str(out_path), vis)


def cleanup_template_anchor_outputs(
    out_dir: Path,
    save_visualizations: bool,
) -> list[str]:
    if save_visualizations:
        return []
    keep_names = {
        "template_optimizer_bev.png",
        "template_optimizer_bev_mask.png",
        "template_optimizer_bev_meta.json",
        "satellite_crop.jpg",
        "match_result_overlay.jpg",
        "match_result.json",
        "refined_candidates.json",
        "window_result.json",
        "pointcloud_local.ply",
        "pointcloud_utm.ply",
        "window_gt_vggt_attitude.csv",
        "window_vggt_intrinsics.csv",
    }
    removable_suffixes = {".jpg", ".jpeg", ".png", ".npy", ".npz"}
    removed: list[str] = []
    for path in out_dir.iterdir():
        if not path.is_file() or path.name in keep_names:
            continue
        if path.suffix.lower() not in removable_suffixes:
            continue
        try:
            path.unlink()
            removed.append(path.name)
        except OSError:
            pass
    return removed


def match_bev_anchor_template(
    legacy: Any,
    bev_bgr: np.ndarray,
    bev_mask: np.ndarray,
    bev_meta: dict[str, Any],
    ref_map_full: np.ndarray,
    region_config: dict[str, Any],
    out_dir: Path,
    satellite_crop_prior: dict[str, Any] | None = None,
    template_module: Any | None = None,
    dinov2_model: Any | None = None,
    device: torch.device | None = None,
    save_visualizations: bool = True,
    extra_margin_m: float = 0.0,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if template_module is None:
        template_module = load_module_from_path(
            "template_match_optimizer_peakshape_runtime",
            template_match_optimizer_path(),
        )
    bounds = bev_meta["bounds_utm"]
    center_e = 0.5 * (float(bounds["min_e"]) + float(bounds["max_e"]))
    center_n = 0.5 * (float(bounds["min_n"]) + float(bounds["max_n"]))
    src_center_px = mask_bbox_center_xy(bev_mask, bev_bgr.shape)
    src_center_utm = pixels_to_utm(
        np.asarray([src_center_px], dtype=np.float64),
        float(bev_meta["origin_e"]),
        float(bev_meta["origin_n"]),
        float(bev_meta["gsd"]),
    )[0]

    template_ortho_path = out_dir / "template_optimizer_bev.png"
    template_mask_path = out_dir / "template_optimizer_bev_mask.png"
    cv2.imwrite(str(template_ortho_path), bev_bgr)
    cv2.imwrite(str(template_mask_path), bev_mask)
    with open(out_dir / "template_optimizer_bev_meta.json", "w", encoding="utf-8") as file:
        json.dump({
            "gsd_m": float(bev_meta["gsd"]),
            "orientation": str(bev_meta.get("orientation", "north_up_utm")),
            "origin_e": float(bev_meta["origin_e"]),
            "origin_n": float(bev_meta["origin_n"]),
        }, file, indent=2, ensure_ascii=False)
    cv2.imwrite(str(out_dir / "bev_prior.png"), bev_bgr)
    cv2.imwrite(str(out_dir / "bev_mask.png"), bev_mask)

    sat_gsd = float(region_config[f"{REGION_NAME}_{REF_TYPE}_REF_resolution"])
    # The rasterized BEV template is already north-up in UTM coordinates.
    yaw_prior = 0.0
    sat, sat_origin_e, sat_origin_n, sat_gsd, center_px, inside, sat_crop_bounds = (
        crop_satellite_to_bev_footprint(
            ref_map_full,
            region_config,
            bounds,
            extra_margin_m=extra_margin_m,
        )
    )
    # Same crop as the MINIMA branch. The template optimizer receives the
    # already-cropped satellite patch; search_margin_m is kept only for its
    # internal radius bookkeeping and result metadata.
    search_margin_m = max(
        float(sat_crop_bounds["width_m"]),
        float(sat_crop_bounds["height_m"]),
        32.0 * sat_gsd,
    )
    args = SimpleNamespace(
        yaml="config.yaml",
        dataset_root="",
        metadata_root="",
        metadata_json="",
        split="",
        modality="Thermal",
        place="",
        image_index=0,
        single_image=True,
        test_interval=0,
        uav_path="",
        run_dir="",
        ortho_path=str(template_ortho_path),
        global_pose_json="",
        csv_path="",
        output_dir=str(out_dir),
        _output_dir_timestamped=True,
        region=REGION_NAME,
        ref_type=REF_TYPE,
        center_utm_x=float(center_e),
        center_utm_y=float(center_n),
        yaw_deg=float(yaw_prior),
        no_yaw_prior=False,
        noise_yaw=0.0,
        crop_center_offset_range_m=0.0,
        seed=GLOBAL_RANDOM_SEED,
        project_tail_center=False,
        search_margin_m=float(search_margin_m),
        dino_repo="DINOv2",
        dino_model="dinov2_vitb14",
        dino_downsample_factor=1.0,
        dino_chunk_size=1008,
        dino_chunk_overlap_ratio=0.3,
        pca_dim=8,
        sr_pca_sample_stride=1,
        ref_preprocess="satellite_thermal_gray",
        template_preprocess="raw_thermal",
        save_preprocess_debug=bool(save_visualizations),
        rotate_feature_kernel=True,
        yaw_min=float(TEMPLATE_YAW_MIN_DEG),
        yaw_max=float(TEMPLATE_YAW_MAX_DEG),
        yaw_step=float(TEMPLATE_YAW_STEP_DEG),
        fine_yaw_radius=3.0,
        fine_yaw_step=0.75,
        fine_search_radius_m=float(max(120.0, search_margin_m)),
        fine_refine=True,
        ncc_mode="same",
        ncc_min_overlap_ratio=0.25,
        topk_per_yaw=int(TEMPLATE_TOPK_PER_YAW),
        coarse_topm=20,
        nms_radius_m=float(TEMPLATE_NMS_RADIUS_M),
        reliability_margin_weight=0.2,
        peak_shape_rerank=True,
        peak_shape_window_radius_m=80.0,
        peak_shape_delta=0.03,
        peak_shape_area_weight=0.05,
        peak_shape_anisotropy_weight=0.03,
        peak_shape_curvature_weight=0.10,
        peak_shape_contrast_weight=0.0,
        overlay_alpha=float(SATELLITE_BEV_OVERLAY_ALPHA),
        show_visuals=True,
        pose_meta=None,
        region_config=region_config,
        ref_map_full=ref_map_full,
        sat_gsd=sat_gsd,
        satellite_crop_override=sat,
        satellite_crop_origin_utm=[float(sat_origin_e), float(sat_origin_n)],
        satellite_crop_gsd=float(sat_gsd),
        satellite_crop_center_px=[int(center_px[0]), int(center_px[1])],
        device_obj=device,
        dinov2_model=dinov2_model,
        selected_uav_path=str(template_ortho_path),
        selected_csv_path="",
        selected_split="",
        selected_modality="BEV",
        selected_place="VGGT_WINDOW",
        run_timestamp="",
    )
    try:
        tm_result = template_module.run_match(args)
    except Exception as exc:
        removed_debug_files = cleanup_template_anchor_outputs(
            out_dir, save_visualizations
        )
        summary = {
            "accepted": False,
            "reason": f"template_optimizer_exception:{exc}",
            "match_method": "template_optimizer_peakshape",
            "satellite_crop_center_utm": [float(center_e), float(center_n)],
            "middle_frame_pitch_crop_prior": satellite_crop_prior,
            "template_debug_cleanup": {
                "full_debug_outputs": bool(save_visualizations),
                "removed_files": removed_debug_files,
            },
        }
        return None, summary
    removed_debug_files = cleanup_template_anchor_outputs(
        out_dir, save_visualizations
    )

    matched_center = tm_result.get("matched_pointcloud_center_utm")
    if matched_center is None:
        matched_center = tm_result.get("center_utm")
    if matched_center is None:
        summary = {
            "accepted": False,
            "reason": "template_optimizer_no_matched_center",
            "match_method": "template_optimizer_peakshape",
            "template_optimizer_result": tm_result,
            "satellite_crop_center_utm": [float(center_e), float(center_n)],
            "middle_frame_pitch_crop_prior": satellite_crop_prior,
            "template_debug_cleanup": {
                "full_debug_outputs": bool(save_visualizations),
                "removed_files": removed_debug_files,
            },
        }
        return None, summary

    matched_center_e = float(matched_center[0])
    matched_center_n = float(matched_center[1])
    template_yaw_correction_deg = float(tm_result.get("yaw_correction_deg", 0.0))
    image_yaw_offset_deg = float(
        tm_result.get(
            "best_image_rotation_offset_deg",
            tm_result.get("best_yaw_offset_deg", -template_yaw_correction_deg),
        )
    )
    # The template matcher reports image/yaw correction in UAV yaw convention.
    # The EN-plane Sim(2) matrix uses the opposite positive rotation convention
    # for `yaw_from_forward()`, so only the template branch converts the sign here.
    sim2_theta_deg = -template_yaw_correction_deg
    theta = math.radians(sim2_theta_deg)
    rotation = np.array(
        [[math.cos(theta), -math.sin(theta)],
         [math.sin(theta), math.cos(theta)]],
        dtype=np.float64,
    )
    src_center = np.asarray(src_center_utm, dtype=np.float64)
    dst_center = np.array([matched_center_e, matched_center_n], dtype=np.float64)
    residual = np.zeros((2, 3), dtype=np.float64)
    residual[:, :2] = rotation
    residual[:, 2] = dst_center - rotation @ src_center

    crop_debug = {}
    sat_path = out_dir / "satellite_crop.jpg"
    sat = cv2.imread(str(sat_path)) if save_visualizations else None
    if sat is not None:
        sat_origin = tm_result.get("crop_origin_utm")
        if sat_origin is not None:
            crop_debug = save_crop_alignment_debug(
                sat,
                float(sat_origin[0]),
                float(sat_origin[1]),
                sat_gsd,
                bev_meta,
                out_dir / "satellite_crop_debug.jpg",
                bev_bgr=bev_bgr,
                bev_mask=bev_mask,
                residual_sim2=residual,
                residual_accepted=True,
                overlay_alpha=SATELLITE_BEV_OVERLAY_ALPHA,
            )

    main_score = float(tm_result.get("main_score", tm_result.get("dino_score", float("nan"))))
    accepted = bool(np.isfinite(main_score) and main_score >= float(TEMPLATE_MIN_NCC_SCORE))
    summary = {
        "accepted": bool(accepted),
        "reason": "" if accepted else "template_score_too_low",
        "match_method": "template_optimizer_peakshape",
        "raw_matches": int(tm_result.get("multi_hypothesis", {}).get("num_coarse_candidates_total", 0)),
        "valid_matches": int(tm_result.get("multi_hypothesis", {}).get("num_refined_candidates", 0)),
        "inlier_count": int(max(1, round(300.0 * max(0.0, main_score if np.isfinite(main_score) else 0.0)))),
        "inlier_ratio": 1.0,
        "rmse": 1.0,
        "scale": 1.0,
        "theta_deg": float(sim2_theta_deg),
        "template_yaw_correction_deg": float(template_yaw_correction_deg),
        "image_yaw_offset_deg": float(image_yaw_offset_deg),
        "yaw_offset_deg": float(tm_result.get("best_yaw_offset_deg", image_yaw_offset_deg)),
        "ncc_score": main_score,
        "peak_margin": float(tm_result.get("multi_hypothesis", {}).get("best_peak_margin", 0.0)),
        "peak_sharpness": float(tm_result.get("multi_hypothesis", {}).get("best_peak_sharpness", 0.0)),
        "matched_center_utm": [float(matched_center_e), float(matched_center_n)],
        "source_center_utm": [float(src_center[0]), float(src_center[1])],
        "template_top_left_px": tm_result.get("top_left_px"),
        "satellite_crop_center_utm": [float(center_e), float(center_n)],
        "satellite_crop_center_source": "bev_orthophoto_footprint_center",
        "satellite_crop_width_m": float(tm_result.get("satellite_crop_width_m", sat_crop_bounds["width_m"])),
        "satellite_crop_height_m": float(tm_result.get("satellite_crop_height_m", sat_crop_bounds["height_m"])),
        "satellite_footprint_expand_each_side_m": float(
            sat_crop_bounds.get(
                "expand_each_side_m",
                float(SATELLITE_FOOTPRINT_EXPAND_M) + max(0.0, float(extra_margin_m)),
            )
        ),
        "bev_rescue_extra_margin_m": float(max(0.0, extra_margin_m)),
        "satellite_template_square_side_m": float(search_margin_m),
        "satellite_template_size_policy": "same_as_minima_bev_footprint_crop",
        "satellite_crop_bounds_utm": sat_crop_bounds,
        "middle_frame_pitch_crop_prior": satellite_crop_prior,
        "satellite_center_inside": bool(inside),
        "satellite_projected_center_px": [int(center_px[0]), int(center_px[1])],
        "bev_orientation": str(bev_meta.get("orientation", "unknown")),
        "prior_sim2_theta_deg": float(bev_meta.get("prior_sim2_theta_deg", float("nan"))),
        "camera_to_footprint_center_distance_m": float(
            bev_meta.get("camera_to_footprint_center_distance_m", float("nan"))
        ),
        "template_optimizer_result": tm_result,
        "template_debug_cleanup": {
            "full_debug_outputs": bool(save_visualizations),
            "removed_files": removed_debug_files,
        },
        "raw_residual_sim2": residual.tolist(),
        **crop_debug,
    }
    return residual if accepted else None, summary


def yaw_from_forward(matrix: np.ndarray, forward_xy: np.ndarray) -> np.ndarray:
    linear = np.asarray(matrix, dtype=np.float64)[:, :2]
    out = []
    for vector in np.asarray(forward_xy, dtype=np.float64):
        global_vector = linear @ vector
        if float(np.linalg.norm(global_vector)) < 1e-10:
            out.append(float("nan"))
        else:
            out.append(wrap_deg(math.degrees(math.atan2(global_vector[0], global_vector[1]))))
    return np.asarray(out, dtype=np.float64)


def make_bev_rescue_snapshot(
    window_idx: int,
    frame_indices: list[int],
    geometry: GroundGeometry,
    prior: np.ndarray,
    bev_residual: np.ndarray,
) -> dict[str, Any]:
    """Represent one BEV hypothesis on its actual global frame indices."""
    candidate = compose_sim2(
        np.asarray(bev_residual, dtype=np.float64).reshape(2, 3),
        np.asarray(prior, dtype=np.float64).reshape(2, 3),
    )
    positions = apply_sim2(candidate, geometry.camera_xy)
    yaws = yaw_from_forward(candidate, geometry.camera_forward_xy)
    residual_scale, residual_yaw = sim2_scale_yaw(bev_residual)
    return {
        "window_idx": int(window_idx),
        "positions_by_frame": {
            int(global_idx): np.asarray(positions[local_idx], dtype=np.float64).copy()
            for local_idx, global_idx in enumerate(frame_indices)
        },
        "yaws_by_frame": {
            int(global_idx): float(yaws[local_idx])
            for local_idx, global_idx in enumerate(frame_indices)
        },
        "residual_scale": float(residual_scale),
        "residual_yaw_deg": float(residual_yaw),
    }


def compare_bev_rescue_snapshots(
    pending: dict[str, Any],
    current: dict[str, Any],
) -> dict[str, Any]:
    """Validate two moving-window BEV hypotheses on their shared frames."""
    pending_positions = pending.get("positions_by_frame", {})
    current_positions = current.get("positions_by_frame", {})
    shared = sorted(set(pending_positions).intersection(current_positions))
    result: dict[str, Any] = {
        "previous_window_idx": int(pending.get("window_idx", -1)),
        "current_window_idx": int(current.get("window_idx", -1)),
        "window_age": int(
            int(current.get("window_idx", -1)) - int(pending.get("window_idx", -1))
        ),
        "overlap_frame_count": int(len(shared)),
        "required_overlap_frame_count": int(BEV_RESCUE_CONFIRM_MIN_OVERLAP_FRAMES),
        "confirmed": False,
    }
    if len(shared) < int(BEV_RESCUE_CONFIRM_MIN_OVERLAP_FRAMES):
        result["reason"] = "insufficient_overlap_frames"
        return result

    position_errors = np.asarray(
        [
            np.linalg.norm(
                np.asarray(pending_positions[index], dtype=np.float64)
                - np.asarray(current_positions[index], dtype=np.float64)
            )
            for index in shared
        ],
        dtype=np.float64,
    )
    pending_yaws = pending.get("yaws_by_frame", {})
    current_yaws = current.get("yaws_by_frame", {})
    yaw_errors = np.asarray(
        [
            abs(wrap_deg(float(pending_yaws[index]) - float(current_yaws[index])))
            for index in shared
            if index in pending_yaws
            and index in current_yaws
            and np.isfinite(float(pending_yaws[index]))
            and np.isfinite(float(current_yaws[index]))
        ],
        dtype=np.float64,
    )
    position_median = float(np.median(position_errors))
    position_p95 = float(np.percentile(position_errors, 95.0))
    yaw_median = float(np.median(yaw_errors)) if len(yaw_errors) else float("inf")
    scale_log_difference = abs(math.log(
        max(float(current.get("residual_scale", 0.0)), 1e-12)
        / max(float(pending.get("residual_scale", 0.0)), 1e-12)
    ))
    confirmed = bool(
        position_median <= float(BEV_RESCUE_CONFIRM_POSITION_M)
        and yaw_median <= float(BEV_RESCUE_CONFIRM_YAW_DEG)
        and scale_log_difference <= float(BEV_RESCUE_CONFIRM_SCALE_LOG)
    )
    result.update({
        "confirmed": confirmed,
        "reason": "confirmed" if confirmed else "cross_window_disagreement",
        "position_median_difference_m": position_median,
        "position_p95_difference_m": position_p95,
        "yaw_median_difference_deg": yaw_median,
        "scale_log_difference": float(scale_log_difference),
        "position_threshold_m": float(BEV_RESCUE_CONFIRM_POSITION_M),
        "yaw_threshold_deg": float(BEV_RESCUE_CONFIRM_YAW_DEG),
        "scale_log_threshold": float(BEV_RESCUE_CONFIRM_SCALE_LOG),
    })
    return result


def interpolate_sim2_per_frame(
    start_matrix: np.ndarray,
    end_matrix: np.ndarray,
    frame_count: int,
    hold_frame_count: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep overlap frames fixed, then ramp a valid Sim(2) correction to the window end."""
    if frame_count <= 0:
        raise ValueError(f"frame_count must be positive, got {frame_count}")
    hold = int(np.clip(int(hold_frame_count), 1, int(frame_count)))
    alpha = np.zeros(int(frame_count), dtype=np.float64)
    ramp_count = int(frame_count) - hold
    if ramp_count > 0:
        # Exactly ``hold`` frames stay fixed.  The first new frame must already
        # receive a non-zero correction; otherwise every window silently adds
        # one extra uncorrected frame at its boundary.
        alpha[hold:] = np.linspace(
            1.0 / float(ramp_count), 1.0, ramp_count, dtype=np.float64
        )
    matrices = (
        (1.0 - alpha)[:, None, None] * np.asarray(start_matrix, dtype=np.float64)[None, :, :]
        + alpha[:, None, None] * np.asarray(end_matrix, dtype=np.float64)[None, :, :]
    )
    return matrices, alpha


def apply_framewise_sim2(matrices: np.ndarray, points_xy: np.ndarray) -> np.ndarray:
    matrices = np.asarray(matrices, dtype=np.float64)
    points = np.asarray(points_xy, dtype=np.float64)
    if matrices.ndim != 3 or matrices.shape[1:] != (2, 3):
        raise ValueError(f"Expected [N,2,3] Sim(2) matrices, got {matrices.shape}")
    if len(matrices) != len(points):
        raise ValueError("Framewise Sim(2) matrix and point counts must match")
    return np.einsum("nij,nj->ni", matrices[:, :, :2], points) + matrices[:, :, 2]


def yaw_from_forward_framewise(matrices: np.ndarray, forward_xy: np.ndarray) -> np.ndarray:
    matrices = np.asarray(matrices, dtype=np.float64)
    forward = np.asarray(forward_xy, dtype=np.float64)
    if len(matrices) != len(forward):
        raise ValueError("Framewise Sim(2) matrix and forward-vector counts must match")
    global_forward = np.einsum("nij,nj->ni", matrices[:, :, :2], forward)
    norms = np.linalg.norm(global_forward, axis=1)
    yaw = np.full(len(global_forward), np.nan, dtype=np.float64)
    valid = norms >= 1e-10
    yaw[valid] = np.degrees(np.arctan2(global_forward[valid, 0], global_forward[valid, 1]))
    return np.asarray([wrap_deg(value) if np.isfinite(value) else value for value in yaw], dtype=np.float64)


def camera_to_body_rotation_opencv() -> np.ndarray:
    # Body axes: X=forward (image top), Y=right, Z=down.
    return np.array([
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


def body_to_gt_ypr(R_body_to_enu: np.ndarray) -> dict[str, float]:
    enu_to_ned = np.array([
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
    ], dtype=np.float64)
    R_body_to_ned = enu_to_ned @ np.asarray(R_body_to_enu, dtype=np.float64)
    yaw_deg, pitch_deg, roll_deg = SciRotation.from_matrix(R_body_to_ned).as_euler("ZYX", degrees=True)
    raw_pitch = wrap_deg(-float(pitch_deg))
    dji_like_pitch = wrap_deg(-(90.0 - abs(raw_pitch)))
    return {
        "yaw_deg": wrap_deg(float(yaw_deg)),
        "pitch_deg": float(dji_like_pitch),
        "roll_deg": wrap_deg(float(roll_deg)),
    }


def vggt_window_ypr(
    extrinsics: np.ndarray,
    geometry: GroundGeometry,
    local_to_utm: np.ndarray,
) -> list[dict[str, float]]:
    extrinsics_array = np.asarray(extrinsics, dtype=np.float64)
    matrices = np.asarray(local_to_utm, dtype=np.float64)
    if matrices.ndim == 2:
        matrices = np.repeat(matrices[None, :, :], len(extrinsics_array), axis=0)
    if matrices.shape != (len(extrinsics_array), 2, 3):
        raise ValueError(
            "Expected one [2,3] Sim(2) matrix or one per frame, "
            f"got {matrices.shape} for {len(extrinsics_array)} frames"
        )
    ground_basis_rows = np.vstack([geometry.basis_x, geometry.basis_y])
    camera_to_body = camera_to_body_rotation_opencv()
    output: list[dict[str, float]] = []
    for extrinsic, matrix in zip(extrinsics_array, matrices):
        scale, _ = sim2_scale_yaw(matrix)
        if not np.isfinite(scale) or scale <= 1e-12:
            raise ValueError(f"Invalid Sim(2) scale for attitude conversion: {scale}")
        rotation_2d = np.asarray(matrix[:, :2], dtype=np.float64) / float(scale)
        world_to_enu = np.vstack([
            rotation_2d @ ground_basis_rows,
            np.asarray(geometry.up, dtype=np.float64),
        ])
        camera_to_world = extrinsic[:3, :3].T
        camera_to_enu = world_to_enu @ camera_to_world
        body_to_enu = camera_to_enu @ camera_to_body
        output.append(body_to_gt_ypr(body_to_enu))
    return output


def build_middle_frame_pitch_crop_prior(
    geometry: GroundGeometry,
    height_scale_m_per_local: float,
    camera_utm: np.ndarray,
    predicted_ypr: list[dict[str, float]],
    frame_names: list[str],
) -> dict[str, Any]:
    middle_idx = len(frame_names) // 2
    ypr = predicted_ypr[middle_idx]
    yaw_deg = float(ypr["yaw_deg"])
    pitch_deg = float(ypr["pitch_deg"])
    height_m = (
        abs(float(geometry.camera_height[middle_idx]))
        * float(height_scale_m_per_local)
    )
    down_deg = abs(pitch_deg)
    valid = bool(
        np.isfinite(yaw_deg)
        and np.isfinite(down_deg)
        and np.isfinite(height_m)
        and 0.1 < down_deg < 89.9
        and height_m > 0.0
    )
    camera_center = np.asarray(camera_utm[middle_idx], dtype=np.float64)
    if valid:
        ground_range_m = height_m / max(math.tan(math.radians(down_deg)), 1e-12)
        ground_range_m = min(float(ground_range_m), float(SATELLITE_MAX_PITCH_GROUND_RANGE_M))
        yaw_rad = math.radians(yaw_deg)
        ground_center = camera_center + np.array([
            math.sin(yaw_rad) * ground_range_m,
            math.cos(yaw_rad) * ground_range_m,
        ], dtype=np.float64)
        source = "middle_frame_vggt_position_yaw_pitch_ground_intersection"
    else:
        ground_range_m = float("nan")
        ground_center = camera_center.copy()
        source = "invalid_middle_frame_pitch_camera_position_fallback"
    return {
        "valid": bool(valid),
        "source": source,
        "middle_local_idx": int(middle_idx),
        "frame": str(frame_names[middle_idx]),
        "camera_utm": camera_center.tolist(),
        "center_utm": ground_center.tolist(),
        "pred_yaw_deg": float(yaw_deg),
        "pred_pitch_deg": float(pitch_deg),
        "pred_roll_deg": float(ypr["roll_deg"]),
        "height_m": float(height_m),
        "height_scale_m_per_local": float(height_scale_m_per_local),
        "height_scale_source": "first_window_height_scale_reused_for_all_windows",
        "ground_range_m": float(ground_range_m) if np.isfinite(ground_range_m) else None,
        "ground_range_cap_m": float(SATELLITE_MAX_PITCH_GROUND_RANGE_M),
    }


def save_window_attitude_csv(
    path: Path,
    gt_df: pd.DataFrame,
    global_indices: list[int],
    frame_names: list[str],
    predicted_ypr: list[dict[str, float]],
    predicted_height_m: np.ndarray,
) -> int:
    gt_by_stem = {
        Path(str(row["filename"])).stem: row
        for _, row in gt_df.iterrows()
        if "filename" in row and pd.notna(row["filename"])
    }
    rows = []
    for local_idx, (global_idx, frame_name, pred, pred_height) in enumerate(
        zip(global_indices, frame_names, predicted_ypr, predicted_height_m)
    ):
        gt_row = gt_by_stem.get(Path(frame_name).stem)
        if gt_row is None and 0 <= int(global_idx) < len(gt_df):
            gt_row = gt_df.iloc[int(global_idx)]
        rows.append({
            "frame": str(frame_name),
            "gt_yaw_deg": float(gt_row["yaw"]) if gt_row is not None else float("nan"),
            "gt_pitch_deg": float(gt_row["pitch"]) if gt_row is not None else float("nan"),
            "gt_roll_deg": float(gt_row["roll"]) if gt_row is not None else float("nan"),
            "gt_rel_height_m": float(gt_row["rel_height"]) if gt_row is not None else float("nan"),
            "gt_abs_height_m": float(gt_row["abs_height"]) if gt_row is not None else float("nan"),
            "vggt_yaw_deg": float(pred["yaw_deg"]),
            "vggt_pitch_deg": float(pred["pitch_deg"]),
            "vggt_roll_deg": float(pred["roll_deg"]),
            "vggt_height_m": float(pred_height),
        })
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    return int(len(rows))


def _vggt_pad_preprocess_affine(
    source_width: int,
    source_height: int,
    target_size: int,
) -> tuple[float, float, int, int, int, int]:
    """Return source->VGGT-pad scaling and padding for the helper's pad mode."""
    if source_width >= source_height:
        resized_width = int(target_size)
        resized_height = int(round(source_height * (resized_width / source_width) / 14) * 14)
    else:
        resized_height = int(target_size)
        resized_width = int(round(source_width * (resized_height / source_height) / 14) * 14)
    pad_left = (int(target_size) - resized_width) // 2
    pad_top = (int(target_size) - resized_height) // 2
    return (
        float(resized_width) / float(source_width),
        float(resized_height) / float(source_height),
        int(pad_left),
        int(pad_top),
        int(resized_width),
        int(resized_height),
    )


def save_window_vggt_intrinsics_csv(
    path: Path,
    image_paths: list[Path],
    frame_names: list[str],
    intrinsics: np.ndarray,
    input_images_hw: tuple[int, int],
    target_size: int,
) -> int:
    """Save VGGT's predicted K in model and original-image pixel coordinates.

    VGGT predicts focal lengths from each frame's FoV and assumes the principal
    point is the centre of its padded model input.  The *_source_px fields undo
    the exact resize/pad transform used by ``load_vggt_images_and_masks``;
    they remain VGGT estimates, not a physical camera calibration.
    """
    matrices = np.asarray(intrinsics, dtype=np.float64)
    if matrices.ndim != 3 or matrices.shape[1:] != (3, 3):
        raise ValueError(f"Unexpected VGGT intrinsics shape: {matrices.shape}")
    if len(matrices) != len(frame_names) or len(image_paths) != len(frame_names):
        raise ValueError("VGGT intrinsics, paths, and frame names must have equal length")
    input_height, input_width = (int(input_images_hw[0]), int(input_images_hw[1]))
    rows: list[dict[str, Any]] = []
    for image_path, frame_name, matrix in zip(image_paths, frame_names, matrices):
        source = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        if source is None:
            source_height = source_width = 0
        else:
            source_height, source_width = (int(source.shape[0]), int(source.shape[1]))
        row: dict[str, Any] = {
            "frame": str(frame_name),
            "source_width_px": int(source_width),
            "source_height_px": int(source_height),
            "vggt_input_width_px": int(input_width),
            "vggt_input_height_px": int(input_height),
            "vggt_fx_input_px": float(matrix[0, 0]),
            "vggt_fy_input_px": float(matrix[1, 1]),
            "vggt_cx_input_px": float(matrix[0, 2]),
            "vggt_cy_input_px": float(matrix[1, 2]),
            "preprocess": "aspect_ratio_resize_to_multiple_of_14_then_center_pad",
        }
        if source_width > 0 and source_height > 0:
            sx, sy, pad_left, pad_top, resized_width, resized_height = _vggt_pad_preprocess_affine(
                source_width, source_height, int(target_size)
            )
            row.update({
                "resize_scale_x": float(sx),
                "resize_scale_y": float(sy),
                "pad_left_px": int(pad_left),
                "pad_top_px": int(pad_top),
                "resized_width_px": int(resized_width),
                "resized_height_px": int(resized_height),
                "vggt_fx_source_px": float(matrix[0, 0] / sx),
                "vggt_fy_source_px": float(matrix[1, 1] / sy),
                "vggt_cx_source_px": float((matrix[0, 2] - pad_left) / sx),
                "vggt_cy_source_px": float((matrix[1, 2] - pad_top) / sy),
            })
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    return int(len(rows))


def circular_weighted_mean(values_deg: list[float], weights: list[float]) -> float:
    values = np.radians(np.asarray(values_deg, dtype=np.float64))
    w = np.asarray(weights, dtype=np.float64)
    s = float(np.sum(w * np.sin(values)))
    c = float(np.sum(w * np.cos(values)))
    return wrap_deg(math.degrees(math.atan2(s, c)))


def _metrics_summary_row(metrics: dict[str, Any]) -> dict[str, Any]:
    position = metrics.get("position", {})
    yaw = metrics.get("yaw", {})
    recall = position.get("threshold_recall", {})
    covariance = position.get("delta_east_north_covariance_m2")
    row = {
        "label": metrics.get("label"),
        "sample_count": metrics.get("sample_count"),
        "runtime_sec": metrics.get("runtime_sec"),
        "position_mean_m": position.get("error_mean_m"),
        "position_variance_m2": position.get("error_variance_m2"),
        "position_median_m": position.get("error_median_m"),
        "position_max_m": position.get("error_max_m"),
        "position_p95_m": position.get("error_p95_m"),
        "recall_5m": recall.get("5m"),
        "recall_10m": recall.get("10m"),
        "recall_20m": recall.get("20m"),
        "recall_30m": recall.get("30m"),
        "yaw_sample_count": yaw.get("sample_count"),
        "yaw_signed_mean_deg": yaw.get("signed_error_mean_deg"),
        "yaw_signed_variance_deg2": yaw.get("signed_error_variance_deg2"),
        "yaw_abs_mean_deg": yaw.get("abs_error_mean_deg"),
        "yaw_abs_median_deg": yaw.get("abs_error_median_deg"),
        "yaw_abs_max_deg": yaw.get("abs_error_max_deg"),
        "yaw_abs_p95_deg": yaw.get("abs_error_p95_deg"),
    }
    if isinstance(covariance, list) and len(covariance) == 2:
        row.update({
            "position_cov_ee_m2": covariance[0][0],
            "position_cov_en_m2": covariance[0][1],
            "position_cov_ne_m2": covariance[1][0],
            "position_cov_nn_m2": covariance[1][1],
        })
    return row


def collect_window_pitch_comparison(
    window_summaries: list[dict[str, Any]],
) -> dict[str, dict[str, float | int]]:
    """Fuse per-window VGGT pitch diagnostics into one value per source frame."""
    observations: dict[str, dict[str, list[float]]] = {}
    for summary in window_summaries:
        attitude = summary.get("attitude_comparison", {}) or {}
        csv_value = attitude.get("csv")
        if not csv_value:
            continue
        csv_path = Path(str(csv_value))
        if not csv_path.exists():
            continue
        try:
            table = pd.read_csv(csv_path)
        except (OSError, pd.errors.ParserError):
            continue
        required = {"frame", "gt_pitch_deg", "vggt_pitch_deg"}
        if not required.issubset(table.columns):
            continue
        for row in table.loc[:, ["frame", "gt_pitch_deg", "vggt_pitch_deg"]].itertuples(index=False):
            frame = str(row.frame)
            record = observations.setdefault(frame, {"gt": [], "vggt": []})
            for key, value in (("gt", row.gt_pitch_deg), ("vggt", row.vggt_pitch_deg)):
                try:
                    numeric = float(value)
                except (TypeError, ValueError):
                    continue
                if np.isfinite(numeric):
                    record[key].append(numeric)

    fused: dict[str, dict[str, float | int]] = {}
    for frame, values in observations.items():
        gt_values = values["gt"]
        vggt_values = values["vggt"]
        gt_pitch = float(np.median(gt_values)) if gt_values else float("nan")
        vggt_pitch = float(np.median(vggt_values)) if vggt_values else float("nan")
        pitch_error = (
            float(vggt_pitch - gt_pitch)
            if np.isfinite(gt_pitch) and np.isfinite(vggt_pitch)
            else float("nan")
        )
        fused[frame] = {
            "gt_pitch_deg": gt_pitch,
            "vggt_pitch_deg": vggt_pitch,
            "pitch_error_deg": pitch_error,
            "pitch_window_observation_count": int(len(vggt_values)),
        }
    return fused


def pitch_error_summary(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    errors = np.asarray([row.get("pitch_error_deg", float("nan")) for row in rows], dtype=np.float64)
    errors = errors[np.isfinite(errors)]
    if len(errors) == 0:
        return {
            "pitch_sample_count": 0,
            "pitch_signed_mean_deg": float("nan"),
            "pitch_signed_variance_deg2": float("nan"),
            "pitch_abs_mean_deg": float("nan"),
            "pitch_abs_median_deg": float("nan"),
            "pitch_abs_max_deg": float("nan"),
            "pitch_abs_p95_deg": float("nan"),
        }
    abs_errors = np.abs(errors)
    return {
        "pitch_sample_count": int(len(errors)),
        "pitch_signed_mean_deg": float(np.mean(errors)),
        "pitch_signed_variance_deg2": float(np.var(errors)),
        "pitch_abs_mean_deg": float(np.mean(abs_errors)),
        "pitch_abs_median_deg": float(np.median(abs_errors)),
        "pitch_abs_max_deg": float(np.max(abs_errors)),
        "pitch_abs_p95_deg": float(np.percentile(abs_errors, 95)),
    }


def save_comparison_csv_reports(
    uncorrected_metrics: dict[str, Any],
    corrected_metrics: dict[str, Any],
    out_dir: Path,
    pitch_by_frame: dict[str, dict[str, float | int]] | None = None,
) -> tuple[Path, Path]:
    summary_path = out_dir / "trajectory_metrics_summary.csv"
    pitch_by_frame = pitch_by_frame or {}

    uncorrected_by_frame = {
        str(item.get("pred_key")): item for item in uncorrected_metrics.get("per_frame", [])
    }
    corrected_by_frame = {
        str(item.get("pred_key")): item for item in corrected_metrics.get("per_frame", [])
    }
    ordered_frames = list(dict.fromkeys([
        *uncorrected_by_frame.keys(),
        *corrected_by_frame.keys(),
    ]))
    rows = []
    for frame in ordered_frames:
        unc = uncorrected_by_frame.get(frame, {})
        cor = corrected_by_frame.get(frame, {})
        gt = cor.get("gt_utm") or unc.get("gt_utm") or [None, None]
        unc_xy = unc.get("pred_utm") or [None, None]
        cor_xy = cor.get("pred_utm") or [None, None]
        pitch = pitch_by_frame.get(frame, {})
        rows.append({
            "frame": frame,
            "frame_index": cor.get("label_idx", unc.get("label_idx")),
            "gt_easting": gt[0],
            "gt_northing": gt[1],
            "gt_yaw_deg": cor.get("gt_yaw_deg", unc.get("gt_yaw_deg")),
            "gt_pitch_deg": pitch.get("gt_pitch_deg", float("nan")),
            "vggt_pitch_deg": pitch.get("vggt_pitch_deg", float("nan")),
            "pitch_error_deg": pitch.get("pitch_error_deg", float("nan")),
            "pitch_window_observation_count": pitch.get("pitch_window_observation_count", 0),
            "uncorrected_easting": unc_xy[0],
            "uncorrected_northing": unc_xy[1],
            "uncorrected_delta_east_m": unc.get("delta_east_m"),
            "uncorrected_delta_north_m": unc.get("delta_north_m"),
            "uncorrected_position_error_m": unc.get("position_error_m"),
            "uncorrected_yaw_deg": unc.get("pred_yaw_deg"),
            "uncorrected_yaw_error_deg": unc.get("yaw_error_deg"),
            "corrected_easting": cor_xy[0],
            "corrected_northing": cor_xy[1],
            "corrected_delta_east_m": cor.get("delta_east_m"),
            "corrected_delta_north_m": cor.get("delta_north_m"),
            "corrected_position_error_m": cor.get("position_error_m"),
            "corrected_yaw_deg": cor.get("pred_yaw_deg"),
            "corrected_yaw_error_deg": cor.get("yaw_error_deg"),
        })
    per_frame_path = out_dir / "trajectory_per_frame_comparison.csv"
    pd.DataFrame(rows).to_csv(per_frame_path, index=False, encoding="utf-8-sig")
    pitch_summary = pitch_error_summary(rows)
    summary_rows = [
        _metrics_summary_row(uncorrected_metrics),
        _metrics_summary_row(corrected_metrics),
    ]
    # Pitch is inferred before the 2-D satellite correction, so it is shared
    # by corrected and uncorrected trajectory reports.
    for summary in summary_rows:
        summary.update(pitch_summary)
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False, encoding="utf-8-sig")
    return summary_path, per_frame_path


def print_metrics_comparison(uncorrected: dict[str, Any], corrected: dict[str, Any]) -> None:
    def line(title: str, metrics: dict[str, Any]) -> None:
        pos = metrics.get("position", {})
        yaw = metrics.get("yaw", {})
        recall = pos.get("threshold_recall", {})
        print(
            f"{title}: samples={metrics.get('sample_count', 0)}, "
            f"position mean/median/p95/max="
            f"{pos.get('error_mean_m', float('nan')):.3f}/"
            f"{pos.get('error_median_m', float('nan')):.3f}/"
            f"{pos.get('error_p95_m', float('nan')):.3f}/"
            f"{pos.get('error_max_m', float('nan')):.3f} m, "
            f"yaw abs mean={yaw.get('abs_error_mean_deg', float('nan')):.3f} deg, "
            f"R@5/10/20/30="
            f"{100.0 * float(recall.get('5m', 0.0)):.1f}/"
            f"{100.0 * float(recall.get('10m', 0.0)):.1f}/"
            f"{100.0 * float(recall.get('20m', 0.0)):.1f}/"
            f"{100.0 * float(recall.get('30m', 0.0)):.1f}%"
        )

    print("\n================ Trajectory comparison ================")
    line("[NO ANCHOR]", uncorrected)
    line("[CORRECTED]", corrected)
    print("=======================================================")


def _anchor_scalar(value: Any) -> Any:
    if value is None:
        return float("nan")
    if isinstance(value, (str, bool, int, float, np.integer, np.floating)):
        return value
    return float("nan")


def _anchor_xy_fields(prefix: str, value: Any) -> dict[str, float]:
    if isinstance(value, (list, tuple, np.ndarray)) and len(value) >= 2:
        return {
            f"{prefix}_e": float(value[0]),
            f"{prefix}_n": float(value[1]),
        }
    return {f"{prefix}_e": float("nan"), f"{prefix}_n": float("nan")}


def save_anchor_diagnostics_csv(window_summaries: list[dict[str, Any]], out_path: Path) -> int:
    rows: list[dict[str, Any]] = []
    for summary in window_summaries:
        anchor = dict(summary.get("anchor", {}) or {})
        frame_names = summary.get("frame_names", []) or []
        center_local_idx = len(frame_names) // 2 if frame_names else -1
        correction_norm = summary.get("camera_correction_norm_m", []) or []
        height_scale = summary.get("height_scale", {}) or {}
        framewise_blend = anchor.get("framewise_anchor_blend", {}) or {}
        dual_fusion = anchor.get("dual_anchor_fusion", {}) or {}
        bev_branch = dual_fusion.get("bev", {}) or {}
        multiframe_branch = dual_fusion.get("multiframe", {}) or {}
        bev_rescue = anchor.get("bev_rescue", {}) or {}
        guided_ly_retry = (
            bev_rescue.get("guided_ly_retry", {})
            or anchor.get("bev_guided_ly_retry", {})
            or multiframe_branch.get("bev_guided_ly_retry", {})
            or {}
        )
        temporal_confirmation = (
            bev_rescue.get("temporal_confirmation", {}) or {}
        )
        row: dict[str, Any] = {
            "window_idx": int(summary.get("window_idx", -1)),
            "start_idx": int(summary.get("start_idx", -1)),
            "end_idx": int(summary.get("end_idx", -1)),
            "center_local_idx": int(center_local_idx),
            "center_frame": frame_names[center_local_idx] if 0 <= center_local_idx < len(frame_names) else "",
            "anchor_match_method": summary.get("anchor_match_method", ""),
            "anchor_accepted": bool(summary.get("anchor_accepted", False)),
            "reason": anchor.get("reason", ""),
            "match_method": anchor.get("match_method", ""),
            "dual_anchor_enabled": bool(dual_fusion.get("enabled", False)),
            "dual_anchor_decision": dual_fusion.get("decision", anchor.get("dual_anchor_decision", "")),
            "dual_anchor_agreement": _anchor_scalar(dual_fusion.get("agreement")),
            "dual_position_difference_m": _anchor_scalar(dual_fusion.get("position_difference_m")),
            "dual_yaw_difference_deg": _anchor_scalar(dual_fusion.get("yaw_difference_deg")),
            "dual_scale_log_difference": _anchor_scalar(dual_fusion.get("scale_log_difference")),
            "dual_bev_quality_score": _anchor_scalar(dual_fusion.get("bev_quality_score")),
            "dual_multiframe_quality_score": _anchor_scalar(dual_fusion.get("multiframe_quality_score")),
            "bev_rescue_triggered": bool(
                bev_rescue.get("triggered", False)
            ),
            "bev_rescue_lost_mode": bool(
                bev_rescue.get("lost_mode", False)
            ),
            "bev_rescue_relocalized": bool(
                bev_rescue.get("relocalized", False)
            ),
            "bev_rescue_extra_margin_m": _anchor_scalar(
                bev_rescue.get("extra_margin_m")
            ),
            "bev_rescue_rejections_before": _anchor_scalar(
                bev_rescue.get("consecutive_rejections_before")
            ),
            "bev_rescue_rejections_after": _anchor_scalar(
                bev_rescue.get("consecutive_rejections_after")
            ),
            "bev_rescue_temporal_enabled": bool(
                temporal_confirmation.get("enabled", False)
            ),
            "bev_rescue_temporal_status": temporal_confirmation.get("status", ""),
            "bev_rescue_temporal_confirmed": bool(
                temporal_confirmation.get("confirmed", False)
                and temporal_confirmation.get("status") == "confirmed_and_lost"
            ),
            "bev_rescue_temporal_pending_before": bool(
                temporal_confirmation.get("pending_before", False)
            ),
            "bev_rescue_temporal_pending_after": bool(
                temporal_confirmation.get("pending_after", False)
            ),
            "bev_rescue_temporal_previous_window": _anchor_scalar(
                temporal_confirmation.get("previous_window_idx")
            ),
            "bev_rescue_temporal_overlap_frames": _anchor_scalar(
                temporal_confirmation.get("overlap_frame_count")
            ),
            "bev_rescue_temporal_position_m": _anchor_scalar(
                temporal_confirmation.get("position_median_difference_m")
            ),
            "bev_rescue_temporal_yaw_deg": _anchor_scalar(
                temporal_confirmation.get("yaw_median_difference_deg")
            ),
            "bev_rescue_temporal_scale_log": _anchor_scalar(
                temporal_confirmation.get("scale_log_difference")
            ),
            "bev_guided_ly_retry_enabled": bool(
                guided_ly_retry.get("enabled", False)
            ),
            "bev_guided_ly_retry_requested": bool(
                guided_ly_retry.get("requested", False)
            ),
            "bev_guided_ly_retry_executed": bool(
                guided_ly_retry.get("executed", False)
            ),
            "bev_guided_ly_retry_accepted": bool(
                guided_ly_retry.get("accepted", False)
            ),
            "bev_guided_ly_retry_reason": guided_ly_retry.get("reason", ""),
            "bev_guided_ly_retry_bev_quality_ok": bool(
                guided_ly_retry.get("bev_quality_ok", False)
            ),
            "bev_guided_ly_retry_bev_inlier_count": _anchor_scalar(
                guided_ly_retry.get("bev_inlier_count")
            ),
            "bev_guided_ly_retry_inlier_count": _anchor_scalar(
                guided_ly_retry.get("inlier_count")
            ),
            "bev_guided_ly_retry_inlier_ratio": _anchor_scalar(
                guided_ly_retry.get("inlier_ratio")
            ),
            "bev_guided_ly_retry_rmse_m": _anchor_scalar(
                guided_ly_retry.get("rmse_m")
            ),
            "bev_branch_accepted": bool(bev_branch.get("accepted", False)),
            "bev_branch_reason": bev_branch.get("reason", ""),
            "bev_branch_inlier_count": _anchor_scalar(bev_branch.get("inlier_count")),
            "bev_branch_inlier_ratio": _anchor_scalar(bev_branch.get("inlier_ratio")),
            "bev_branch_rmse_m": _anchor_scalar(bev_branch.get("rmse")),
            "multiframe_branch_accepted": bool(multiframe_branch.get("accepted", False)),
            "multiframe_branch_reason": multiframe_branch.get("reason", ""),
            "multiframe_selected_keyframe_count": int(
                len(multiframe_branch.get("selected_local_indices", []))
            ),
            "multiframe_required_inlier_frame_count": _anchor_scalar(
                multiframe_branch.get("required_inlier_frame_count")
            ),
            "multiframe_candidate_count": _anchor_scalar(multiframe_branch.get("candidate_count")),
            "multiframe_mapped_frame_count": _anchor_scalar(multiframe_branch.get("mapped_frame_count")),
            "multiframe_inlier_frame_count": _anchor_scalar(multiframe_branch.get("inlier_frame_count")),
            "multiframe_inlier_count": _anchor_scalar(multiframe_branch.get("inlier_count")),
            "multiframe_inlier_ratio": _anchor_scalar(multiframe_branch.get("inlier_ratio")),
            "multiframe_rmse_m": _anchor_scalar(multiframe_branch.get("rmse")),
            "multiframe_residual_scale": _anchor_scalar(multiframe_branch.get("residual_scale")),
            "multiframe_residual_yaw_deg": _anchor_scalar(multiframe_branch.get("residual_yaw_deg")),
            "multiframe_selected_frames": json.dumps(
                multiframe_branch.get("selected_frames", []), ensure_ascii=False
            ),
            "continuity_gate_enabled": bool(anchor.get("continuity_gate_enabled", False)),
            "continuity_gate_skipped": bool(anchor.get("continuity_gate_skipped", False)),
            "continuity_gate_method": anchor.get("continuity_gate_method", ""),
            "position_innovation_warning_threshold_m": _anchor_scalar(
                anchor.get("position_innovation_warning_threshold_m")
            ),
            "large_position_innovation": bool(anchor.get("large_position_innovation", False)),
            "large_yaw_innovation": bool(anchor.get("large_yaw_innovation", False)),
            "yaw_gate_softened_by_dual_anchor": bool(
                anchor.get("continuity_gate_softened_by_dual_anchor", False)
            ),
            "large_position_innovation_blend": _anchor_scalar(
                anchor.get("large_position_innovation_blend")
            ),
            "applied_anchor_mode": anchor.get("applied_anchor_mode", ""),
            "applied_anchor_blend": _anchor_scalar(anchor.get("applied_anchor_blend")),
            "framewise_anchor_blend_mode": framewise_blend.get("mode", ""),
            "framewise_anchor_blend_start": _anchor_scalar(framewise_blend.get("start")),
            "framewise_anchor_blend_end": _anchor_scalar(framewise_blend.get("end")),
            "yaw_gate_threshold_deg": _anchor_scalar(anchor.get("continuity_gate_yaw_threshold_deg")),
            "extrapolation_gate_enabled": bool(anchor.get("extrapolation_gate_enabled", False)),
            "extrapolation_gate_skipped": bool(anchor.get("extrapolation_gate_skipped", False)),
            "extrapolation_history_count": _anchor_scalar(anchor.get("extrapolation_history_count")),
            "extrapolation_position_threshold_m": _anchor_scalar(
                anchor.get("extrapolation_gate_position_threshold_m")
            ),
            "extrapolation_yaw_threshold_deg": _anchor_scalar(
                anchor.get("extrapolation_gate_yaw_threshold_deg")
            ),
            "extrapolated_position_error_m": _anchor_scalar(anchor.get("extrapolated_position_error_m")),
            "extrapolated_yaw_error_deg": _anchor_scalar(anchor.get("extrapolated_yaw_error_deg")),
            "raw_matches": _anchor_scalar(anchor.get("raw_matches")),
            "valid_matches": _anchor_scalar(anchor.get("valid_matches")),
            "inlier_count": _anchor_scalar(anchor.get("inlier_count")),
            "inlier_ratio": _anchor_scalar(anchor.get("inlier_ratio")),
            "rmse_m": _anchor_scalar(anchor.get("rmse")),
            "median_residual_m": _anchor_scalar(anchor.get("median_residual")),
            "scale": _anchor_scalar(anchor.get("scale")),
            "theta_deg": _anchor_scalar(anchor.get("theta_deg", anchor.get("yaw_deg"))),
            "satellite_raw_scale": _anchor_scalar(anchor.get("satellite_raw_scale")),
            "satellite_applied_scale": _anchor_scalar(anchor.get("satellite_applied_scale")),
            "satellite_raw_yaw_deg": _anchor_scalar(anchor.get("satellite_raw_yaw_deg")),
            "satellite_applied_yaw_deg": _anchor_scalar(anchor.get("satellite_applied_yaw_deg")),
            "satellite_apply_scale": bool(anchor.get("satellite_apply_scale", False)),
            "satellite_apply_yaw": bool(anchor.get("satellite_apply_yaw", False)),
            "scale_observation_only": bool(anchor.get("scale_observation_only", False)),
            "sequential_scale_filter_enabled": bool(
                anchor.get("sequential_anchor_scale_filter_enabled", False)
            ),
            "sequential_scale_filter_active": bool(
                anchor.get("sequential_anchor_scale_filter_active", False)
            ),
            "sequential_scale_multiplier_before": _anchor_scalar(
                anchor.get("sequential_anchor_scale_multiplier_before")
            ),
            "sequential_scale_multiplier_after": _anchor_scalar(
                anchor.get("sequential_anchor_scale_multiplier_after")
            ),
            "sequential_scale_kalman_gain": _anchor_scalar(
                (anchor.get("sequential_anchor_scale_update", {}) or {}).get("kalman_gain")
            ),
            "sequential_scale_measurement_std_log": _anchor_scalar(
                (anchor.get("sequential_anchor_scale_update", {}) or {}).get("measurement_std_log")
            ),
            "sequential_scale_update_reason": (
                (anchor.get("sequential_anchor_scale_update", {}) or {}).get("reason", "")
            ),
            "robust_component_fusion_enabled": bool(
                anchor.get("robust_component_fusion_enabled", False)
            ),
            "scale_consensus_history": json.dumps(anchor.get("scale_consensus_history", [])),
            "scale_consensus_reference": _anchor_scalar(anchor.get("scale_consensus_reference")),
            "scale_consensus_relative_deviation": _anchor_scalar(
                anchor.get("scale_consensus_relative_deviation")
            ),
            "scale_consensus_passed": bool(anchor.get("scale_consensus_passed", False)),
            "yaw_consensus_history_deg": json.dumps(anchor.get("yaw_consensus_history_deg", [])),
            "yaw_consensus_reference_deg": _anchor_scalar(anchor.get("yaw_consensus_reference_deg")),
            "yaw_consensus_deviation_deg": _anchor_scalar(anchor.get("yaw_consensus_deviation_deg")),
            "yaw_consensus_passed": bool(anchor.get("yaw_consensus_passed", False)),
            "satellite_suppressed_components": json.dumps(
                anchor.get("satellite_suppressed_components", [])
            ),
            "template_yaw_correction_deg": _anchor_scalar(anchor.get("template_yaw_correction_deg")),
            "image_yaw_offset_deg": _anchor_scalar(anchor.get("image_yaw_offset_deg")),
            "yaw_offset_deg": _anchor_scalar(anchor.get("yaw_offset_deg")),
            "ncc_score": _anchor_scalar(anchor.get("ncc_score")),
            "peak_margin": _anchor_scalar(anchor.get("peak_margin")),
            "peak_sharpness": _anchor_scalar(anchor.get("peak_sharpness")),
            "position_innovation_m": _anchor_scalar(anchor.get("position_innovation_m")),
            "yaw_innovation_deg": _anchor_scalar(anchor.get("yaw_innovation_deg")),
            "gt_center_frame": anchor.get("gt_center_frame", ""),
            "gt_center_source": anchor.get("gt_center_source", ""),
            "prior_center_to_gt_m": _anchor_scalar(anchor.get("prior_center_to_gt_m")),
            "candidate_center_to_gt_m": _anchor_scalar(anchor.get("candidate_center_to_gt_m")),
            "candidate_gt_diagnostic": anchor.get("candidate_gt_diagnostic", ""),
            "center_correction_norm_m": (
                float(correction_norm[center_local_idx])
                if 0 <= center_local_idx < len(correction_norm)
                else float("nan")
            ),
            "satellite_crop_width_m": _anchor_scalar(anchor.get("satellite_crop_width_m")),
            "satellite_crop_height_m": _anchor_scalar(anchor.get("satellite_crop_height_m")),
            "satellite_footprint_expand_each_side_m": _anchor_scalar(
                anchor.get("satellite_footprint_expand_each_side_m")
            ),
            "satellite_center_inside": _anchor_scalar(anchor.get("satellite_center_inside")),
            "camera_to_footprint_center_distance_m": _anchor_scalar(
                anchor.get("camera_to_footprint_center_distance_m")
            ),
            "height_scale_m_per_local": _anchor_scalar(height_scale.get("m_per_local")),
            "horizontal_sim2_scale_m_per_local": _anchor_scalar(
                height_scale.get("horizontal_sim2_scale_m_per_local")
            ),
        }
        row.update(_anchor_xy_fields("source_center", anchor.get("source_center_utm")))
        row.update(_anchor_xy_fields("matched_center", anchor.get("matched_center_utm")))
        row.update(_anchor_xy_fields("prior_center", anchor.get("prior_center_utm")))
        row.update(_anchor_xy_fields("candidate_center", anchor.get("candidate_center_utm")))
        row.update(_anchor_xy_fields("gt_center", anchor.get("gt_center_utm")))
        row.update(_anchor_xy_fields("satellite_crop_center", anchor.get("satellite_crop_center_utm")))
        rows.append(row)
    pd.DataFrame(rows).to_csv(out_path, index=False, encoding="utf-8-sig")
    return int(len(rows))


def optimize_global_positions(
    states: list[WindowState],
    frame_count: int,
    first_xy: np.ndarray,
    odometry_states: list[WindowState] | None = None,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    if not USE_FINAL_GLOBAL_POSE_GRAPH or frame_count < 2:
        return None, {"enabled": False}
    position_variable_count = frame_count - 1
    optimize_scale = bool(POSE_GRAPH_OPTIMIZE_GLOBAL_SCALE)
    scale_variable_idx = 2 * position_variable_count if optimize_scale else -1
    variable_count = 2 * position_variable_count + (1 if optimize_scale else 0)
    rows: list[np.ndarray] = []
    rhs: list[float] = []

    def x_idx(frame_idx: int) -> int:
        return int(frame_idx) - 1

    def y_idx(frame_idx: int) -> int:
        return position_variable_count + int(frame_idx) - 1

    def add_equation(coeff: np.ndarray, target: float, weight: float) -> None:
        rows.append(coeff * float(weight))
        rhs.append(float(target) * float(weight))

    odom_weight = 1.0 / max(float(POSE_GRAPH_ODOM_SIGMA_M), 1e-6)
    anchor_count = 0
    odom_count = 0
    use_anchor_free_odometry = bool(
        POSE_GRAPH_USE_ANCHOR_FREE_ODOMETRY and odometry_states is not None
    )
    odometry_by_window = {
        int(state.window_idx): state
        for state in (odometry_states if use_anchor_free_odometry else states)
    }
    for state in states:
        odometry_state = odometry_by_window.get(int(state.window_idx), state)
        if odometry_state.frame_indices != state.frame_indices:
            raise RuntimeError(
                f"Window {state.window_idx} corrected/odometry frame indices do not match"
            )
        for local_idx in range(1, len(odometry_state.frame_indices)):
            i0 = int(odometry_state.frame_indices[local_idx - 1])
            i1 = int(odometry_state.frame_indices[local_idx])
            if i1 != i0 + 1:
                continue
            delta = (
                odometry_state.camera_utm[local_idx]
                - odometry_state.camera_utm[local_idx - 1]
            )
            delta = np.asarray(delta, dtype=np.float64)
            for axis, idx_fn in enumerate((x_idx, y_idx)):
                coeff = np.zeros(variable_count, dtype=np.float64)
                if i1 > 0:
                    coeff[idx_fn(i1)] += 1.0
                target = float(delta[axis])
                if i0 > 0:
                    coeff[idx_fn(i0)] -= 1.0
                else:
                    target = float(first_xy[axis]) + target
                if optimize_scale:
                    coeff[scale_variable_idx] -= float(delta[axis])
                add_equation(coeff, target, odom_weight)
            odom_count += 1
        if state.anchor_accepted:
            local_idx = len(state.frame_indices) // 2
            global_idx = int(state.frame_indices[local_idx])
            if global_idx <= 0:
                continue
            rmse = float(state.anchor_stats.get("rmse", POSE_GRAPH_ANCHOR_SIGMA_M))
            sigma = max(float(POSE_GRAPH_ANCHOR_SIGMA_M), rmse)
            anchor_xy = np.asarray(state.camera_utm[local_idx], dtype=np.float64)
            coeff_e = np.zeros(variable_count, dtype=np.float64)
            coeff_e[x_idx(global_idx)] = 1.0
            add_equation(coeff_e, float(anchor_xy[0]), 1.0 / sigma)
            coeff_n = np.zeros(variable_count, dtype=np.float64)
            coeff_n[y_idx(global_idx)] = 1.0
            add_equation(coeff_n, float(anchor_xy[1]), 1.0 / sigma)
            anchor_count += 1
    if not rows:
        return None, {"enabled": True, "optimized": False, "reason": "no_equations"}
    scale_prior_count = 0
    if optimize_scale:
        coeff = np.zeros(variable_count, dtype=np.float64)
        coeff[scale_variable_idx] = 1.0
        add_equation(
            coeff,
            0.0,
            1.0 / max(float(POSE_GRAPH_GLOBAL_SCALE_PRIOR_SIGMA), 1e-9),
        )
        scale_prior_count = 1
    matrix = np.vstack(rows)
    solution, *_ = np.linalg.lstsq(matrix, np.asarray(rhs), rcond=None)
    result = np.zeros((frame_count, 2), dtype=np.float64)
    result[0] = np.asarray(first_xy, dtype=np.float64)
    result[1:, 0] = solution[:position_variable_count]
    result[1:, 1] = solution[position_variable_count:2 * position_variable_count]
    scale_delta = float(solution[scale_variable_idx]) if optimize_scale else 0.0
    global_scale = 1.0 + scale_delta
    scale_warning = bool(
        optimize_scale
        and (
            global_scale < float(POSE_GRAPH_GLOBAL_SCALE_WARN_MIN)
            or global_scale > float(POSE_GRAPH_GLOBAL_SCALE_WARN_MAX)
        )
    )
    return result, {
        "enabled": True,
        "optimized": True,
        "variable_count": int(variable_count),
        "equation_count": int(len(rows)),
        "odometry_constraint_count": int(odom_count),
        "anchor_constraint_count": int(anchor_count),
        "scale_prior_constraint_count": int(scale_prior_count),
        "odometry_source": (
            "anchor_free_vggt" if use_anchor_free_odometry else "anchor_corrected_windows"
        ),
        "anchor_free_odometry_enabled": bool(use_anchor_free_odometry),
        "odom_sigma_m": float(POSE_GRAPH_ODOM_SIGMA_M),
        "anchor_sigma_m": float(POSE_GRAPH_ANCHOR_SIGMA_M),
        "global_scale_optimization_enabled": bool(optimize_scale),
        "global_scale_factor": float(global_scale),
        "global_scale_delta_from_height_prior": float(scale_delta),
        "global_scale_prior_sigma": float(POSE_GRAPH_GLOBAL_SCALE_PRIOR_SIGMA),
        "global_scale_warning": bool(scale_warning),
        "global_scale_warning_range": [
            float(POSE_GRAPH_GLOBAL_SCALE_WARN_MIN),
            float(POSE_GRAPH_GLOBAL_SCALE_WARN_MAX),
        ],
    }


def find_vggt_safetensors() -> Path | None:
    pattern = Path.home() / ".cache" / "huggingface" / "hub" / "models--facebook--VGGT-1B" / "snapshots"
    candidates = sorted(pattern.glob("*/model.safetensors"))
    return candidates[-1] if candidates else None


def load_vggt_once(device: torch.device, enable_track: bool = False):
    sys.path.insert(0, str(ROOT / "vggt"))
    from vggt.models.vggt import VGGT

    weight_path = find_vggt_safetensors()
    if weight_path is None:
        raise FileNotFoundError(
            "VGGT model.safetensors was not found in the HuggingFace cache. "
            "Expected facebook/VGGT-1B to be downloaded locally."
        )
    from safetensors.torch import load_file

    if not BATCH_EXPERIMENT_COMPACT_MODE:
        print(f"[VGGT] loading model once: {weight_path}")
    model = VGGT(enable_track=bool(enable_track))
    state = load_file(str(weight_path), device="cpu")
    result = model.load_state_dict(state, strict=False)
    bad_missing = [
        k for k in result.missing_keys
        if bool(enable_track) or not k.startswith("track_head.")
    ]
    bad_unexpected = [
        k for k in result.unexpected_keys
        if bool(enable_track) or not k.startswith("track_head.")
    ]
    if bad_missing or bad_unexpected:
        raise RuntimeError(f"VGGT checkpoint mismatch: missing={bad_missing[:8]}, unexpected={bad_unexpected[:8]}")
    del state
    model.eval().to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if not BATCH_EXPERIMENT_COMPACT_MODE:
        print(f"[VGGT] model ready on {device}; track_head={bool(enable_track)}")
    return model


def safe_path_name(name: str) -> str:
    safe = "".join(ch if ch not in '<>:"/\\|?*' else "_" for ch in str(name))
    return safe.strip().strip(".") or "dataset"


def load_debug_failure_dataset_names() -> list[str]:
    """Load the curated debug subset generated from the 216-3 failure report."""
    path = Path(DEBUG_FAILURE_DATASETS_JSON)
    if not path.is_file():
        raise FileNotFoundError(
            "RUN_DEBUG_FAILURE_DATASETS_ONLY=True but the debug subset JSON "
            f"does not exist: {path}"
        )
    with open(path, "r", encoding="utf-8-sig") as file:
        payload = json.load(file)
    names = payload.get("dataset_names") if isinstance(payload, dict) else None
    if not isinstance(names, list):
        raise ValueError(
            "Debug subset JSON must contain a list field named 'dataset_names': "
            f"{path}"
        )
    result: list[str] = []
    seen: set[str] = set()
    for value in names:
        name = str(value).strip()
        if name and name not in seen:
            result.append(name)
            seen.add(name)
    if not result:
        raise ValueError(f"Debug subset JSON has no usable dataset_names: {path}")
    return result


def discover_batch_datasets() -> list[str]:
    debug_names = load_debug_failure_dataset_names() if RUN_DEBUG_FAILURE_DATASETS_ONLY else None
    if BATCH_DATASET_NAMES:
        names = BATCH_DATASET_NAMES
        if debug_names is not None:
            debug_set = set(debug_names)
            names = [name for name in names if name in debug_set]
    elif debug_names is not None:
        names = debug_names
    else:
        names = [path.name for path in sorted(DATASET_ROOT.iterdir()) if path.is_dir()]
    valid: list[str] = []
    for name in names:
        dataset_dir = DATASET_ROOT / name
        image_dir = dataset_dir / "Thermal"
        csv_path = dataset_dir / "Thermal_info.csv"
        if not dataset_dir.is_dir() or not image_dir.is_dir() or not csv_path.exists():
            if not BATCH_EXPERIMENT_COMPACT_MODE:
                print(f"[BATCH][SKIP] {name}: missing Thermal/ or Thermal_info.csv")
            continue
        image_count = sum(1 for pattern in ("*.JPG", "*.jpg", "*.png") for _ in image_dir.glob(pattern))
        if image_count <= 0:
            if not BATCH_EXPERIMENT_COMPACT_MODE:
                print(f"[BATCH][SKIP] {name}: no thermal images")
            continue
        valid.append(name)
    if BATCH_MAX_DATASETS > 0:
        valid = valid[:BATCH_MAX_DATASETS]
    return valid


def create_runtime_context(batch_save_root: Path | None = None) -> dict[str, Any]:
    seed_everything(GLOBAL_RANDOM_SEED)
    legacy = load_module_from_path("legacy_minima_se2_runtime", ROOT / "绝了卧槽_MINIMA_SE2.py")
    vggt_helpers = load_module_from_path("vggt_window_helpers", ROOT / "参考" / "vggt_reconstructor.py")

    class Opt:
        device = "cuda"
        pose_priori = "yp"
        Ref_type = REF_TYPE
        resize_ratio = 1.0
        crop_size_m = 1200
        crop_gain = 1

    opt = Opt()
    opt.save_dir = str(batch_save_root or (ROOT / "Result"))
    region_path = ROOT / "data" / "Regions_params" / f"{REGION_NAME}.yaml"
    with open(region_path, "r", encoding="utf-8") as file:
        region_config = yaml.safe_load(file)
    ref_map_full, _, _, _ = legacy.load_config_parameters_new(region_config, opt, REGION_NAME)
    if ref_map_full is None:
        raise RuntimeError("Cannot load satellite reference map")
    satellite_gsd = float(region_config[f"{REGION_NAME}_{REF_TYPE}_REF_resolution"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_vggt_once(device, enable_track=VGGT_FIXED_K_TRACK_BA_ENABLED)
    anchor_match_method = str(ANCHOR_MATCH_METHOD or "minima").lower()
    template_module = None
    template_dinov2 = None
    if anchor_match_method in ("minima", "roma", "minima_roma"):
        from Matching_Models.MINIMA.MINIMA_match1 import MINIMA_Init
        if BATCH_EXPERIMENT_COMPACT_MODE:
            with redirect_stdout(io.StringIO()):
                matcher = MINIMA_Init(MINIMA_METHOD)
        else:
            matcher = MINIMA_Init(MINIMA_METHOD)
        anchor_match_method = "minima"
        if ENABLE_BEV_GUIDED_LY_RETRY and BEV_GUIDED_LY_USE_TEMPLATE_COARSE:
            template_module = load_module_from_path(
                "template_match_optimizer_peakshape_runtime",
                template_match_optimizer_path(),
            )
            template_args_for_model = SimpleNamespace(
                dino_repo="DINOv2",
                dino_model="dinov2_vitb14",
            )
            template_dinov2 = template_module.load_dinov2_model(
                template_args_for_model, device
            )
    elif anchor_match_method == "template":
        matcher = None
        template_module = load_module_from_path(
            "template_match_optimizer_peakshape_runtime",
            template_match_optimizer_path(),
        )
        template_args_for_model = SimpleNamespace(
            dino_repo="DINOv2",
            dino_model="dinov2_vitb14",
        )
        template_dinov2 = template_module.load_dinov2_model(template_args_for_model, device)
    else:
        raise ValueError(f"Unsupported ANCHOR_MATCH_METHOD={ANCHOR_MATCH_METHOD!r}; use 'template' or 'minima'.")
    if not BATCH_EXPERIMENT_COMPACT_MODE:
        print(f"[ANCHOR] match method: {anchor_match_method}")
    return {
        "legacy": legacy,
        "vggt_helpers": vggt_helpers,
        "opt": opt,
        "region_config": region_config,
        "ref_map_full": ref_map_full,
        "satellite_gsd": satellite_gsd,
        "device": device,
        "model": model,
        "matcher": matcher,
        "anchor_match_method": anchor_match_method,
        "template_module": template_module,
        "template_dinov2": template_dinov2,
    }


def classify_first_window_orbit_motion(geometry: WindowGeometry) -> dict[str, Any]:
    """Classify centre-facing circular motion from VGGT-relative geometry only.

    Consecutive camera translations should be tangential to the horizontal
    viewing direction, while that direction rotates consistently in window 0.
    No GT or satellite result is used by this decision.
    """
    camera_xy = np.asarray(geometry.camera_xy, dtype=np.float64).reshape(-1, 2)
    forward_xy = np.asarray(geometry.camera_forward_xy, dtype=np.float64).reshape(-1, 2)
    pair_count = max(0, len(camera_xy) - 1)
    result: dict[str, Any] = {
        "enabled": bool(ENABLE_ORBIT_LEGACY_BEV_PIPELINE),
        "pair_count": int(pair_count),
        "valid_pair_count": 0,
        "support_ratio": 0.0,
        "perpendicular_angle_median_deg": float("nan"),
        "perpendicular_angle_p10_deg": float("nan"),
        "net_yaw_change_deg": float("nan"),
        "total_yaw_change_deg": float("nan"),
        "yaw_direction_consistency": float("nan"),
        "orbit_like": False,
        "reason": "too_few_frames",
    }
    if pair_count < 1:
        return result
    motion = np.diff(camera_xy, axis=0)
    motion_norm = np.linalg.norm(motion, axis=1)
    finite_motion = np.isfinite(motion).all(axis=1) & np.isfinite(motion_norm)
    positive_motion = motion_norm[finite_motion & (motion_norm > 1e-9)]
    if len(positive_motion) == 0:
        result["reason"] = "no_finite_relative_translation"
        return result
    # Relative to the window's own scale: this is available before anchoring.
    min_motion = max(1e-9, 0.05 * float(np.median(positive_motion)))
    view = forward_xy[:-1] + forward_xy[1:]
    view_norm = np.linalg.norm(view, axis=1)
    valid = (
        finite_motion
        & (motion_norm >= min_motion)
        & np.isfinite(view).all(axis=1)
        & np.isfinite(view_norm)
        & (view_norm > 1e-9)
    )
    valid_count = int(np.count_nonzero(valid))
    result["valid_pair_count"] = valid_count
    result["support_ratio"] = float(valid_count / max(pair_count, 1))
    result["minimum_motion_local"] = float(min_motion)
    if valid_count < int(ORBIT_LEGACY_BEV_MIN_VALID_PAIRS):
        result["reason"] = "too_few_valid_translation_view_pairs"
        return result
    motion_dir = motion[valid] / motion_norm[valid, None]
    view_dir = view[valid] / view_norm[valid, None]
    perpendicular_angle = np.degrees(np.arccos(np.clip(
        np.abs(np.sum(motion_dir * view_dir, axis=1)), 0.0, 1.0,
    )))
    headings = np.degrees(np.arctan2(forward_xy[:, 1], forward_xy[:, 0]))
    heading_delta = np.asarray([
        wrap_deg(float(current) - float(previous))
        for previous, current in zip(headings[:-1], headings[1:])
        if np.isfinite(previous) and np.isfinite(current)
    ], dtype=np.float64)
    total_yaw = float(np.sum(np.abs(heading_delta))) if len(heading_delta) else 0.0
    net_yaw = float(wrap_deg(float(headings[-1]) - float(headings[0])))
    direction_consistency = (
        float(abs(np.sum(heading_delta)) / max(total_yaw, 1e-9))
        if len(heading_delta) else 0.0
    )
    median_angle = float(np.median(perpendicular_angle))
    result.update({
        "perpendicular_angle_median_deg": median_angle,
        "perpendicular_angle_p10_deg": float(np.percentile(perpendicular_angle, 10.0)),
        "net_yaw_change_deg": net_yaw,
        "total_yaw_change_deg": total_yaw,
        "yaw_direction_consistency": direction_consistency,
        "per_pair_perpendicular_angle_deg": perpendicular_angle.tolist(),
    })
    result["orbit_like"] = bool(
        result["support_ratio"] >= float(ORBIT_LEGACY_BEV_MIN_SUPPORT_RATIO)
        and median_angle >= float(ORBIT_LEGACY_BEV_MIN_PERPENDICULAR_ANGLE_DEG)
        and abs(net_yaw) >= float(ORBIT_LEGACY_BEV_MIN_NET_YAW_CHANGE_DEG)
        and total_yaw >= float(ORBIT_LEGACY_BEV_MIN_TOTAL_YAW_CHANGE_DEG)
        and direction_consistency >= 0.55
    )
    result["reason"] = "orbit_like" if result["orbit_like"] else "motion_not_consistently_centre_facing_orbit"
    return result


def run_pipeline(
    dataset_name: str | None = None,
    runtime: dict[str, Any] | None = None,
    batch_save_root: Path | None = None,
) -> dict[str, Any]:
    run_start = time.perf_counter()
    stage_timings: dict[str, dict[str, float | int]] = {}
    window_timing_rows: list[dict[str, Any]] = []
    seed_everything(GLOBAL_RANDOM_SEED)
    compact_mode = bool(BATCH_EXPERIMENT_COMPACT_MODE)
    save_all_visualizations = bool(SAVE_ALL_VISUALIZATIONS)
    save_intermediate_outputs = not compact_mode
    save_window_point_clouds = save_all_visualizations
    save_window_vggt_intrinsics = save_all_visualizations
    dataset_name = dataset_name or DATASET_NAME
    if runtime is None:
        stage_started = time.perf_counter()
        runtime = create_runtime_context(batch_save_root)
        record_stage_timing(stage_timings, "runtime_initialization", stage_started)
    legacy = runtime["legacy"]
    vggt_helpers = runtime["vggt_helpers"]
    opt = runtime["opt"]
    region_config = runtime["region_config"]
    ref_map_full = runtime["ref_map_full"]
    satellite_gsd = float(runtime["satellite_gsd"])
    device = runtime["device"]
    model = runtime["model"]
    matcher = runtime["matcher"]
    anchor_match_method = runtime["anchor_match_method"]
    template_module = runtime["template_module"]
    template_dinov2 = runtime["template_dinov2"]

    dataset_dir = DATASET_ROOT / dataset_name
    image_dir = dataset_dir / "Thermal"
    csv_path = dataset_dir / "Thermal_info.csv"
    image_paths = sorted({
        Path(p).resolve()
        for pattern in ("*.JPG", "*.jpg", "*.png")
        for p in glob.glob(str(image_dir / pattern))
    })
    if not image_paths:
        raise FileNotFoundError(f"No images found in {image_dir}")
    gt_df = pd.read_csv(csv_path)
    gt_by_stem = {
        Path(str(row["filename"])).stem: row
        for _, row in gt_df.iterrows()
        if "filename" in row and pd.notna(row["filename"])
    }
    first = gt_df.iloc[0]
    first_gt = {
        "name": str(first["filename"]),
        "lat": float(first["lat"]),
        "lon": float(first["lon"]),
        "rel_height": float(first["rel_height"]),
        "abs_height": float(first["abs_height"]),
        "pitch": float(first["pitch"]),
        "roll": float(first["roll"]),
        "yaw": float(first["yaw"]),
    }

    # Keep evaluation GT untouched; algorithmic first-frame values are a separate copy.
    initial_gt = dict(first_gt)
    initial_prior = dict(first_gt)
    revision_config = dict(REVISION_CONFIG)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if batch_save_root is None:
        save_dir = ROOT / "Result" / f"VGGT_Window_MINIMA_{timestamp}_{safe_path_name(dataset_name)}"
    else:
        save_dir = batch_save_root / safe_path_name(dataset_name)
    save_dir.mkdir(parents=True, exist_ok=True)
    opt.save_dir = str(save_dir)
    first_e, first_n = legacy.deg2utm(REGION_NAME, region_config, first_gt["lon"], first_gt["lat"])
    first_e, first_n, initial_prior = apply_initial_prior(first_e, first_n, initial_prior, revision_config)
    record_start(save_dir, dataset_name, revision_config, initial_gt, initial_prior, first_e, first_n)
    if not compact_mode:
        print(f"\n[BATCH][DATASET] {dataset_name} -> {save_dir}")

    frame_names = [path.stem for path in image_paths]
    frame_observations: dict[int, list[dict[str, Any]]] = {}
    uncorrected_frame_observations: dict[int, list[dict[str, Any]]] = {}
    window_summaries: list[dict[str, Any]] = []
    visualization_anchors: list[dict[str, Any]] = []
    states: list[WindowState] = []
    uncorrected_states: list[WindowState] = []
    # LY keeps the first accepted absolute prediction for every global frame
    # and fits later overlapping windows against that stable anchor set.
    ly_accepted_anchor_by_frame: dict[int, np.ndarray] = {}
    consecutive_anchor_rejections = 0
    pending_bev_rescue: dict[str, Any] | None = None
    first_window_height_scale_m_per_local: float | None = None
    first_window_height_only_scale_m_per_local: float | None = None
    sequence_metric_scale_multiplier = metric_scale_multiplier_for_dataset(dataset_name)
    sequence_metric_scale_log_variance = float(SEQUENTIAL_ANCHOR_SCALE_INITIAL_STD_LOG ** 2)
    sequence_uses_legacy_bev_orbit = False
    orbit_motion_diagnostics: dict[str, Any] = {
        "enabled": bool(ENABLE_ORBIT_LEGACY_BEV_PIPELINE),
        "reason": "awaiting_first_window",
        "orbit_like": False,
    }
    sequence_sequential_scale_filter_enabled = bool(SEQUENTIAL_ANCHOR_SCALE_FILTER_ENABLED)
    sequence_metric_scale_filter_active = not bool(sequence_sequential_scale_filter_enabled)
    sequence_metric_scale_warmup: list[dict[str, float]] = []

    starts = list(range(0, len(image_paths), VGGT_WINDOW_STRIDE))
    starts = [s for s in starts if len(image_paths) - s >= 2]
    if VGGT_MAX_WINDOWS > 0:
        starts = starts[:VGGT_MAX_WINDOWS]
    window_progress = tqdm(
        starts,
        desc=f"{dataset_name} windows",
        unit="window",
        leave=False,
        disable=not compact_mode,
    )
    for window_idx, start in enumerate(window_progress):
        window_started = time.perf_counter()
        outage_active = (int(revision_config.get("outage_start_window", 2)) <= window_idx
            < int(revision_config.get("outage_start_window", 2)) + int(revision_config.get("outage_windows", 0)))
        revision_scale_before = float(sequence_metric_scale_multiplier)
        end = min(start + VGGT_WINDOW_SIZE, len(image_paths))
        indices = list(range(start, end))
        paths = [image_paths[i] for i in indices]
        names = [frame_names[i] for i in indices]
        window_timing_row: dict[str, Any] = {
            "window_idx": int(window_idx),
            "start_idx": int(start),
            "end_idx": int(end),
            "frame_count": int(len(indices)),
        }
        frame_metadata: list[dict[str, float]] = []
        for global_idx, frame_name in zip(indices, names):
            row = gt_by_stem.get(Path(frame_name).stem)
            if row is None and 0 <= int(global_idx) < len(gt_df):
                row = gt_df.iloc[int(global_idx)]
            pitch_value = float(row["pitch"]) if row is not None else float("nan")
            rel_height_value = (
                float(row["rel_height"]) if row is not None else float("nan")
            )
            abs_height_value = (
                float(row["abs_height"]) if row is not None else float("nan")
            )
            # Perturb every frame after the sequence's first frame; all later
            # calculations continue through the existing frame_metadata path.
            if (
                ENABLE_FRAME_PITCH_HEIGHT_PERTURBATION
                and int(global_idx) > 0
            ):
                rng = np.random.default_rng(
                    int(GLOBAL_RANDOM_SEED) + 7919 * int(global_idx)
                )
                if np.isfinite(pitch_value) and PITCH_NOISE_MAX_ABS_DEG > 0.0:
                    pitch_value += float(
                        rng.uniform(-PITCH_NOISE_MAX_ABS_DEG, PITCH_NOISE_MAX_ABS_DEG)
                    )
                if np.isfinite(rel_height_value) and HEIGHT_NOISE_MAX_ABS_FRACTION > 0.0:
                    rel_height_value *= 1.0 + float(
                        rng.uniform(
                            -HEIGHT_NOISE_MAX_ABS_FRACTION,
                            HEIGHT_NOISE_MAX_ABS_FRACTION,
                        )
                    )
            pitch_value, rel_height_value, abs_height_value = apply_frame_bias(
                pitch_value, rel_height_value, abs_height_value, revision_config)
            frame_metadata.append({
                "pitch_deg": pitch_value,
                "rel_height_m": rel_height_value,
                "abs_height_m": abs_height_value,
            })
        window_dir = save_dir / "windows" / f"window_{window_idx:04d}_{start:04d}_{end - 1:04d}"
        if save_intermediate_outputs or save_all_visualizations:
            window_dir.mkdir(parents=True, exist_ok=True)
        if not compact_mode:
            print(f"\n[WINDOW {window_idx:04d}] frames={start}:{end} VGGT local reconstruction")
        stage_started = time.perf_counter()
        prediction = vggt_helpers.run_vggt_reconstruction(
            model=model,
            image_paths=paths,
            device=device,
            preprocess="pad",
            target_size=VGGT_TARGET_SIZE,
            conf_percentile=VGGT_CONF_PERCENTILE,
            max_points=VGGT_MAX_POINTS,
            seed=GLOBAL_RANDOM_SEED + window_idx,
            use_depth_unproject=VGGT_USE_DEPTH_UNPROJECT,
            fixed_source_intrinsics=(
                VGGT_FIXED_SOURCE_INTRINSICS
                if (VGGT_FIXED_SOURCE_INTRINSICS_ENABLED or VGGT_FIXED_K_TRACK_BA_ENABLED)
                else None
            ),
            fixed_k_track_ba=VGGT_FIXED_K_TRACK_BA_ENABLED,
            track_query_columns=VGGT_TRACK_BA_QUERY_COLUMNS,
            track_query_rows=VGGT_TRACK_BA_QUERY_ROWS,
        )
        record_stage_timing(
            stage_timings, "vggt_reconstruction", stage_started, window_timing_row
        )
        canonical_pitch_deg = (
            -float(frame_metadata[0]["pitch_deg"])
            if (
                ENABLE_LY_DIRECT_ANCHOR_PIPELINE
                and not sequence_uses_legacy_bev_orbit
                and not USE_VGGT_PITCH_HEIGHT
                and frame_metadata
            )
            else None
        )
        stage_started = time.perf_counter()
        geometry, plane_stats = build_ground_geometry(
            prediction,
            GLOBAL_RANDOM_SEED + window_idx,
            canonical_pitch_deg=canonical_pitch_deg,
        )
        record_stage_timing(
            stage_timings, "ground_geometry", stage_started, window_timing_row
        )
        if window_idx == 0:
            orbit_motion_diagnostics = classify_first_window_orbit_motion(geometry)
            sequence_uses_legacy_bev_orbit = bool(
                ENABLE_ORBIT_LEGACY_BEV_PIPELINE
                and orbit_motion_diagnostics.get("orbit_like", False)
            )
            # The legacy BEV branch did not canonicalize the point surface with
            # the LY pitch prior.  Rebuild only the first orbit window so the
            # selected branch uses that same surface convention from its start.
            if sequence_uses_legacy_bev_orbit and canonical_pitch_deg is not None:
                stage_started = time.perf_counter()
                geometry, plane_stats = build_ground_geometry(
                    prediction,
                    GLOBAL_RANDOM_SEED + window_idx,
                    canonical_pitch_deg=None,
                )
                record_stage_timing(
                    stage_timings, "ground_geometry_legacy_bev_rebuild", stage_started,
                    window_timing_row,
                )
                orbit_motion_diagnostics["legacy_bev_surface_rebuilt"] = True
            sequence_sequential_scale_filter_enabled = bool(
                sequence_uses_legacy_bev_orbit
                or SEQUENTIAL_ANCHOR_SCALE_FILTER_ENABLED
            )
            sequence_metric_scale_filter_active = not bool(
                sequence_sequential_scale_filter_enabled
            )
        window_timing_row.update({
            "orbit_legacy_bev_active": bool(sequence_uses_legacy_bev_orbit),
            "orbit_detector_reason": str(orbit_motion_diagnostics.get("reason", "")),
            "orbit_detector_angle_median_deg": orbit_motion_diagnostics.get(
                "perpendicular_angle_median_deg"
            ),
            "orbit_detector_support_ratio": orbit_motion_diagnostics.get("support_ratio"),
        })

        stage_started = time.perf_counter()
        if window_idx == 0:
            prior, prior_stats = sim2_from_first_gt(
                geometry,
                first_e,
                first_n,
                initial_prior["yaw"],
                initial_prior["rel_height"],
                metric_scale_multiplier=sequence_metric_scale_multiplier,
            )
            window_height_scale_m_per_local = float(prior_stats["scale_m_per_local"])
            first_window_height_scale_m_per_local = window_height_scale_m_per_local
            uncorrected_window_height_scale_m_per_local = window_height_scale_m_per_local
            first_window_height_only_scale_m_per_local = float(
                prior_stats["height_only_scale_m_per_local"]
            )
            height_scale_stats = {
                "source": "first_frame_gt_height",
                "scale_m_per_local": window_height_scale_m_per_local,
            }
            prior_stats.update({"source": "first_frame_gt", "accepted": True})
            uncorrected_matrix = prior.copy()
            uncorrected_prior_stats = dict(prior_stats)
            uncorrected_prior_stats["source"] = "first_frame_gt_no_satellite_anchor"
        else:
            if (
                first_window_height_scale_m_per_local is None
                or first_window_height_only_scale_m_per_local is None
            ):
                raise RuntimeError("First-window height scale was not initialized")
            # Causal update: this window sees scale observations only from
            # earlier anchors.  Existing anchored windows are never rescaled.
            window_height_scale_m_per_local = float(
                first_window_height_only_scale_m_per_local * sequence_metric_scale_multiplier
            )
            uncorrected_window_height_scale_m_per_local = float(first_window_height_scale_m_per_local)
            height_scale_stats = {
                "source": "first_window_height_scale_with_causal_anchor_filter",
                "first_frame_gt_rel_height_m": float(initial_prior["rel_height"]),
                "first_window_scale_m_per_local": float(first_window_height_scale_m_per_local),
                "first_window_height_only_scale_m_per_local": float(
                    first_window_height_only_scale_m_per_local
                ),
                "sequential_anchor_scale_multiplier": float(sequence_metric_scale_multiplier),
                "scale_m_per_local": float(window_height_scale_m_per_local),
                "assumption": "causal_anchor_scale_updates_only_affect_future_windows",
            }
            if VGGT_WINDOW_STITCH_MODE == 1:
                prior, prior_stats = prior_from_shared_last_pose(
                    geometry, indices, states[-1], window_height_scale_m_per_local
                )
                uncorrected_matrix, uncorrected_prior_stats = prior_from_shared_last_pose(
                    geometry,
                    indices,
                    uncorrected_states[-1],
                    uncorrected_window_height_scale_m_per_local,
                )
            elif VGGT_WINDOW_STITCH_MODE == 0:
                if ENABLE_LY_DIRECT_ANCHOR_PIPELINE and not sequence_uses_legacy_bev_orbit:
                    prior, prior_stats = prior_from_ly_accepted_anchor_map(
                        geometry, indices, ly_accepted_anchor_by_frame
                    )
                    if prior is None or not bool(prior_stats.get("accepted", False)):
                        fallback_reason = dict(prior_stats)
                        prior, prior_stats = prior_from_overlap(geometry, indices, states[-1])
                        prior_stats["ly_anchor_map_fallback"] = fallback_reason
                else:
                    prior, prior_stats = prior_from_overlap(geometry, indices, states[-1])
                uncorrected_matrix, uncorrected_prior_stats = prior_from_overlap(
                    geometry, indices, uncorrected_states[-1]
                )
            else:
                raise ValueError(
                    f"Unsupported VGGT_WINDOW_STITCH_MODE={VGGT_WINDOW_STITCH_MODE}; use 0 or 1"
                )
            if prior is None or not bool(prior_stats.get("accepted", False)):
                raise RuntimeError(
                    f"Window {window_idx} cannot inherit its corrected-window prior: {prior_stats}"
                )
            prior_stats["stitch_mode"] = int(VGGT_WINDOW_STITCH_MODE)
            if uncorrected_matrix is None or not bool(uncorrected_prior_stats.get("accepted", False)):
                raise RuntimeError(
                    f"Window {window_idx} cannot inherit its no-anchor prior: "
                    f"{uncorrected_prior_stats}"
                )
            uncorrected_prior_stats["stitch_mode"] = int(VGGT_WINDOW_STITCH_MODE)

        if not np.isfinite(window_height_scale_m_per_local) or window_height_scale_m_per_local <= 0.0:
            raise RuntimeError(f"Window {window_idx} height scale is invalid")
        record_stage_timing(
            stage_timings, "window_prior_and_stitch", stage_started, window_timing_row
        )

        camera_utm_before_anchor = apply_sim2(prior, geometry.camera_xy)
        camera_yaw_before_anchor = yaw_from_forward(prior, geometry.camera_forward_xy)
        uncorrected_camera_utm = apply_sim2(uncorrected_matrix, geometry.camera_xy)
        uncorrected_camera_yaw = yaw_from_forward(uncorrected_matrix, geometry.camera_forward_xy)
        prior_window_ypr = vggt_window_ypr(
            prediction.extrinsics,
            geometry,
            prior,
        )
        satellite_crop_prior = build_middle_frame_pitch_crop_prior(
            geometry,
            window_height_scale_m_per_local,
            camera_utm_before_anchor,
            prior_window_ypr,
            names,
        )

        if not outage_active:
            stage_started = time.perf_counter()
            if sequence_uses_legacy_bev_orbit:
                # This is intentionally the old BEV-only anchor route: no LY
                # candidate, no rescue status, and no dual-candidate arbitration.
                multiframe_candidate = None
                multiframe_anchor_stats = {
                    "enabled": False,
                    "accepted": False,
                    "reason": "skipped_by_orbit_legacy_bev_state",
                    "match_method": "ly_direct_skipped_for_orbit",
                }
            else:
                multiframe_candidate, multiframe_anchor_stats = estimate_multiframe_3d_utm_anchor(
                    legacy=legacy,
                    matcher=matcher,
                    prediction=prediction,
                    geometry=geometry,
                    window_idx=window_idx,
                    image_paths=paths,
                    frame_names=names,
                    prior=prior,
                    camera_utm_prior=camera_utm_before_anchor,
                    camera_yaw_prior=camera_yaw_before_anchor,
                    predicted_ypr=prior_window_ypr,
                    frame_metadata=frame_metadata,
                    height_scale_m_per_local=window_height_scale_m_per_local,
                    ref_map_full=ref_map_full,
                    region_config=region_config,
                    out_dir=window_dir,
                    save_visualizations=save_all_visualizations,
                )
            record_stage_timing(
                stage_timings, "direct_multiframe_anchor_matching", stage_started,
                window_timing_row,
            )
            direct_detail = multiframe_anchor_stats.get("all_yaw_attempt_timing", {})
            window_timing_row.update({
                "direct_yaw_attempt_count": int(direct_detail.get("attempt_count", 0)),
                "direct_minima_call_count": int(direct_detail.get("minima_call_count", 0)),
                "direct_minima_matching_sec": float(
                    direct_detail.get("minima_matching_sec", 0.0)
                ),
                "direct_raycast_surface_sec": float(
                    direct_detail.get("raycast_surface_sec", 0.0)
                ),
                "direct_similarity_ransac_sec": float(
                    direct_detail.get("similarity_ransac_sec", 0.0)
                ),
            })

            ly_gate_distance = multiframe_anchor_stats.get(
                "ly_overlap_position_gate_distance_m"
            )
            ly_large_innovation = bool(
                ly_gate_distance is not None
                and np.isfinite(float(ly_gate_distance))
                and float(ly_gate_distance) > float(MULTIFRAME_GATE_STRONG_DISTANCE_M)
            )
            bev_rescue_triggered = bool(
                not sequence_uses_legacy_bev_orbit
                and ENABLE_BEV_RESCUE_MODE
                and (
                    multiframe_candidate is None
                    or ly_large_innovation
                    or consecutive_anchor_rejections > 0
                )
            )
            run_bev_branch = bool(
                sequence_uses_legacy_bev_orbit
                or ENABLE_BEV_ANCHOR
                or bev_rescue_triggered
            )
            rescue_level = int(
                max(
                    consecutive_anchor_rejections,
                    1 if bev_rescue_triggered and multiframe_candidate is None else 0,
                )
            )
            bev_extra_margin_m = float(min(
                float(BEV_RESCUE_MAX_EXTRA_MARGIN_M),
                float(BEV_RESCUE_EXTRA_MARGIN_STEP_M) * rescue_level,
            )) if bev_rescue_triggered else 0.0
            bev_guided_ly_retry_requested = bool(
                ENABLE_BEV_GUIDED_LY_RETRY
                and not sequence_uses_legacy_bev_orbit
                and ENABLE_LY_DIRECT_ANCHOR_PIPELINE
                and ENABLE_MULTIFRAME_3D_UTM_ANCHOR
                and ENABLE_BEV_RESCUE_MODE
                and (
                    multiframe_candidate is None
                    or ly_large_innovation
                    or consecutive_anchor_rejections > 0
                )
            )
            if bev_guided_ly_retry_requested:
                bev_extra_margin_m = float(
                    max(bev_extra_margin_m, float(BEV_GUIDED_LY_EXTRA_MARGIN_M))
                )

            bev_meta: dict[str, Any] = {
                "enabled": bool(run_bev_branch),
                "rescue_triggered": bool(bev_rescue_triggered),
                "rescue_level": int(rescue_level),
                "rescue_extra_margin_m": float(bev_extra_margin_m),
                "bev_guided_ly_retry_requested": bool(bev_guided_ly_retry_requested),
            }
            bev_residual: np.ndarray | None = None
            bev_anchor_stats: dict[str, Any] = {
                "enabled": bool(run_bev_branch),
                "accepted": False,
                "reason": "not_triggered",
                "match_method": f"bev_{anchor_match_method}",
                "scale_observation_only": False,
                "rescue_triggered": bool(bev_rescue_triggered),
                "consecutive_anchor_rejections_before": int(
                    consecutive_anchor_rejections
                ),
                "rescue_extra_margin_m": float(bev_extra_margin_m),
                "bev_guided_ly_retry_requested": bool(bev_guided_ly_retry_requested),
            }
            stage_started = time.perf_counter()
            if run_bev_branch:
                bev, bev_mask, bev_meta = rasterize_prior_bev(
                    geometry, prediction.colors_rgb, prior, satellite_gsd
                )
                bev_meta["middle_frame_pitch_crop_prior"] = satellite_crop_prior
                bev_meta.update({
                    "enabled": True,
                    "rescue_triggered": bool(bev_rescue_triggered),
                    "rescue_level": int(rescue_level),
                    "rescue_extra_margin_m": float(bev_extra_margin_m),
                })
            record_stage_timing(
                stage_timings, "bev_rasterization", stage_started, window_timing_row
            )
            stage_started = time.perf_counter()
            use_template_bev_coarse = bool(
                run_bev_branch
                and template_module is not None
                and template_dinov2 is not None
                and (
                    anchor_match_method == "template"
                    or (
                        bev_guided_ly_retry_requested
                        and BEV_GUIDED_LY_USE_TEMPLATE_COARSE
                    )
                )
            )
            if use_template_bev_coarse:
                # The template optimizer needs temporary image files internally.
                # With the single visualization switch off, keep those files only
                # in an auto-cleaned temporary folder.
                if not save_all_visualizations:
                    with tempfile.TemporaryDirectory(prefix="vggt_template_") as temp_dir:
                        bev_residual, bev_anchor_stats = match_bev_anchor_template(
                            legacy, bev, bev_mask, bev_meta, ref_map_full, region_config,
                            Path(temp_dir), satellite_crop_prior=satellite_crop_prior,
                            template_module=template_module, dinov2_model=template_dinov2, device=device,
                            save_visualizations=False,
                            extra_margin_m=bev_extra_margin_m,
                        )
                else:
                    bev_residual, bev_anchor_stats = match_bev_anchor_template(
                        legacy,
                        bev,
                        bev_mask,
                        bev_meta,
                        ref_map_full,
                        region_config,
                        window_dir,
                        satellite_crop_prior=satellite_crop_prior,
                        template_module=template_module,
                        dinov2_model=template_dinov2,
                        device=device,
                        save_visualizations=True,
                        extra_margin_m=bev_extra_margin_m,
                    )
            elif run_bev_branch:
                bev_residual, bev_anchor_stats = match_bev_anchor(
                    legacy,
                    matcher,
                    bev,
                    bev_mask,
                    bev_meta,
                    ref_map_full,
                    region_config,
                    window_dir,
                    satellite_crop_prior=satellite_crop_prior,
                    save_visualizations=save_all_visualizations,
                    extra_margin_m=bev_extra_margin_m,
                )
            if run_bev_branch:
                bev_anchor_stats["bev_coarse_matcher"] = (
                    "template" if use_template_bev_coarse else "minima"
                )
                bev_anchor_stats["bev_guided_ly_use_template_coarse"] = bool(
                    BEV_GUIDED_LY_USE_TEMPLATE_COARSE
                )
            bev_anchor_stats.update({
                "rescue_triggered": bool(bev_rescue_triggered),
                "consecutive_anchor_rejections_before": int(
                    consecutive_anchor_rejections
                ),
                "rescue_extra_margin_m": float(bev_extra_margin_m),
                "bev_guided_ly_retry_requested": bool(bev_guided_ly_retry_requested),
            })
            record_stage_timing(
                stage_timings, "bev_anchor_matching", stage_started, window_timing_row
            )
            bev_guided_ly_stats: dict[str, Any] = {
                "enabled": bool(ENABLE_BEV_GUIDED_LY_RETRY),
                "requested": bool(bev_guided_ly_retry_requested),
                "executed": False,
                "accepted": False,
                "reason": "not_requested" if not bev_guided_ly_retry_requested else "not_executed",
                "bev_extra_margin_m": float(bev_extra_margin_m),
            }
            if (
                bev_guided_ly_retry_requested
                and bev_residual is not None
                and not bool(bev_anchor_stats.get("scale_observation_only", False))
                and matcher is not None
            ):
                bev_quality_ok = bool(bev_anchor_stats.get("accepted", False))
                bev_inliers = int(bev_anchor_stats.get("inlier_count", 0))
                bev_ratio = float(bev_anchor_stats.get("inlier_ratio", 0.0))
                bev_rmse = float(bev_anchor_stats.get("rmse", float("inf")))
                bev_scale = float(bev_anchor_stats.get("scale", 1.0))
                bev_scale_log = abs(math.log(max(bev_scale, 1e-12)))
                bev_quality_ok = bool(
                    bev_quality_ok
                    and bev_inliers >= int(BEV_GUIDED_LY_MIN_INLIERS)
                    and bev_ratio >= float(BEV_GUIDED_LY_MIN_INLIER_RATIO)
                    and bev_rmse <= float(BEV_GUIDED_LY_MAX_RMSE_M)
                    and bev_scale_log <= float(BEV_GUIDED_LY_MAX_SCALE_LOG)
                )
                bev_guided_ly_stats.update({
                    "bev_quality_ok": bool(bev_quality_ok),
                    "bev_inlier_count": int(bev_inliers),
                    "bev_inlier_ratio": float(bev_ratio),
                    "bev_rmse_m": float(bev_rmse) if np.isfinite(bev_rmse) else None,
                    "bev_scale": float(bev_scale),
                    "bev_scale_log_abs": float(bev_scale_log),
                    "min_bev_inliers": int(BEV_GUIDED_LY_MIN_INLIERS),
                    "min_bev_inlier_ratio": float(BEV_GUIDED_LY_MIN_INLIER_RATIO),
                    "max_bev_rmse_m": float(BEV_GUIDED_LY_MAX_RMSE_M),
                    "max_bev_scale_log": float(BEV_GUIDED_LY_MAX_SCALE_LOG),
                })
                if bev_quality_ok:
                    stage_started = time.perf_counter()
                    guided_prior = compose_sim2(bev_residual, prior)
                    guided_camera_utm = apply_sim2(guided_prior, geometry.camera_xy)
                    guided_camera_yaw = yaw_from_forward(
                        guided_prior, geometry.camera_forward_xy
                    )
                    guided_window_ypr = vggt_window_ypr(
                        prediction.extrinsics,
                        geometry,
                        guided_prior,
                    )
                    guided_satellite_crop_prior = build_middle_frame_pitch_crop_prior(
                        geometry,
                        window_height_scale_m_per_local,
                        guided_camera_utm,
                        guided_window_ypr,
                        names,
                    )
                    guided_candidate, guided_stats = estimate_multiframe_3d_utm_anchor(
                        legacy=legacy,
                        matcher=matcher,
                        prediction=prediction,
                        geometry=geometry,
                        window_idx=window_idx,
                        image_paths=paths,
                        frame_names=names,
                        prior=guided_prior,
                        camera_utm_prior=guided_camera_utm,
                        camera_yaw_prior=guided_camera_yaw,
                        predicted_ypr=guided_window_ypr,
                        frame_metadata=frame_metadata,
                        height_scale_m_per_local=window_height_scale_m_per_local,
                        ref_map_full=ref_map_full,
                        region_config=region_config,
                        out_dir=window_dir / "bev_guided_ly_retry",
                        save_visualizations=save_all_visualizations,
                    )
                    guided_detail = guided_stats.get("all_yaw_attempt_timing", {})
                    record_stage_timing(
                        stage_timings,
                        "bev_guided_direct_multiframe_anchor_matching",
                        stage_started,
                        window_timing_row,
                    )
                    window_timing_row.update({
                        "bev_guided_direct_yaw_attempt_count": int(
                            guided_detail.get("attempt_count", 0)
                        ),
                        "bev_guided_direct_minima_call_count": int(
                            guided_detail.get("minima_call_count", 0)
                        ),
                        "bev_guided_direct_minima_matching_sec": float(
                            guided_detail.get("minima_matching_sec", 0.0)
                        ),
                        "bev_guided_direct_raycast_surface_sec": float(
                            guided_detail.get("raycast_surface_sec", 0.0)
                        ),
                        "bev_guided_direct_similarity_ransac_sec": float(
                            guided_detail.get("similarity_ransac_sec", 0.0)
                        ),
                    })
                    bev_guided_ly_stats.update({
                        "executed": True,
                        "accepted": bool(guided_candidate is not None),
                        "reason": str(guided_stats.get("reason", "")),
                        "inlier_count": int(guided_stats.get("inlier_count", 0)),
                        "inlier_ratio": float(guided_stats.get("inlier_ratio", 0.0)),
                        "rmse_m": guided_stats.get("rmse"),
                        "scale": guided_stats.get("scale"),
                        "guided_satellite_crop_prior": guided_satellite_crop_prior,
                    })
                    if guided_candidate is not None:
                        multiframe_candidate = guided_candidate
                        multiframe_anchor_stats = guided_stats
                        multiframe_anchor_stats["bev_guided_ly_retry_used"] = True
                        multiframe_anchor_stats["bev_guided_from_bev_anchor"] = {
                            "inlier_count": int(bev_inliers),
                            "inlier_ratio": float(bev_ratio),
                            "rmse_m": float(bev_rmse) if np.isfinite(bev_rmse) else None,
                            "scale": float(bev_scale),
                            "extra_margin_m": float(bev_extra_margin_m),
                        }
                        satellite_crop_prior = guided_satellite_crop_prior
                        bev_meta["middle_frame_pitch_crop_prior"] = satellite_crop_prior
                        bev_guided_ly_stats["reason"] = "accepted_replaced_direct_ly"
                else:
                    bev_guided_ly_stats["reason"] = "bev_quality_gate_failed"
            elif bev_guided_ly_retry_requested:
                if bev_residual is None:
                    bev_guided_ly_stats["reason"] = "no_accepted_bev_residual"
                elif bool(bev_anchor_stats.get("scale_observation_only", False)):
                    bev_guided_ly_stats["reason"] = "bev_scale_observation_only"
                elif matcher is None:
                    bev_guided_ly_stats["reason"] = "requires_minima_matcher"
            bev_anchor_stats["bev_guided_ly_retry"] = bev_guided_ly_stats
            multiframe_anchor_stats.setdefault(
                "bev_guided_ly_retry", bev_guided_ly_stats
            )
            if (
                bev_guided_ly_retry_requested
                and BEV_GUIDED_LY_USE_TEMPLATE_COARSE
                and not bool(bev_guided_ly_stats.get("accepted", False))
                and not bool(ENABLE_BEV_ANCHOR)
            ):
                bev_residual = None
                bev_anchor_stats["accepted"] = False
                bev_anchor_stats["reason"] = (
                    "bev_guided_ly_retry_failed_suppress_bev_only"
                )
                bev_anchor_stats["bev_only_suppressed_without_guided_ly"] = True
            # Count the current missing LY candidate when deciding whether the
            # sequence is lost.  With a threshold of two, the second consecutive
            # LY failure can therefore confirm (but cannot originate) a BEV rescue.
            effective_rejection_count = int(consecutive_anchor_rejections)
            if multiframe_candidate is None:
                effective_rejection_count += 1
            bev_rescue_lost_mode = bool(
                not sequence_uses_legacy_bev_orbit
                and ENABLE_BEV_RESCUE_MODE
                and effective_rejection_count
                >= int(BEV_RESCUE_LOST_AFTER_REJECTIONS)
            )
            bev_anchor_stats["bev_rescue_lost_mode"] = bool(bev_rescue_lost_mode)
            multiframe_anchor_stats["bev_rescue_lost_mode"] = bool(
                bev_rescue_lost_mode
            )
            temporal_confirmation: dict[str, Any] = {
                "enabled": bool(ENABLE_BEV_RESCUE_TEMPORAL_CONFIRMATION),
                "status": "disabled",
                "confirmed": False,
                "pending_before": bool(pending_bev_rescue is not None),
                "pending_after": bool(pending_bev_rescue is not None),
            }
            if (
                not sequence_uses_legacy_bev_orbit
                and
                ENABLE_BEV_RESCUE_TEMPORAL_CONFIRMATION
                and ENABLE_BEV_RESCUE_MODE
                and not ENABLE_BEV_ANCHOR
            ):
                temporal_confirmation["status"] = "not_applicable"
                if multiframe_candidate is not None:
                    # LY has recovered.  It is safer and cheaper to discard any
                    # uncommitted BEV-only hypothesis than to carry stale evidence.
                    temporal_confirmation["status"] = (
                        "ly_available_pending_cleared"
                        if pending_bev_rescue is not None
                        else "ly_available"
                    )
                    pending_bev_rescue = None
                elif (
                    bev_residual is not None
                    and not bool(bev_anchor_stats.get("scale_observation_only", False))
                ):
                    current_bev_snapshot = make_bev_rescue_snapshot(
                        window_idx=window_idx,
                        frame_indices=indices,
                        geometry=geometry,
                        prior=prior,
                        bev_residual=bev_residual,
                    )
                    pending_age = (
                        int(window_idx) - int(pending_bev_rescue.get("window_idx", -1))
                        if pending_bev_rescue is not None
                        else None
                    )
                    if (
                        pending_bev_rescue is not None
                        and pending_age is not None
                        and 0 < pending_age <= int(BEV_RESCUE_PENDING_MAX_AGE_WINDOWS)
                    ):
                        temporal_confirmation = compare_bev_rescue_snapshots(
                            pending_bev_rescue,
                            current_bev_snapshot,
                        )
                        temporal_confirmation["enabled"] = True
                        temporal_confirmation["pending_before"] = True
                        if (
                            bool(temporal_confirmation.get("confirmed", False))
                            and bev_rescue_lost_mode
                        ):
                            temporal_confirmation["status"] = "confirmed_and_lost"
                            bev_anchor_stats["bev_rescue_temporal_confirmed"] = True
                            pending_bev_rescue = None
                        else:
                            temporal_confirmation["status"] = (
                                "confirmed_waiting_for_lost"
                                if temporal_confirmation.get("confirmed", False)
                                else str(temporal_confirmation.get("reason", "disagreed"))
                            )
                            # A disagreement starts a fresh consecutive-evidence
                            # run from the current, still uncommitted hypothesis.
                            pending_bev_rescue = current_bev_snapshot
                    else:
                        temporal_confirmation.update({
                            "status": (
                                "pending_expired_replaced"
                                if pending_bev_rescue is not None
                                else "pending_created"
                            ),
                            "confirmed": False,
                            "previous_window_idx": (
                                int(pending_bev_rescue.get("window_idx", -1))
                                if pending_bev_rescue is not None
                                else None
                            ),
                            "current_window_idx": int(window_idx),
                            "window_age": pending_age,
                        })
                        pending_bev_rescue = current_bev_snapshot
                elif pending_bev_rescue is not None:
                    pending_age = int(window_idx) - int(
                        pending_bev_rescue.get("window_idx", -1)
                    )
                    if pending_age > int(BEV_RESCUE_PENDING_MAX_AGE_WINDOWS):
                        pending_bev_rescue = None
                        temporal_confirmation["status"] = "pending_expired_no_bev_candidate"
                    else:
                        temporal_confirmation["status"] = "pending_retained_no_bev_candidate"
                        temporal_confirmation["window_age"] = int(pending_age)
                else:
                    temporal_confirmation["status"] = "no_usable_bev_candidate"
                temporal_confirmation["pending_after"] = bool(
                    pending_bev_rescue is not None
                )
            bev_anchor_stats["bev_rescue_temporal_confirmation"] = temporal_confirmation
            bev_anchor_stats.setdefault("bev_rescue_temporal_confirmed", False)
            stage_started = time.perf_counter()
            if sequence_uses_legacy_bev_orbit:
                # Equivalent to copy 34's direct BEV output: pass its residual to
                # the legacy pose/scale stage below without LY fusion or rescue.
                residual = bev_residual
                anchor_stats = dict(bev_anchor_stats)
                anchor_stats["dual_anchor_fusion"] = {
                    "enabled": False,
                    "decision": "orbit_legacy_bev_only",
                    "bev": bev_anchor_stats,
                    "multiframe": multiframe_anchor_stats,
                }
                anchor_stats["match_method"] = "orbit_legacy_bev_minima"
            else:
                # BEV is only a coarse prior for this retry path.  Once LY has
                # verified the recentered crop, its geometry is the sole pose
                # observation; do not blend the coarse BEV residual back in.
                bev_guided_ly_only_final = bool(
                    bev_guided_ly_stats.get("accepted", False)
                    and multiframe_anchor_stats.get("bev_guided_ly_retry_used", False)
                    and not ENABLE_BEV_ANCHOR
                )
                residual, anchor_stats = fuse_bev_and_multiframe_candidates(
                    prior=prior,
                    pivot_local_xy=geometry.camera_xy[len(indices) // 2],
                    bev_residual=None if bev_guided_ly_only_final else bev_residual,
                    bev_stats=bev_anchor_stats,
                    multiframe_candidate=multiframe_candidate,
                    multiframe_stats=multiframe_anchor_stats,
                )
                if bev_guided_ly_only_final:
                    fusion = anchor_stats.setdefault("dual_anchor_fusion", {})
                    fusion.update({
                        "decision": "bev_guided_ly_only",
                        "bev_guided_ly_only_final": True,
                        "bev_excluded_from_final_fusion": True,
                        "bev": bev_anchor_stats,
                        "multiframe": multiframe_anchor_stats,
                    })
                    anchor_stats["dual_anchor_decision"] = "bev_guided_ly_only"
        else:
            # No map matching, BEV rasterization, rescue, or candidate fusion executes.
            residual = None
            multiframe_anchor_stats = {"accepted": False, "reason": "controlled_anchor_outage"}
            bev_meta = {"enabled": False, "reason": "controlled_anchor_outage"}
            bev_guided_ly_stats = {"executed": False, "accepted": False, "reason": "controlled_anchor_outage"}
            bev_rescue_triggered = False
            bev_rescue_lost_mode = False
            bev_extra_margin_m = 0.0
            pending_bev_rescue = None
            temporal_confirmation = {"status": "cleared_by_controlled_outage", "pending_after": False}
            anchor_stats = {"accepted": False, "reason": "controlled_anchor_outage",
                            "scale_observation_only": False, "controlled_outage": True}
            stage_started = time.perf_counter()
        scale_observation_only = bool(anchor_stats.get("scale_observation_only", False))
        anchor_accepted = bool(residual is not None and not scale_observation_only)
        anchor_stats["scale_observation_only"] = scale_observation_only
        rescue_fusion = anchor_stats.get("dual_anchor_fusion", {})
        rescue_consensus = rescue_fusion.get("bev_rescue_consensus", {})
        rescue_decision = str(rescue_fusion.get("decision", ""))
        bev_rescue_relocalized = bool(
            anchor_accepted
            and bev_rescue_triggered
            and (
                bool(multiframe_anchor_stats.get("bev_guided_ly_retry_used", False))
                or
                bool(rescue_consensus.get("activated", False))
                or rescue_decision in {
                    "bev_rescue_lost_relocalization",
                    "bev_rescue_temporally_confirmed_relocalization",
                    "bev_rescue_consensus_weighted_fusion",
                    "conflict_selected_bev",
                }
            )
        )
        if (
            anchor_accepted
            and bool(rescue_consensus.get("activated", False))
            and pending_bev_rescue is not None
        ):
            pending_bev_rescue = None
            temporal_confirmation["status"] = "same_window_consensus_pending_cleared"
            temporal_confirmation["pending_after"] = False
        anchor_stats["bev_rescue"] = {
            "enabled": bool(ENABLE_BEV_RESCUE_MODE),
            "triggered": bool(bev_rescue_triggered),
            "lost_mode": bool(bev_rescue_lost_mode),
            "consecutive_rejections_before": int(consecutive_anchor_rejections),
            "extra_margin_m": float(bev_extra_margin_m),
            "relocalized": bool(bev_rescue_relocalized),
            "decision": rescue_decision,
            "guided_ly_retry": bev_guided_ly_stats,
            "temporal_confirmation": temporal_confirmation,
        }
        window_timing_row.update({
            "bev_rescue_triggered": bool(bev_rescue_triggered),
            "bev_rescue_lost_mode": bool(bev_rescue_lost_mode),
            "bev_rescue_relocalized": bool(bev_rescue_relocalized),
            "bev_rescue_extra_margin_m": float(bev_extra_margin_m),
            "bev_guided_ly_retry_requested": bool(
                bev_guided_ly_stats.get("requested", False)
            ),
            "bev_guided_ly_retry_executed": bool(
                bev_guided_ly_stats.get("executed", False)
            ),
            "bev_guided_ly_retry_accepted": bool(
                bev_guided_ly_stats.get("accepted", False)
            ),
            "bev_rescue_temporal_confirmed": bool(
                temporal_confirmation.get("confirmed", False)
                and temporal_confirmation.get("status") == "confirmed_and_lost"
            ),
        })
        # The LY-style direct branch already performs its overlap-position gate
        # before returning a candidate.  Applying the legacy yaw/trajectory
        # continuity gates again would reject a transform LY itself accepts.
        method_gate_enabled = bool(
            ANCHOR_CONTINUITY_GATE_ENABLED
            and (not ENABLE_LY_DIRECT_ANCHOR_PIPELINE or sequence_uses_legacy_bev_orbit)
        )
        if anchor_match_method == "template":
            method_gate_enabled = method_gate_enabled and bool(TEMPLATE_ANCHOR_CONTINUITY_GATE_ENABLED)
        else:
            method_gate_enabled = method_gate_enabled and bool(MINIMA_ANCHOR_CONTINUITY_GATE_ENABLED)
        anchor_stats["continuity_gate_enabled"] = bool(method_gate_enabled)
        anchor_stats["continuity_gate_method"] = str(anchor_match_method)
        anchor_stats["position_innovation_warning_threshold_m"] = float(
            ANCHOR_LARGE_POSITION_INNOVATION_M
        )
        anchor_stats["large_position_innovation_blend"] = float(
            ANCHOR_LARGE_POSITION_INNOVATION_BLEND
        )
        anchor_stats["continuity_gate_yaw_threshold_deg"] = float(ANCHOR_MAX_YAW_INNOVATION_DEG)
        center_local_idx_for_gate = len(indices) // 2
        center_global_idx_for_gate = int(indices[center_local_idx_for_gate])
        center_frame_name_for_gate = str(names[center_local_idx_for_gate])
        pose_pivot_utm = np.asarray(
            camera_utm_before_anchor[center_local_idx_for_gate], dtype=np.float64
        )
        apply_satellite_yaw = bool(
            True if (ENABLE_LY_DIRECT_ANCHOR_PIPELINE and not sequence_uses_legacy_bev_orbit)
            else ANCHOR_APPLY_SATELLITE_YAW
        )
        apply_satellite_scale = bool(
            True if (ENABLE_LY_DIRECT_ANCHOR_PIPELINE and not sequence_uses_legacy_bev_orbit)
            else ANCHOR_APPLY_SATELLITE_SCALE
        )
        if sequence_sequential_scale_filter_enabled:
            # The raw scale remains an observation, but must not also alter
            # this window's Sim(2); that would double-apply the correction.
            apply_satellite_scale = False
        anchor_stats["sequential_anchor_scale_multiplier_before"] = float(
            sequence_metric_scale_multiplier
        )
        anchor_stats["sequential_anchor_scale_filter_enabled"] = bool(
            sequence_sequential_scale_filter_enabled
        )
        if residual is not None:
            raw_scale, raw_yaw_deg = sim2_scale_yaw(residual)
            scale_history = accepted_anchor_component_history(
                states,
                "satellite_raw_scale",
                int(ANCHOR_COMPONENT_CONSENSUS_MIN_HISTORY),
            )
            yaw_history = accepted_anchor_component_history(
                states,
                "satellite_raw_yaw_deg",
                int(ANCHOR_COMPONENT_CONSENSUS_MIN_HISTORY),
            )
            scale_consistent, scale_reference, scale_deviation = component_consensus(
                raw_scale,
                scale_history,
                int(ANCHOR_COMPONENT_CONSENSUS_MIN_HISTORY),
                float(ANCHOR_SCALE_CONSENSUS_REL_TOLERANCE),
            )
            yaw_consistent, yaw_reference, yaw_deviation = component_consensus(
                raw_yaw_deg,
                yaw_history,
                int(ANCHOR_COMPONENT_CONSENSUS_MIN_HISTORY),
                float(ANCHOR_YAW_CONSENSUS_DEG),
                circular=True,
            )
            if ANCHOR_ROBUST_COMPONENT_FUSION and (
                not ENABLE_LY_DIRECT_ANCHOR_PIPELINE or sequence_uses_legacy_bev_orbit
            ):
                apply_satellite_scale = apply_satellite_scale and scale_consistent
                apply_satellite_yaw = (
                    apply_satellite_yaw
                    and yaw_consistent
                    and abs(float(raw_yaw_deg)) <= float(ANCHOR_MAX_APPLIED_YAW_DEG)
                )
            if scale_observation_only:
                # Keep this match out of the current pose entirely.  Its raw
                # Sim(2) scale is evidence for future-window metric scale.
                apply_satellite_scale = False
                apply_satellite_yaw = False
                residual_for_pose = None
                applied_scale, applied_yaw_deg = 1.0, 0.0
            else:
                residual_for_pose = satellite_residual_for_pose(
                    residual,
                    pose_pivot_utm,
                    apply_yaw=apply_satellite_yaw,
                    apply_scale=apply_satellite_scale,
                )
                applied_scale, applied_yaw_deg = sim2_scale_yaw(residual_for_pose)
            anchor_stats.update({
                "satellite_raw_scale": float(raw_scale),
                "satellite_raw_yaw_deg": float(raw_yaw_deg),
                "satellite_applied_scale": float(applied_scale),
                "satellite_applied_yaw_deg": float(applied_yaw_deg),
                "satellite_apply_yaw": bool(apply_satellite_yaw),
                "satellite_apply_scale": bool(apply_satellite_scale),
                "robust_component_fusion_enabled": bool(ANCHOR_ROBUST_COMPONENT_FUSION),
                "scale_consensus_history": [float(value) for value in scale_history],
                "scale_consensus_reference": scale_reference,
                "scale_consensus_relative_deviation": scale_deviation,
                "scale_consensus_passed": bool(scale_consistent),
                "yaw_consensus_history_deg": [float(value) for value in yaw_history],
                "yaw_consensus_reference_deg": yaw_reference,
                "yaw_consensus_deviation_deg": yaw_deviation,
                "yaw_consensus_passed": bool(yaw_consistent),
            })
            suppressed_components = []
            if ANCHOR_APPLY_SATELLITE_SCALE and not apply_satellite_scale:
                suppressed_components.append("scale")
            if ANCHOR_APPLY_SATELLITE_YAW and not apply_satellite_yaw:
                suppressed_components.append("yaw")
            anchor_stats["satellite_suppressed_components"] = suppressed_components
        else:
            residual_for_pose = None
        candidate_matrix = compose_sim2(residual_for_pose, prior) if residual_for_pose is not None else None
        gt_center_row = gt_by_stem.get(Path(center_frame_name_for_gate).stem)
        gt_center_source = "filename"
        if gt_center_row is None and 0 <= center_global_idx_for_gate < len(gt_df):
            gt_center_row = gt_df.iloc[center_global_idx_for_gate]
            gt_center_source = "row_index_fallback"
        anchor_stats["gt_pitch_backprojection_enabled"] = bool(
            USE_GT_PITCH_FOR_ANCHOR_BACKPROJECTION
        )
        anchor_stats["gt_height_backprojection_enabled"] = bool(
            USE_GT_HEIGHT_FOR_ANCHOR_BACKPROJECTION
        )
        if (
            (USE_GT_PITCH_FOR_ANCHOR_BACKPROJECTION or USE_GT_HEIGHT_FOR_ANCHOR_BACKPROJECTION)
            and residual_for_pose is not None
            and candidate_matrix is not None
            and gt_center_row is not None
        ):
            target_camera, pitch_backprojection = camera_target_from_ground_anchor_with_pitch(
                residual_for_pose,
                satellite_crop_prior,
                (
                    float(frame_metadata[center_local_idx_for_gate]["pitch_deg"])
                    if USE_GT_PITCH_FOR_ANCHOR_BACKPROJECTION
                    else float(satellite_crop_prior["pred_pitch_deg"])
                ),
                (
                    float(frame_metadata[center_local_idx_for_gate]["rel_height_m"])
                    if USE_GT_HEIGHT_FOR_ANCHOR_BACKPROJECTION
                    else None
                ),
            )
            anchor_stats["gt_pitch_backprojection"] = pitch_backprojection
            if target_camera is not None:
                candidate_matrix = candidate_matrix.copy()
                candidate_matrix[:, 2] = (
                    np.asarray(target_camera, dtype=np.float64)
                    - candidate_matrix[:, :2] @ geometry.camera_xy[center_local_idx_for_gate]
                )
                anchor_stats["gt_pitch_backprojection_target_camera_utm"] = (
                    np.asarray(target_camera, dtype=np.float64).tolist()
                )
            else:
                anchor_stats["gt_pitch_backprojection_skipped"] = True
        elif USE_GT_PITCH_FOR_ANCHOR_BACKPROJECTION or USE_GT_HEIGHT_FOR_ANCHOR_BACKPROJECTION:
            anchor_stats["gt_pitch_backprojection_skipped"] = True
        prior_center = apply_sim2(prior, geometry.camera_xy[[center_local_idx_for_gate]])[0]
        candidate_center = (
            apply_sim2(candidate_matrix, geometry.camera_xy[[center_local_idx_for_gate]])[0]
            if candidate_matrix is not None
            else None
        )
        anchor_stats["prior_center_utm"] = [float(prior_center[0]), float(prior_center[1])]
        anchor_stats["candidate_center_utm"] = (
            [float(candidate_center[0]), float(candidate_center[1])]
            if candidate_center is not None
            else None
        )
        anchor_stats["gt_center_frame"] = center_frame_name_for_gate
        try:
            if gt_center_row is None:
                raise ValueError("missing GT row")
            gt_e, gt_n = legacy.deg2utm(
                REGION_NAME,
                region_config,
                float(gt_center_row["lon"]),
                float(gt_center_row["lat"]),
            )
            gt_center = np.array([float(gt_e), float(gt_n)], dtype=np.float64)
            prior_gt_error = float(np.linalg.norm(prior_center - gt_center))
            candidate_gt_error = (
                float(np.linalg.norm(candidate_center - gt_center))
                if candidate_center is not None
                else None
            )
            anchor_stats.update({
                "gt_center_utm": [float(gt_center[0]), float(gt_center[1])],
                "gt_center_source": gt_center_source,
                "prior_center_to_gt_m": prior_gt_error,
                "candidate_center_to_gt_m": candidate_gt_error,
                "candidate_gt_diagnostic": (
                    "candidate_closer_to_gt"
                    if candidate_gt_error is not None and candidate_gt_error < prior_gt_error
                    else "prior_closer_to_gt"
                    if candidate_gt_error is not None
                    else "no_satellite_candidate"
                ),
            })
        except (KeyError, TypeError, ValueError) as exc:
            anchor_stats.update({
                "gt_center_utm": None,
                "gt_center_source": "unavailable",
                "gt_center_diagnostic_error": str(exc),
            })
        large_position_innovation = False
        large_yaw_innovation = False
        if residual_for_pose is not None and candidate_matrix is not None:
            innovation = float(np.linalg.norm(candidate_center - prior_center))
            _, residual_yaw = sim2_scale_yaw(residual)
            anchor_stats["position_innovation_m"] = innovation
            anchor_stats["yaw_innovation_deg"] = residual_yaw
            large_position_innovation = bool(
                innovation > float(ANCHOR_LARGE_POSITION_INNOVATION_M)
            )
            anchor_stats["large_position_innovation"] = large_position_innovation
            if large_position_innovation:
                anchor_stats["position_innovation_warning"] = "large_position_innovation"
            large_yaw_innovation = bool(
                apply_satellite_yaw
                and abs(residual_yaw) > float(ANCHOR_MAX_YAW_INNOVATION_DEG)
            )
            anchor_stats["large_yaw_innovation"] = large_yaw_innovation
            if (
                method_gate_enabled
                and ANCHOR_YAW_INNOVATION_HARD_REJECT_ENABLED
                and large_yaw_innovation
            ):
                if ENABLE_DUAL_ANCHOR_FUSION and not sequence_uses_legacy_bev_orbit:
                    # Innovation against a drifting prior is not evidence that a
                    # geometrically supported satellite observation is wrong.
                    # Keep it, but apply it conservatively below.
                    anchor_stats["yaw_innovation_warning"] = "large_yaw_innovation_softened"
                    anchor_stats["continuity_gate_softened_by_dual_anchor"] = True
                else:
                    anchor_accepted = False
                    anchor_stats["accepted"] = False
                    anchor_stats["reason"] = "yaw_innovation_too_large"
            if not method_gate_enabled or not apply_satellite_yaw:
                anchor_stats["continuity_gate_skipped"] = True
        elif scale_observation_only:
            anchor_stats["continuity_gate_skipped"] = True
            anchor_stats["continuity_gate_skip_reason"] = "scale_observation_only"

        extrapolation_prediction = predict_window_center_from_history(
            states,
            float(indices[center_local_idx_for_gate]),
            ANCHOR_EXTRAPOLATION_HISTORY,
            ANCHOR_EXTRAPOLATION_MIN_HISTORY,
        )
        anchor_stats["extrapolation_gate_enabled"] = bool(ANCHOR_EXTRAPOLATION_GATE_ENABLED)
        anchor_stats["extrapolation_gate_position_threshold_m"] = float(
            ANCHOR_EXTRAPOLATION_MAX_POSITION_ERROR_M
        )
        anchor_stats["extrapolation_gate_yaw_threshold_deg"] = float(
            ANCHOR_EXTRAPOLATION_MAX_YAW_ERROR_DEG
        )
        anchor_stats["extrapolation_history_required"] = int(ANCHOR_EXTRAPOLATION_MIN_HISTORY)
        if residual is not None and candidate_matrix is not None and extrapolation_prediction is not None:
            candidate_yaw = float(
                yaw_from_forward(
                    candidate_matrix,
                    geometry.camera_forward_xy[[center_local_idx_for_gate]],
                )[0]
            )
            predicted_center = np.asarray(
                extrapolation_prediction["predicted_center_utm"],
                dtype=np.float64,
            )
            predicted_yaw = float(extrapolation_prediction["predicted_yaw_deg"])
            extrap_pos_error = float(np.linalg.norm(candidate_center - predicted_center))
            extrap_yaw_error = abs(wrap_deg(candidate_yaw - predicted_yaw))
            anchor_stats.update({
                "extrapolation_gate_skipped": False,
                "extrapolation_mode": extrapolation_prediction["mode"],
                "extrapolation_history_count": int(extrapolation_prediction["history_count"]),
                "extrapolation_history_window_indices": extrapolation_prediction["history_window_indices"],
                "extrapolated_center_utm": extrapolation_prediction["predicted_center_utm"],
                "extrapolated_yaw_deg": float(predicted_yaw),
                "candidate_yaw_deg": float(candidate_yaw),
                "extrapolated_position_error_m": extrap_pos_error,
                "extrapolated_yaw_error_deg": extrap_yaw_error,
            })
            if (
                anchor_accepted
                and ANCHOR_EXTRAPOLATION_GATE_ENABLED
                and (not ENABLE_LY_DIRECT_ANCHOR_PIPELINE or sequence_uses_legacy_bev_orbit)
                and extrap_pos_error > ANCHOR_EXTRAPOLATION_MAX_POSITION_ERROR_M
            ):
                anchor_accepted = False
                anchor_stats["accepted"] = False
                anchor_stats["reason"] = "extrapolated_position_error_too_large"
            elif (
                anchor_accepted
                and ANCHOR_EXTRAPOLATION_GATE_ENABLED
                and (not ENABLE_LY_DIRECT_ANCHOR_PIPELINE or sequence_uses_legacy_bev_orbit)
                and extrap_yaw_error > ANCHOR_EXTRAPOLATION_MAX_YAW_ERROR_DEG
            ):
                anchor_accepted = False
                anchor_stats["accepted"] = False
                anchor_stats["reason"] = "extrapolated_yaw_error_too_large"
        elif residual is not None:
            anchor_stats["extrapolation_gate_skipped"] = True
            anchor_stats["extrapolation_skip_reason"] = (
                "not_enough_history" if extrapolation_prediction is None else "no_candidate_matrix"
            )

        scale_filter_has_observation = bool(
            not outage_active and sequence_sequential_scale_filter_enabled
            and residual is not None
            and (anchor_accepted or scale_observation_only)
        )
        if scale_filter_has_observation and not sequence_metric_scale_filter_active:
            warmup_observation = sequential_scale_warmup_observation(
                float(raw_scale),
                float(anchor_stats.get("inlier_ratio", 0.0)),
                float(anchor_stats.get("inlier_count", 0.0)),
                float(anchor_stats.get("rmse", float("nan"))),
            )
            if warmup_observation is None:
                sequence_metric_scale_warmup = []
                scale_filter_stats = {
                    "enabled": True,
                    "activated": False,
                    "reason": "warmup_anchor_not_high_quality_or_not_scale_informative",
                    "multiplier_before": float(sequence_metric_scale_multiplier),
                    "warmup_count": 0,
                }
            else:
                sequence_metric_scale_warmup.append(warmup_observation)
                sequence_metric_scale_warmup = sequence_metric_scale_warmup[
                    -int(SEQUENTIAL_ANCHOR_SCALE_WARMUP_REQUIRED):
                ]
                warmup_logs = np.asarray(
                    [item["log_scale"] for item in sequence_metric_scale_warmup],
                    dtype=np.float64,
                )
                same_direction = bool(np.all(warmup_logs > 0.0) or np.all(warmup_logs < 0.0))
                log_spread = float(np.ptp(warmup_logs)) if len(warmup_logs) > 1 else float("nan")
                ready = bool(
                    len(sequence_metric_scale_warmup) >= int(SEQUENTIAL_ANCHOR_SCALE_WARMUP_REQUIRED)
                    and same_direction
                    and log_spread <= float(SEQUENTIAL_ANCHOR_SCALE_WARMUP_MAX_LOG_SPREAD)
                )
                if ready:
                    (
                        sequence_metric_scale_multiplier,
                        sequence_metric_scale_log_variance,
                        scale_filter_stats,
                    ) = bootstrap_sequential_anchor_scale(
                        sequence_metric_scale_multiplier,
                        sequence_metric_scale_warmup,
                    )
                    sequence_metric_scale_filter_active = True
                else:
                    if len(sequence_metric_scale_warmup) >= int(SEQUENTIAL_ANCHOR_SCALE_WARMUP_REQUIRED):
                        # A contradictory third observation starts a fresh
                        # consecutive-evidence run rather than mixing regimes.
                        sequence_metric_scale_warmup = [warmup_observation]
                    scale_filter_stats = {
                        "enabled": True,
                        "activated": False,
                        "reason": "collecting_consistent_scale_warmup",
                        "multiplier_before": float(sequence_metric_scale_multiplier),
                        "warmup_count": int(len(sequence_metric_scale_warmup)),
                        "same_direction": same_direction,
                        "log_spread": log_spread,
                    }
        elif scale_filter_has_observation:
            (
                sequence_metric_scale_multiplier,
                sequence_metric_scale_log_variance,
                scale_filter_stats,
            ) = update_sequential_anchor_scale(
                sequence_metric_scale_multiplier,
                sequence_metric_scale_log_variance,
                float(raw_scale),
                float(anchor_stats.get("inlier_ratio", 0.0)),
                float(anchor_stats.get("inlier_count", 0.0)),
                float(anchor_stats.get("rmse", float("nan"))),
                enabled=sequence_sequential_scale_filter_enabled,
            )
        else:
            scale_filter_stats = {
                "enabled": bool(sequence_sequential_scale_filter_enabled),
                "reason": "no_usable_scale_observation",
                "multiplier_before": float(sequence_metric_scale_multiplier),
                "log_variance_before": float(sequence_metric_scale_log_variance),
            }
        anchor_stats["sequential_anchor_scale_update"] = scale_filter_stats
        anchor_stats["sequential_anchor_scale_filter_active"] = bool(
            sequence_metric_scale_filter_active
        )
        anchor_stats["sequential_anchor_scale_multiplier_after"] = float(
            sequence_metric_scale_multiplier
        )

        final_matrix = candidate_matrix.copy() if anchor_accepted else prior.copy()
        temporal_bev_relocalization = bool(
            anchor_accepted
            and candidate_matrix is not None
            and rescue_decision
            == "bev_rescue_temporally_confirmed_relocalization"
        )
        if temporal_bev_relocalization:
            blend = float(BEV_RESCUE_CONFIRMED_APPLY_BLEND)
            if not (0.0 < blend <= 1.0):
                raise ValueError(
                    "BEV_RESCUE_CONFIRMED_APPLY_BLEND must be in (0, 1], "
                    f"got {blend}"
                )
            final_matrix = blend_sim2_at_local_pivot(
                prior,
                candidate_matrix,
                geometry.camera_xy[center_local_idx_for_gate],
                blend,
            )
            anchor_stats["applied_anchor_mode"] = (
                "bev_temporally_confirmed_soft_blend"
            )
            anchor_stats["applied_anchor_blend"] = blend
        elif (
            anchor_accepted
            and window_idx > 0
            and (not ENABLE_LY_DIRECT_ANCHOR_PIPELINE or sequence_uses_legacy_bev_orbit)
            and (large_position_innovation or large_yaw_innovation)
        ):
            blend_candidates = [1.0]
            if large_position_innovation:
                blend_candidates.append(float(ANCHOR_LARGE_POSITION_INNOVATION_BLEND))
            if large_yaw_innovation:
                blend_candidates.append(float(ANCHOR_LARGE_YAW_INNOVATION_BLEND))
            blend = float(min(blend_candidates))
            if not (0.0 < blend <= 1.0):
                raise ValueError(
                    "Large-innovation blend must be in (0, 1], "
                    f"got {blend}"
                )
            final_matrix = blend_sim2_at_local_pivot(
                prior,
                candidate_matrix,
                geometry.camera_xy[center_local_idx_for_gate],
                blend,
            )
            anchor_stats["applied_anchor_mode"] = "large_innovation_soft_blended"
            anchor_stats["applied_anchor_blend"] = blend
        elif anchor_accepted:
            anchor_stats["applied_anchor_mode"] = "full"
            anchor_stats["applied_anchor_blend"] = 1.0
        if window_idx == 0:
            final_matrix[:, 2] = np.array([first_e, first_n]) - final_matrix[:, :2] @ geometry.camera_xy[0]
            anchor_stats["first_frame_gt_locked"] = True
        if ENABLE_LY_DIRECT_ANCHOR_PIPELINE and not sequence_uses_legacy_bev_orbit:
            # LY assigns one accepted SWG transform to the complete window.  A
            # rejected window keeps the propagated transform unchanged.
            frame_matrices = np.repeat(final_matrix[None, :, :], len(indices), axis=0)
            frame_anchor_blend = np.full(
                len(indices), 1.0 if anchor_accepted else 0.0, dtype=np.float64
            )
            anchor_hold_frame_count = 0
            framewise_blend_mode = (
                "ly_full_window_swg" if anchor_accepted else "ly_relative_propagation"
            )
        else:
            anchor_hold_frame_count = 1 if window_idx == 0 else int(VGGT_WINDOW_OVERLAP)
            frame_matrices, frame_anchor_blend = interpolate_sim2_per_frame(
                prior,
                final_matrix,
                len(indices),
                anchor_hold_frame_count,
            )
            framewise_blend_mode = "linear_shared_frame_to_window_end"
        # LY uses a single SWG per window; the legacy branch keeps shared
        # overlap frames fixed and ramps the correction toward the window end.
        camera_utm = apply_framewise_sim2(frame_matrices, geometry.camera_xy)
        raw_camera_yaw = yaw_from_forward_framewise(frame_matrices, geometry.camera_forward_xy)
        if ENABLE_LY_DIRECT_ANCHOR_PIPELINE and not sequence_uses_legacy_bev_orbit:
            yaw_delta = np.asarray(
                [
                    wrap_deg(float(raw) - float(base))
                    for raw, base in zip(raw_camera_yaw, uncorrected_camera_yaw)
                ],
                dtype=np.float64,
            )
            yaw_delta_applied = np.clip(
                yaw_delta,
                -float(LY_DIRECT_YAW_CORRECTION_LIMIT_DEG),
                float(LY_DIRECT_YAW_CORRECTION_LIMIT_DEG),
            )
            camera_yaw = np.asarray(
                [wrap_deg(float(base) + float(delta)) for base, delta in zip(
                    uncorrected_camera_yaw, yaw_delta_applied
                )],
                dtype=np.float64,
            )
            anchor_stats["ly_matcher_yaw_fusion"] = {
                "enabled": True,
                "baseline": "no_satellite_anchor_vggt_yaw",
                "limit_deg": float(LY_DIRECT_YAW_CORRECTION_LIMIT_DEG),
                "raw_delta_deg": yaw_delta.tolist(),
                "applied_delta_deg": yaw_delta_applied.tolist(),
                "clipped_frame_count": int(np.count_nonzero(
                    np.abs(yaw_delta - yaw_delta_applied) > 1e-9
                )),
            }
        else:
            camera_yaw = raw_camera_yaw
        local_anchor_delta = camera_utm - camera_utm_before_anchor
        anchor_stats["framewise_anchor_blend"] = {
            "mode": framewise_blend_mode,
            "start": float(frame_anchor_blend[0]),
            "end": float(frame_anchor_blend[-1]),
            "hold_frame_count": int(min(anchor_hold_frame_count, len(frame_anchor_blend))),
            "frame_count": int(len(frame_anchor_blend)),
        }
        weight = ANCHOR_ACCEPTED_WEIGHT if anchor_accepted else PROPAGATED_WINDOW_WEIGHT
        state = WindowState(
            window_idx=window_idx,
            frame_indices=indices,
            frame_names=names,
            geometry=geometry,
            local_to_utm=final_matrix,
            camera_utm=camera_utm,
            camera_yaw=camera_yaw,
            height_scale_m_per_local=window_height_scale_m_per_local,
            anchor_accepted=anchor_accepted,
            anchor_stats=anchor_stats,
        )
        states.append(state)
        if (
            ENABLE_LY_DIRECT_ANCHOR_PIPELINE
            and not sequence_uses_legacy_bev_orbit
            and anchor_accepted
        ):
            for local_idx, global_idx in enumerate(indices):
                if (
                    bev_rescue_relocalized
                    or int(global_idx) not in ly_accepted_anchor_by_frame
                ):
                    ly_accepted_anchor_by_frame[int(global_idx)] = np.asarray(
                        camera_utm[local_idx], dtype=np.float64
                    ).copy()
        if anchor_accepted:
            consecutive_anchor_rejections = 0
        else:
            consecutive_anchor_rejections += 1
        anchor_stats["bev_rescue"]["consecutive_rejections_after"] = int(
            consecutive_anchor_rejections
        )
        uncorrected_state = WindowState(
            window_idx=window_idx,
            frame_indices=indices,
            frame_names=names,
            geometry=geometry,
            local_to_utm=uncorrected_matrix,
            camera_utm=uncorrected_camera_utm,
            camera_yaw=uncorrected_camera_yaw,
            height_scale_m_per_local=uncorrected_window_height_scale_m_per_local,
            anchor_accepted=False,
            anchor_stats={"source": "no_satellite_anchor_baseline"},
        )
        uncorrected_states.append(uncorrected_state)
        record_stage_timing(
            stage_timings, "anchor_fusion_gating_and_pose", stage_started,
            window_timing_row,
        )
        stage_started = time.perf_counter()
        point_cloud_summary: dict[str, Any] = {"enabled": bool(save_window_point_clouds)}
        if save_window_point_clouds:
            local_path = window_dir / "pointcloud_local.ply"
            utm_path = window_dir / "pointcloud_utm.ply"
            local_count = save_rgb_point_cloud_ply(
                local_path,
                prediction.points,
                prediction.colors_rgb,
            )
            final_scale, _ = sim2_scale_yaw(final_matrix)
            point_utm_xy = apply_sim2(final_matrix, geometry.point_xy)
            point_utm_xyz = np.column_stack([
                point_utm_xy,
                np.asarray(geometry.point_height, dtype=np.float64)
                * float(window_height_scale_m_per_local),
            ])
            utm_count = save_rgb_point_cloud_ply(
                utm_path,
                point_utm_xyz,
                prediction.colors_rgb,
            )
            point_cloud_summary.update({
                "local_ply": str(local_path),
                "utm_ply": str(utm_path),
                "local_point_count": int(local_count),
                "utm_point_count": int(utm_count),
                "utm_axes": "x=easting_m, y=northing_m, z=height_above_fitted_ground_m",
                "utm_horizontal_sim2_scale_m_per_local": float(final_scale),
                "utm_height_scale_m_per_local": float(window_height_scale_m_per_local),
                "height_scale_source": str(height_scale_stats["source"]),
            })
            if not compact_mode:
                print(
                    f"[WINDOW {window_idx:04d}] point clouds saved: "
                    f"local={local_count}, utm={utm_count}"
                )
        record_stage_timing(
            stage_timings, "window_pointcloud_io", stage_started, window_timing_row
        )
        stage_started = time.perf_counter()
        predicted_window_ypr = vggt_window_ypr(
            prediction.extrinsics,
            geometry,
            frame_matrices,
        )
        predicted_window_height_m = (
            np.abs(np.asarray(geometry.camera_height, dtype=np.float64))
            * float(window_height_scale_m_per_local)
        )
        attitude_csv_path = window_dir / "window_gt_vggt_attitude.csv"
        attitude_row_count = 0
        if save_intermediate_outputs:
            attitude_row_count = save_window_attitude_csv(
                attitude_csv_path,
                gt_df,
                indices,
                names,
                predicted_window_ypr,
                predicted_window_height_m,
            )
            print(
                f"[WINDOW {window_idx:04d}] GT/VGGT attitude saved: "
                f"{attitude_csv_path} ({attitude_row_count} rows)"
            )
        intrinsics_csv_path = window_dir / "window_vggt_intrinsics.csv"
        intrinsics_row_count = 0
        if save_window_vggt_intrinsics:
            intrinsics_row_count = save_window_vggt_intrinsics_csv(
                intrinsics_csv_path,
                paths,
                names,
                prediction.intrinsics,
                prediction.images_hw,
                VGGT_TARGET_SIZE,
            )
            if not compact_mode:
                print(
                    f"[WINDOW {window_idx:04d}] VGGT intrinsics saved: "
                    f"{intrinsics_csv_path} ({intrinsics_row_count} rows)"
                )
        for local_idx, global_idx in enumerate(indices):
            frame_observations.setdefault(global_idx, []).append({
                "e": float(camera_utm[local_idx, 0]),
                "n": float(camera_utm[local_idx, 1]),
                "yaw": float(camera_yaw[local_idx]),
                "weight": float(weight),
                "window_idx": int(window_idx),
                "anchor_accepted": bool(anchor_accepted),
            })
            uncorrected_frame_observations.setdefault(global_idx, []).append({
                "e": float(uncorrected_camera_utm[local_idx, 0]),
                "n": float(uncorrected_camera_utm[local_idx, 1]),
                "yaw": float(uncorrected_camera_yaw[local_idx]),
                "weight": 1.0,
                "window_idx": int(window_idx),
                "anchor_accepted": False,
            })
        summary = {
            "window_idx": int(window_idx),
            "pipeline_branch": (
                "orbit_legacy_bev" if sequence_uses_legacy_bev_orbit else "ly_direct_with_bev_rescue"
            ),
            "orbit_motion_detector": orbit_motion_diagnostics,
            "anchor_match_method": anchor_match_method,
            "start_idx": int(start),
            "end_idx": int(end),
            "frame_names": names,
            "prior": prior_stats,
            "ground_plane": plane_stats,
            "bev": bev_meta,
            "anchor": anchor_stats,
            "anchor_accepted": bool(anchor_accepted),
            "height_scale": {
                "m_per_local": float(window_height_scale_m_per_local),
                "source": str(height_scale_stats["source"]),
                "propagation": height_scale_stats,
                "horizontal_sim2_scale_m_per_local": float(sim2_scale_yaw(final_matrix)[0]),
            },
            "point_clouds": point_cloud_summary,
            "attitude_comparison": {
                "csv": str(attitude_csv_path) if save_intermediate_outputs else None,
                "row_count": int(attitude_row_count),
                "columns": [
                    "frame",
                    "gt_yaw_deg", "gt_pitch_deg", "gt_roll_deg",
                    "gt_rel_height_m", "gt_abs_height_m",
                    "vggt_yaw_deg", "vggt_pitch_deg", "vggt_roll_deg",
                    "vggt_height_m",
                ],
                "vggt_orientation_frame": "body_to_ENU_then_NED_ZYX_in_GT_csv_convention",
            },
            "vggt_intrinsics": {
                "enabled": bool(save_window_vggt_intrinsics),
                "csv": str(intrinsics_csv_path) if save_window_vggt_intrinsics else None,
                "row_count": int(intrinsics_row_count),
                "model_input_hw": [int(prediction.images_hw[0]), int(prediction.images_hw[1])],
                "coordinate_note": (
                    "*_input_px is VGGT's padded model coordinate system; "
                    "*_source_px undoes the resize/pad transform and is still a VGGT estimate, not true K."
                ),
                "fixed_source_intrinsics_enabled": bool(VGGT_FIXED_SOURCE_INTRINSICS_ENABLED),
                "fixed_k_track_ba_enabled": bool(VGGT_FIXED_K_TRACK_BA_ENABLED),
                "fixed_source_intrinsics": (
                    VGGT_FIXED_SOURCE_INTRINSICS
                    if VGGT_FIXED_SOURCE_INTRINSICS_ENABLED else None
                ),
                "ray_correction": prediction.stats.get("fixed_intrinsics_ray_correction"),
                "track_ba": prediction.stats.get("fixed_k_track_ba"),
            },
            "local_to_utm_before_local_anchor": prior.tolist(),
            "local_to_utm_sim2": final_matrix.tolist(),
            "no_satellite_anchor_local_to_utm_sim2": uncorrected_matrix.tolist(),
            "camera_utm_before_local_anchor": camera_utm_before_anchor.tolist(),
            "camera_utm": camera_utm.tolist(),
            "camera_correction_delta_m": local_anchor_delta.tolist(),
            "camera_correction_norm_m": np.linalg.norm(local_anchor_delta, axis=1).tolist(),
            "camera_yaw_before_local_anchor_deg": camera_yaw_before_anchor.tolist(),
            "camera_yaw_deg": camera_yaw.tolist(),
            "baseline_no_satellite_anchor_prior": uncorrected_prior_stats,
            "baseline_no_satellite_anchor_camera_utm": uncorrected_camera_utm.tolist(),
            "baseline_no_satellite_anchor_camera_yaw_deg": uncorrected_camera_yaw.tolist(),
        }
        if outage_active:
            assert residual is None and not anchor_accepted and not scale_observation_only
            assert not scale_filter_has_observation
            assert float(sequence_metric_scale_multiplier) == revision_scale_before
            assert np.allclose(camera_utm, camera_utm_before_anchor, rtol=0, atol=1e-7)
        record_window(save_dir, summary, indices, names, camera_utm, camera_yaw,
            frame_metadata, gt_by_stem, gt_df, legacy, REGION_NAME, region_config,
            initial_prior, first_e, first_n, outage_active, revision_scale_before,
            sequence_metric_scale_multiplier, time.perf_counter() - window_started,
            time.perf_counter() - run_start)
        window_summaries.append(summary)
        center_local_idx = len(indices) // 2
        visualization_anchors.append({
            "ok": bool(anchor_accepted),
            "frame": names[center_local_idx],
            "pred_utm": camera_utm_before_anchor[center_local_idx].tolist(),
            "corrected_utm": camera_utm[center_local_idx].tolist(),
            "yaw_delta_deg": wrap_deg(
                float(camera_yaw[center_local_idx]) - float(camera_yaw_before_anchor[center_local_idx])
            ),
            "inlier_count": int(anchor_stats.get("inlier_count", 0)),
            "inlier_ratio": float(anchor_stats.get("inlier_ratio", 0.0)),
            "rmse_m": anchor_stats.get("rmse"),
            "window_idx": int(window_idx),
            "position_delta_m": local_anchor_delta[center_local_idx].tolist(),
        })
        if save_intermediate_outputs:
            with open(window_dir / "window_result.json", "w", encoding="utf-8") as file:
                json.dump(summary, file, indent=2, ensure_ascii=False)
        center_delta = local_anchor_delta[len(indices) // 2]
        center_yaw_delta = wrap_deg(
            float(camera_yaw[len(indices) // 2]) - float(camera_yaw_before_anchor[len(indices) // 2])
        )
        if not compact_mode:
            print(
                f"[WINDOW {window_idx:04d}] anchor={'accepted' if anchor_accepted else 'propagated'} "
                f"dE={center_delta[0]:.2f}m dN={center_delta[1]:.2f}m "
                f"dYaw={center_yaw_delta:.2f}deg "
                f"inliers={anchor_stats.get('inlier_count', 0)} rmse={anchor_stats.get('rmse')} scale={anchor_stats.get('scale')}"
            )
        record_stage_timing(
            stage_timings, "window_outputs_and_bookkeeping", stage_started,
            window_timing_row,
        )
        stage_started = time.perf_counter()
        del prediction
        if device.type == "cuda":
            torch.cuda.empty_cache()
        record_stage_timing(
            stage_timings, "cuda_cache_cleanup", stage_started,
            window_timing_row,
        )
        window_timing_row["window_total_sec"] = float(
            time.perf_counter() - window_started
        )
        window_timing_rows.append(window_timing_row)

    stage_started = time.perf_counter()
    sequence_metric_scale_calibration = estimate_sequence_metric_scale(window_summaries)
    sequence_metric_scale_calibration.update({
        "current_multiplier": float(sequence_metric_scale_multiplier),
        "per_window_satellite_scale_enabled": bool(
            ANCHOR_APPLY_SATELLITE_SCALE and not sequence_uses_legacy_bev_orbit
        ),
        "second_pass_recipe": {
            "SEQUENCE_METRIC_SCALE_MULTIPLIER": float(
                sequence_metric_scale_calibration.get("recommended_multiplier", 1.0)
            ),
            "ANCHOR_APPLY_SATELLITE_SCALE": False,
        },
    })
    with open(save_dir / "sequence_metric_scale_calibration.json", "w", encoding="utf-8") as file:
        json.dump(sequence_metric_scale_calibration, file, indent=2, ensure_ascii=False)
    if not compact_mode:
        print(
            "[SCALE] sequence recommendation="
            f"{sequence_metric_scale_calibration.get('recommended_multiplier', 1.0):.5f} "
            f"from {sequence_metric_scale_calibration.get('kept_sample_count', 0)}/"
            f"{sequence_metric_scale_calibration.get('sample_count', 0)} accepted anchors"
        )
    record_stage_timing(stage_timings, "sequence_scale_summary", stage_started)

    stage_started = time.perf_counter()
    optimized_frame_count = max(frame_observations.keys()) + 1 if frame_observations else 0
    optimized_xy, pose_graph_summary = optimize_global_positions(
        states,
        optimized_frame_count,
        np.array([first_e, first_n], dtype=np.float64),
        odometry_states=uncorrected_states,
    )
    uncorrected_frame_count = max(uncorrected_frame_observations.keys()) + 1 if uncorrected_frame_observations else 0
    uncorrected_optimized_xy, uncorrected_pose_graph_summary = optimize_global_positions(
        uncorrected_states,
        uncorrected_frame_count,
        np.array([first_e, first_n], dtype=np.float64),
        odometry_states=uncorrected_states,
    )
    record_stage_timing(stage_timings, "global_position_optimization", stage_started)
    stage_started = time.perf_counter()
    trajectory: dict[str, Any] = {}
    uncorrected_trajectory: dict[str, Any] = {}
    for idx, name in enumerate(frame_names):
        observations = frame_observations.get(idx, [])
        if not observations:
            continue
        weights = np.asarray([o["weight"] for o in observations], dtype=np.float64)
        weights /= max(float(weights.sum()), 1e-12)
        if ENABLE_LY_DIRECT_ANCHOR_PIPELINE and not sequence_uses_legacy_bev_orbit:
            # LY aggregates repeated overlap predictions with a coordinate-wise
            # median, which is robust to one disagreeing window.
            e = float(np.median(np.asarray([o["e"] for o in observations])))
            n = float(np.median(np.asarray([o["n"] for o in observations])))
        else:
            e = float(np.sum(weights * np.asarray([o["e"] for o in observations])))
            n = float(np.sum(weights * np.asarray([o["n"] for o in observations])))
        if optimized_xy is not None:
            e = float(optimized_xy[idx, 0])
            n = float(optimized_xy[idx, 1])
        yaw_values = [o["yaw"] for o in observations if np.isfinite(o["yaw"])]
        yaw_weights = [o["weight"] for o in observations if np.isfinite(o["yaw"])]
        yaw = circular_weighted_mean(yaw_values, yaw_weights) if yaw_values else 0.0
        if idx == 0:
            e, n, yaw = float(first_e), float(first_n), float(initial_prior["yaw"])
        trajectory[name] = {
            "Translation_UTM": [e, n, float(initial_prior["rel_height"])],
            "Yaw_deg": float(yaw),
            "Pitch_deg": float(initial_prior["pitch"]) if idx == 0 else 0.0,
            "Roll_deg": float(initial_prior["roll"]) if idx == 0 else 0.0,
            "Height": float(initial_prior["rel_height"]),
            "VGGT_Window_Observations": observations,
        }
        uncorrected_observations = uncorrected_frame_observations.get(idx, [])
        if uncorrected_observations:
            un_weights = np.asarray([o["weight"] for o in uncorrected_observations], dtype=np.float64)
            un_weights /= max(float(un_weights.sum()), 1e-12)
            un_e = float(np.sum(un_weights * np.asarray([o["e"] for o in uncorrected_observations])))
            un_n = float(np.sum(un_weights * np.asarray([o["n"] for o in uncorrected_observations])))
            if uncorrected_optimized_xy is not None:
                un_e = float(uncorrected_optimized_xy[idx, 0])
                un_n = float(uncorrected_optimized_xy[idx, 1])
            un_yaw_values = [o["yaw"] for o in uncorrected_observations if np.isfinite(o["yaw"])]
            un_yaw_weights = [o["weight"] for o in uncorrected_observations if np.isfinite(o["yaw"])]
            un_yaw = circular_weighted_mean(un_yaw_values, un_yaw_weights) if un_yaw_values else 0.0
            if idx == 0:
                un_e, un_n, un_yaw = float(first_e), float(first_n), float(initial_prior["yaw"])
            uncorrected_trajectory[name] = {
                "Translation_UTM": [un_e, un_n, float(initial_prior["rel_height"])],
                "Yaw_deg": float(un_yaw),
                "Pitch_deg": float(initial_prior["pitch"]) if idx == 0 else 0.0,
                "Roll_deg": float(initial_prior["roll"]) if idx == 0 else 0.0,
                "Height": float(initial_prior["rel_height"]),
                "VGGT_Window_Observations": uncorrected_observations,
            }
    trajectory["_vggt_window_minima"] = {
        "model_load_count": 1,
        "experiment_compact_mode": bool(compact_mode),
        "save_all_visualizations": bool(save_all_visualizations),
        "anchor_match_method": anchor_match_method,
        "window_size": int(VGGT_WINDOW_SIZE),
        "window_overlap": int(VGGT_WINDOW_OVERLAP),
        "window_stride": int(VGGT_WINDOW_STRIDE),
        "window_stitch_mode": int(VGGT_WINDOW_STITCH_MODE),
        "dense_window_overlap_enabled": bool(ENABLE_DENSE_WINDOW_OVERLAP),
        "window_count": int(len(window_summaries)),
        "accepted_anchor_count": int(sum(bool(w["anchor_accepted"]) for w in window_summaries)),
        "first_frame_gt_locked": True,
        "orbit_legacy_bev_state_machine": {
            "enabled": bool(ENABLE_ORBIT_LEGACY_BEV_PIPELINE),
            "active": bool(sequence_uses_legacy_bev_orbit),
            "decision_window": 0,
            "detector": orbit_motion_diagnostics,
            "active_policy": (
                "copy34_per_window_bev_causal_scale_and_framewise_ramp"
                if sequence_uses_legacy_bev_orbit
                else "ly_direct_with_conditional_bev_rescue"
            ),
        },
        "ly_direct_pipeline": {
            "enabled": bool(
                ENABLE_LY_DIRECT_ANCHOR_PIPELINE and not sequence_uses_legacy_bev_orbit
            ),
            "strict_vggt_surface_profile": bool(LY_STRICT_VGGT_SURFACE_PROFILE),
            "matcher": "minima",
            "full_window_swg": bool(
                ENABLE_LY_DIRECT_ANCHOR_PIPELINE and not sequence_uses_legacy_bev_orbit
            ),
            "accepted_anchor_map_policy": "first_write_wins",
            "overlap_aggregation": "coordinate_median",
            "raycast_query": "zbuffer_exact_projected_pixel_distance",
            "yaw_fusion_limit_deg": float(LY_DIRECT_YAW_CORRECTION_LIMIT_DEG),
            "vggt_surface_compatibility_profile": {
                "confidence_percentile": float(VGGT_CONF_PERCENTILE),
                "use_depth_unproject": bool(VGGT_USE_DEPTH_UNPROJECT),
                "fixed_k_track_ba": bool(VGGT_FIXED_K_TRACK_BA_ENABLED),
                "reason": "validated_better_than_strict_ly_vggt_surface_on_current_thermal_dataset",
            },
        },
        "dual_anchor": {
            "bev_enabled": bool(ENABLE_BEV_ANCHOR),
            "bev_rescue_mode_enabled": bool(ENABLE_BEV_RESCUE_MODE),
            "bev_rescue_lost_after_rejections": int(
                BEV_RESCUE_LOST_AFTER_REJECTIONS
            ),
            "bev_rescue_extra_margin_step_m": float(
                BEV_RESCUE_EXTRA_MARGIN_STEP_M
            ),
            "bev_rescue_max_extra_margin_m": float(
                BEV_RESCUE_MAX_EXTRA_MARGIN_M
            ),
            "bev_rescue_agreement_position_m": float(
                BEV_RESCUE_AGREEMENT_POSITION_M
            ),
            "bev_rescue_agreement_yaw_deg": float(
                BEV_RESCUE_AGREEMENT_YAW_DEG
            ),
            "bev_rescue_agreement_scale_log": float(
                BEV_RESCUE_AGREEMENT_SCALE_LOG
            ),
            "bev_rescue_temporal_confirmation_enabled": bool(
                ENABLE_BEV_RESCUE_TEMPORAL_CONFIRMATION
            ),
            "bev_rescue_confirm_min_overlap_frames": int(
                BEV_RESCUE_CONFIRM_MIN_OVERLAP_FRAMES
            ),
            "bev_rescue_confirm_position_m": float(
                BEV_RESCUE_CONFIRM_POSITION_M
            ),
            "bev_rescue_confirm_yaw_deg": float(BEV_RESCUE_CONFIRM_YAW_DEG),
            "bev_rescue_confirm_scale_log": float(
                BEV_RESCUE_CONFIRM_SCALE_LOG
            ),
            "bev_rescue_pending_max_age_windows": int(
                BEV_RESCUE_PENDING_MAX_AGE_WINDOWS
            ),
            "bev_rescue_confirmed_apply_blend": float(
                BEV_RESCUE_CONFIRMED_APPLY_BLEND
            ),
            "bev_guided_ly_retry_enabled": bool(ENABLE_BEV_GUIDED_LY_RETRY),
            "bev_guided_ly_use_template_coarse": bool(
                BEV_GUIDED_LY_USE_TEMPLATE_COARSE
            ),
            "bev_guided_ly_extra_margin_m": float(BEV_GUIDED_LY_EXTRA_MARGIN_M),
            "bev_guided_ly_min_inliers": int(BEV_GUIDED_LY_MIN_INLIERS),
            "bev_guided_ly_min_inlier_ratio": float(BEV_GUIDED_LY_MIN_INLIER_RATIO),
            "bev_guided_ly_max_rmse_m": float(BEV_GUIDED_LY_MAX_RMSE_M),
            "bev_guided_ly_max_scale_log": float(BEV_GUIDED_LY_MAX_SCALE_LOG),
            "multiframe_3d_utm_enabled": bool(ENABLE_MULTIFRAME_3D_UTM_ANCHOR),
            "fusion_enabled": bool(ENABLE_DUAL_ANCHOR_FUSION),
            "multiframe_keyframe_count": int(MULTIFRAME_KEYFRAME_COUNT),
            "multiframe_satellite_crop_strategy": "ly_fixed_pixel_tile",
            "multiframe_satellite_tile_size_px": int(MULTIFRAME_SATELLITE_TILE_SIZE_PX),
            "multiframe_rotation_context_ratio": float(MULTIFRAME_ROTATION_CONTEXT_RATIO),
            "agreement_position_m": float(DUAL_ANCHOR_AGREEMENT_POSITION_M),
            "agreement_yaw_deg": float(DUAL_ANCHOR_AGREEMENT_YAW_DEG),
            "agreement_scale_log": float(DUAL_ANCHOR_AGREEMENT_SCALE_LOG),
            "application_policy": "independent_candidates_fused_then_applied_once",
        },
        "sequential_anchor_scale_filter": {
            "enabled": bool(sequence_sequential_scale_filter_enabled),
            "active": bool(sequence_metric_scale_filter_active),
            "final_multiplier": float(sequence_metric_scale_multiplier),
            "final_log_variance": float(sequence_metric_scale_log_variance),
            "initial_std_log": float(SEQUENTIAL_ANCHOR_SCALE_INITIAL_STD_LOG),
            "warmup_required": int(SEQUENTIAL_ANCHOR_SCALE_WARMUP_REQUIRED),
            "current_window_direct_satellite_scale_enabled": bool(
                ANCHOR_APPLY_SATELLITE_SCALE and not sequence_uses_legacy_bev_orbit
            ),
        },
        "sequence_metric_scale_calibration": sequence_metric_scale_calibration,
        "local_anchor_policy": "apply_each_accepted_anchor_to_the_current_window_before_next_window",
        "pose_graph": pose_graph_summary,
        "window_summaries": window_summaries,
    }
    trajectory["_segment_minima_se2"] = {
        "mode": "vggt_window_local_sim2_anchor_visualization",
        "anchor_match_method": anchor_match_method,
        "anchors": visualization_anchors,
        "anchor_count": int(len(visualization_anchors)),
        "applied_count": int(sum(bool(a["ok"]) for a in visualization_anchors)),
    }
    uncorrected_trajectory["_vggt_window_no_satellite_anchor"] = {
        "model_load_count": 1,
        "window_size": int(VGGT_WINDOW_SIZE),
        "window_overlap": int(VGGT_WINDOW_OVERLAP),
        "window_stride": int(VGGT_WINDOW_STRIDE),
        "window_stitch_mode": int(VGGT_WINDOW_STITCH_MODE),
        "window_count": int(len(window_summaries)),
        "satellite_anchor_count": 0,
        "first_frame_gt_locked": True,
        "policy": "first_frame_gt_then_overlap_sim2_only_without_any_satellite_anchor",
        "pose_graph": uncorrected_pose_graph_summary,
    }
    record_stage_timing(stage_timings, "trajectory_aggregation", stage_started)
    stage_started = time.perf_counter()
    trajectory_path = save_dir / "global_poses_utm.json"
    uncorrected_trajectory_path = save_dir / "global_poses_utm_uncorrected.json"
    anchor_diagnostics_path = save_dir / "anchor_diagnostics.csv"
    with open(trajectory_path, "w", encoding="utf-8") as file:
        json.dump(trajectory, file, indent=2, ensure_ascii=False)
    with open(save_dir / "window_anchor_summary.json", "w", encoding="utf-8") as file:
        json.dump(trajectory["_vggt_window_minima"], file, indent=2, ensure_ascii=False)
    anchor_diagnostics_rows = save_anchor_diagnostics_csv(window_summaries, anchor_diagnostics_path)
    with open(uncorrected_trajectory_path, "w", encoding="utf-8") as file:
        json.dump(uncorrected_trajectory, file, indent=2, ensure_ascii=False)
    record_stage_timing(stage_timings, "trajectory_and_anchor_serialization", stage_started)

    stage_started = time.perf_counter()
    merged_pointcloud_path = None
    merged_pointcloud_count = 0
    if save_window_point_clouds:
        utm_paths = [
            Path(summary["point_clouds"]["utm_ply"])
            for summary in window_summaries
            if summary.get("point_clouds", {}).get("utm_ply")
        ]
        if utm_paths:
            # Put the merged cloud at the sequence root, beside windows/.
            merged_pointcloud_path = save_dir / "pointcloud_utm_all_windows.ply"
            merged_pointcloud_count = merge_utm_point_clouds_without_alignment(
                utm_paths, merged_pointcloud_path
            )
            if not compact_mode:
                print(f"  merged UTM point cloud: {merged_pointcloud_path} ({merged_pointcloud_count} points)")
    record_stage_timing(stage_timings, "merged_pointcloud_io", stage_started)

    stage_started = time.perf_counter()
    if save_all_visualizations:
        legacy.visualize_comparison_on_map(
            global_trajectory=trajectory,
            csv_path=str(csv_path),
            region=REGION_NAME,
            opt=opt,
            region_config=region_config,
            ref_map_full=ref_map_full,
            out_dir=str(save_dir),
            crop_size_m=2500,
            stream_window=VGGT_WINDOW_SIZE,
            stream_stride=VGGT_WINDOW_STRIDE,
            color_pred_by_segment=False,
            draw_trajectory_lines=True,
            draw_trajectory_arrows=True,
            uncorrected_trajectory=uncorrected_trajectory,
            draw_uncorrected_trajectory_points=True,
        )
    record_stage_timing(stage_timings, "final_trajectory_visualization", stage_started)
    stage_started = time.perf_counter()
    uncorrected_metrics = legacy.compute_and_save_trajectory_metrics(
        global_trajectory=uncorrected_trajectory,
        csv_path=str(csv_path),
        region=REGION_NAME,
        region_config=region_config,
        out_dir=str(save_dir),
        runtime_sec=time.perf_counter() - run_start,
        output_name="trajectory_metrics_uncorrected.pkl",
        label="vggt_window_overlap_only_no_satellite_anchor",
    )
    corrected_metrics = legacy.compute_and_save_trajectory_metrics(
        global_trajectory=trajectory,
        csv_path=str(csv_path),
        region=REGION_NAME,
        region_config=region_config,
        out_dir=str(save_dir),
        runtime_sec=time.perf_counter() - run_start,
        output_name="trajectory_metrics.pkl",
        label="vggt_window_minima_local_anchor",
    )
    pitch_by_frame = collect_window_pitch_comparison(window_summaries)
    summary_csv_path, per_frame_csv_path = save_comparison_csv_reports(
        uncorrected_metrics,
        corrected_metrics,
        save_dir,
        pitch_by_frame=pitch_by_frame,
    )
    record_stage_timing(stage_timings, "metrics_and_comparison_reports", stage_started)
    sequence_total_sec = float(time.perf_counter() - run_start)
    timing_rows = build_stage_timing_rows(
        stage_timings,
        sequence_total_sec,
        len(window_summaries),
        len(frame_names),
    )
    timing_summary_path = save_dir / "runtime_stage_breakdown.csv"
    timing_window_path = save_dir / "runtime_window_breakdown.csv"
    pd.DataFrame(timing_rows).to_csv(
        timing_summary_path, index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(window_timing_rows).to_csv(
        timing_window_path, index=False, encoding="utf-8-sig"
    )
    if not compact_mode:
        print_metrics_comparison(uncorrected_metrics, corrected_metrics)
        print(f"\n[Done] VGGT window MINIMA pipeline: {save_dir}")
        print(f"  trajectory: {trajectory_path}")
        print(f"  no anchor:  {uncorrected_trajectory_path}")
        print(f"  anchors:    {save_dir / 'window_anchor_summary.json'}")
        print(f"  anchor csv: {anchor_diagnostics_path} ({anchor_diagnostics_rows} rows)")
        print(f"  compare:    {save_dir / 'trajectory_compare_utm.jpg'}")
        print(f"  summary CSV:{summary_csv_path}")
        print(f"  frame CSV:  {per_frame_csv_path}")
        print(f"  timing:     {timing_summary_path}")
    return {
        "dataset_name": dataset_name,
        "save_dir": str(save_dir),
        "uncorrected_metrics": uncorrected_metrics,
        "corrected_metrics": corrected_metrics,
        "summary_csv": str(summary_csv_path),
        "per_frame_csv": str(per_frame_csv_path),
        "anchor_diagnostics_csv": str(anchor_diagnostics_path),
        "merged_utm_pointcloud": str(merged_pointcloud_path) if merged_pointcloud_path else None,
        "merged_utm_point_count": int(merged_pointcloud_count),
        "window_count": int(len(window_summaries)),
        "accepted_anchor_count": int(sum(bool(w["anchor_accepted"]) for w in window_summaries)),
        "frame_count": int(len(frame_names)),
        "sequence_metric_scale_calibration": sequence_metric_scale_calibration,
        "runtime_sec": sequence_total_sec,
        "timing_rows": timing_rows,
        "window_timing_rows": window_timing_rows,
        "timing_summary_csv": str(timing_summary_path),
        "timing_window_csv": str(timing_window_path),
    }


def aggregate_per_frame_metrics(items: list[dict[str, Any]], label: str) -> dict[str, Any]:
    errors = np.asarray([float(x.get("position_error_m", np.nan)) for x in items], dtype=np.float64)
    delta_e = np.asarray([float(x.get("delta_east_m", np.nan)) for x in items], dtype=np.float64)
    delta_n = np.asarray([float(x.get("delta_north_m", np.nan)) for x in items], dtype=np.float64)
    yaw_errors = np.asarray([float(x.get("yaw_error_deg", np.nan)) for x in items], dtype=np.float64)
    valid = np.isfinite(errors)
    errors = errors[valid]
    delta_e = delta_e[valid]
    delta_n = delta_n[valid]
    yaw_errors = yaw_errors[valid & np.isfinite(yaw_errors)] if len(yaw_errors) == len(valid) else np.asarray([])
    if len(errors) == 0:
        return {"label": label, "sample_count": 0}
    deltas = np.column_stack([delta_e, delta_n])
    covariance = np.cov(deltas, rowvar=False) if len(errors) > 1 else np.zeros((2, 2), dtype=np.float64)
    recalls = {f"recall_{thr}m": float(np.mean(errors <= float(thr))) for thr in (5, 10, 20, 30, 50)}
    accs = {f"acc_{thr}m": value for thr, value in zip((5, 10, 20, 30, 50), recalls.values())}
    row = {
        "label": label,
        "sample_count": int(len(errors)),
        "position_mean_m": float(np.mean(errors)),
        "position_variance_m2": float(np.var(errors)),
        "position_std_m": float(np.std(errors)),
        "position_median_m": float(np.median(errors)),
        "position_p95_m": float(np.percentile(errors, 95)),
        "position_max_m": float(np.max(errors)),
        "delta_east_mean_m": float(np.mean(delta_e)),
        "delta_north_mean_m": float(np.mean(delta_n)),
        "position_cov_ee_m2": float(covariance[0, 0]),
        "position_cov_en_m2": float(covariance[0, 1]),
        "position_cov_ne_m2": float(covariance[1, 0]),
        "position_cov_nn_m2": float(covariance[1, 1]),
        **recalls,
        **accs,
    }
    if len(yaw_errors) > 0:
        yaw_accs = {
            f"yaw_acc_{threshold}deg": float(np.mean(np.abs(yaw_errors) <= float(threshold)))
            for threshold in (5, 10, 20)
        }
        row.update({
            "yaw_abs_mean_deg": float(np.mean(np.abs(yaw_errors))),
            "yaw_abs_median_deg": float(np.median(np.abs(yaw_errors))),
            "yaw_abs_p95_deg": float(np.percentile(np.abs(yaw_errors), 95)),
            "yaw_abs_max_deg": float(np.max(np.abs(yaw_errors))),
            "yaw_signed_mean_deg": float(np.mean(yaw_errors)),
            "yaw_signed_variance_deg2": float(np.var(yaw_errors)),
            **yaw_accs,
        })
    return row


def flatten_sequence_metric(result: dict[str, Any], metrics: dict[str, Any], kind: str) -> dict[str, Any]:
    row = _metrics_summary_row(metrics)
    per_frame = metrics.get("per_frame", [])
    if per_frame:
        errors = np.asarray([float(x.get("position_error_m", np.nan)) for x in per_frame], dtype=np.float64)
        errors = errors[np.isfinite(errors)]
        if len(errors) > 0:
            for thr in (5, 10, 20, 30, 50):
                value = float(np.mean(errors <= float(thr)))
                row[f"recall_{thr}m"] = value
                row[f"acc_{thr}m"] = value
        yaw_errors = np.asarray([float(x.get("yaw_error_deg", np.nan)) for x in per_frame], dtype=np.float64)
        yaw_errors = yaw_errors[np.isfinite(yaw_errors)]
        if len(yaw_errors) > 0:
            for threshold in (5, 10, 20):
                row[f"yaw_acc_{threshold}deg"] = float(
                    np.mean(np.abs(yaw_errors) <= float(threshold))
                )
    row["dataset_name"] = result["dataset_name"]
    row["kind"] = kind
    row["save_dir"] = result["save_dir"]
    row["window_count"] = result["window_count"]
    row["accepted_anchor_count"] = result["accepted_anchor_count"]
    row["frame_count"] = result["frame_count"]
    row["runtime_sec"] = float(result.get("runtime_sec", float("nan")))
    timed_stages = [
        timing for timing in result.get("timing_rows", [])
        if timing.get("stage") != "other_unattributed_overhead"
    ]
    if timed_stages:
        top_stage = max(timed_stages, key=lambda timing: float(timing["total_sec"]))
        row["runtime_top_stage"] = str(top_stage["stage"])
        row["runtime_top_stage_sec"] = float(top_stage["total_sec"])
        row["runtime_top_stage_percent"] = float(top_stage["percent_of_sequence"])
    return row


def save_batch_reports(batch_root: Path, results: list[dict[str, Any]], failures: list[dict[str, Any]]) -> None:
    sequence_rows: list[dict[str, Any]] = []
    corrected_frames: list[dict[str, Any]] = []
    uncorrected_frames: list[dict[str, Any]] = []
    for result in results:
        sequence_rows.append(flatten_sequence_metric(result, result["uncorrected_metrics"], "uncorrected"))
        sequence_rows.append(flatten_sequence_metric(result, result["corrected_metrics"], "corrected"))
        for item in result["uncorrected_metrics"].get("per_frame", []):
            row = dict(item)
            row["dataset_name"] = result["dataset_name"]
            uncorrected_frames.append(row)
        for item in result["corrected_metrics"].get("per_frame", []):
            row = dict(item)
            row["dataset_name"] = result["dataset_name"]
            corrected_frames.append(row)

    sequence_path = batch_root / "batch_sequence_metrics.csv"
    pd.DataFrame(sequence_rows).to_csv(sequence_path, index=False, encoding="utf-8-sig")
    summary_rows = [
        aggregate_per_frame_metrics(uncorrected_frames, "overall_uncorrected"),
        aggregate_per_frame_metrics(corrected_frames, "overall_corrected"),
    ]
    summary_path = batch_root / "batch_metrics_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False, encoding="utf-8-sig")
    timing_detail_rows: list[dict[str, Any]] = []
    for result in results:
        for timing in result.get("timing_rows", []):
            timing_detail_rows.append({
                "dataset_name": result["dataset_name"],
                "sequence_runtime_sec": float(result.get("runtime_sec", float("nan"))),
                "window_count": int(result["window_count"]),
                "frame_count": int(result["frame_count"]),
                **timing,
            })
    timing_detail_path = batch_root / "batch_runtime_stage_breakdown.csv"
    pd.DataFrame(timing_detail_rows).to_csv(
        timing_detail_path, index=False, encoding="utf-8-sig"
    )
    timing_summary_path = batch_root / "batch_runtime_stage_summary.csv"
    if timing_detail_rows:
        timing_detail_df = pd.DataFrame(timing_detail_rows)
        timing_summary_df = (
            timing_detail_df.groupby("stage", as_index=False)
            .agg(
                total_sec=("total_sec", "sum"),
                call_count=("call_count", "sum"),
                sequence_count=("dataset_name", "nunique"),
            )
        )
        timing_summary_df["percent_of_measured_batch"] = (
            100.0 * timing_summary_df["total_sec"]
            / max(float(timing_summary_df["total_sec"].sum()), 1e-12)
        )
        timing_summary_df["mean_sec_per_call"] = (
            timing_summary_df["total_sec"]
            / timing_summary_df["call_count"].clip(lower=1)
        )
        timing_summary_df = timing_summary_df.sort_values(
            "total_sec", ascending=False
        )
    else:
        timing_summary_df = pd.DataFrame(columns=[
            "stage", "total_sec", "call_count", "sequence_count",
            "percent_of_measured_batch", "mean_sec_per_call",
        ])
    timing_summary_df.to_csv(
        timing_summary_path, index=False, encoding="utf-8-sig"
    )
    batch_window_timing_rows: list[dict[str, Any]] = []
    for result in results:
        for window_timing in result.get("window_timing_rows", []):
            batch_window_timing_rows.append({
                "dataset_name": result["dataset_name"],
                **window_timing,
            })
    timing_window_path = batch_root / "batch_runtime_window_breakdown.csv"
    pd.DataFrame(batch_window_timing_rows).to_csv(
        timing_window_path, index=False, encoding="utf-8-sig"
    )
    scale_recommendations = {
        str(result["dataset_name"]): float(calibration["recommended_multiplier"])
        for result in results
        for calibration in [result.get("sequence_metric_scale_calibration", {})]
        if bool(calibration.get("available", False))
        and int(calibration.get("kept_sample_count", 0)) >= 3
    }
    scale_recommendations_path = batch_root / "batch_sequence_metric_scale_recommendations.json"
    with open(scale_recommendations_path, "w", encoding="utf-8") as file:
        json.dump(scale_recommendations, file, indent=2, ensure_ascii=False)
    if failures:
        pd.DataFrame(failures).to_csv(batch_root / "batch_failures.csv", index=False, encoding="utf-8-sig")
    else:
        pd.DataFrame(columns=["dataset_name", "error"]).to_csv(
            batch_root / "batch_failures.csv", index=False, encoding="utf-8-sig"
        )

    if not BATCH_EXPERIMENT_COMPACT_MODE:
        print("\n================ Batch Summary ================")
        print(pd.DataFrame(summary_rows).to_string(index=False))
        print(f"[BATCH] sequence metrics: {sequence_path}")
        print(f"[BATCH] overall metrics:  {summary_path}")
        print(f"[BATCH] scale map:        {scale_recommendations_path}")
        print(f"[BATCH] runtime detail:   {timing_detail_path}")
        print(f"[BATCH] runtime summary:  {timing_summary_path}")
        print(f"[BATCH] runtime windows:  {timing_window_path}")
        print(f"[BATCH] failures:         {batch_root / 'batch_failures.csv'}")
        print("================================================")


def run_batch() -> Path:
    batch_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    batch_root = ROOT / "Result" / f"VGGT_Window_MINIMA_BATCH_{batch_timestamp}"
    batch_root.mkdir(parents=True, exist_ok=True)
    dataset_names = discover_batch_datasets()
    with open(batch_root / "batch_datasets.json", "w", encoding="utf-8") as file:
        json.dump(dataset_names, file, indent=2, ensure_ascii=False)
    if not BATCH_EXPERIMENT_COMPACT_MODE:
        print(f"[BATCH] output root: {batch_root}")
        print(f"[BATCH] datasets: {len(dataset_names)}")

    runtime = create_runtime_context(batch_root)
    results: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    batch_progress = tqdm(
        dataset_names,
        desc="VGGT batch",
        unit="sequence",
        disable=not BATCH_EXPERIMENT_COMPACT_MODE,
    )
    for dataset_name in batch_progress:
        try:
            result = run_pipeline(dataset_name, runtime, batch_root)
            results.append(result)
            mean_error = float(
                result["corrected_metrics"].get("position", {}).get("error_mean_m", float("nan"))
            )
            if BATCH_EXPERIMENT_COMPACT_MODE:
                batch_progress.set_postfix_str(f"mean={mean_error:.3f} m")
                tqdm.write(f"[{dataset_name}] corrected mean error: {mean_error:.3f} m")
        except Exception as exc:
            if BATCH_EXPERIMENT_COMPACT_MODE:
                tqdm.write(f"[BATCH][FAIL] {dataset_name}: {exc}")
            else:
                print(f"[BATCH][FAIL] {dataset_name}: {exc}")
            failures.append({"dataset_name": dataset_name, "error": repr(exc)})
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    save_batch_reports(batch_root, results, failures)
    return batch_root


pipeline_start = time.perf_counter()


if __name__ == "__main__":
    run_batch()
