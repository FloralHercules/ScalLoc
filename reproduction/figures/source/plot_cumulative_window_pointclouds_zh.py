"""Plot cumulative window point-cloud reconstruction for three motion modes.

Each panel contains all UTM point clouds from window 0 through the current
window.  The same row uses a shared 3-D view and coordinate range so the
incremental reconstruction is visually comparable across columns.
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA_ROOT, OUTPUT_ROOT, REPO_ROOT, preferred_font
SOURCE_INPUTS = DATA_ROOT / "source_inputs"

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch


ROOT = SOURCE_INPUTS
DEFAULT_REPLAY_ROOT = ROOT / "Result" / "illustrative_run_motion_states"
DEFAULT_OUTPUT_DIR = ROOT / "Result" / "\u7ed3\u679c\u5206\u6790" / "paper_figures" / "illustrative_run"

STRAIGHT_DEFAULT = "Urban_Night_Straight_H200_P35_S01"
CURVE_DEFAULT = "Rural_Day_Curve_H250_P30_S01"
ORBIT_DEFAULT = "Rural_Day_Orbit_H250_P35_S02"

WINDOW_PATTERN = re.compile(r"window_(\d{4})_(\d{4})_(\d{4})$")
STAGE_COLORS = (
    "#B8B8B8",
    "#76A9C6",
    "#75AD82",
    "#D2A05A",
    "#A98BBC",
    "#D47D6D",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot cumulative point-cloud reconstruction across windows."
    )
    parser.add_argument("--replay-root", type=Path, default=SOURCE_INPUTS / "illustrative_run_motion_states")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT / "source" / Path(__file__).stem)
    parser.add_argument("--straight-sequence", default=STRAIGHT_DEFAULT)
    parser.add_argument("--curve-sequence", default=CURVE_DEFAULT)
    parser.add_argument("--orbit-sequence", default=ORBIT_DEFAULT)
    parser.add_argument(
        "--columns",
        type=int,
        default=5,
        help="Number of cumulative windows/columns to draw, for example 5 or 6.",
    )
    parser.add_argument(
        "--point-limit",
        type=int,
        default=90000,
        help="Maximum displayed points in one panel; <=0 keeps all points.",
    )
    parser.add_argument(
        "--voxel-size",
        type=float,
        default=0.0,
        help="Optional voxel downsampling size in metres; 0 disables it.",
    )
    parser.add_argument("--dpi", type=int, default=450)
    parser.add_argument("--font-size", type=float, default=10.5)
    return parser.parse_args()


def configure_style(font_size: float) -> None:
    plt.rcParams.update(
        {
            "font.family": [preferred_font(), "SimSun", "Microsoft YaHei", "DejaVu Sans"],
            "font.size": font_size,
            "text.color": "#111111",
            "axes.edgecolor": "#111111",
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def read_binary_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("rb") as stream:
        vertex_count = None
        properties: list[str] = []
        while True:
            line = stream.readline()
            if not line:
                raise ValueError(f"Invalid PLY header: {path}")
            decoded = line.decode("ascii", errors="strict").strip()
            if decoded.startswith("element vertex"):
                vertex_count = int(decoded.split()[-1])
            elif decoded.startswith("property") and vertex_count is not None:
                properties.append(decoded.split()[-1])
            if decoded == "end_header":
                break
        if vertex_count is None:
            raise ValueError(f"PLY vertex count is missing: {path}")

        # The current ScalLoc exports binary little-endian float64 XYZ and
        # uint8 RGB.  Keep a fallback for point clouds without RGB.
        names = set(properties)
        has_rgb = {"red", "green", "blue"}.issubset(names) or {"r", "g", "b"}.issubset(names)
        if has_rgb:
            dtype = np.dtype(
                [
                    ("x", "<f8"),
                    ("y", "<f8"),
                    ("z", "<f8"),
                    ("r", "u1"),
                    ("g", "u1"),
                    ("b", "u1"),
                ]
            )
        else:
            dtype = np.dtype([("x", "<f8"), ("y", "<f8"), ("z", "<f8")])
        vertices = np.fromfile(stream, dtype=dtype, count=vertex_count)

    xyz = np.column_stack((vertices["x"], vertices["y"], vertices["z"]))
    valid = np.isfinite(xyz).all(axis=1)
    xyz = xyz[valid]
    if has_rgb:
        rgb = np.column_stack((vertices["r"], vertices["g"], vertices["b"]))[valid]
        rgb = rgb.astype(np.float32) / 255.0
    else:
        rgb = np.repeat(np.array([[0.25, 0.25, 0.25]], dtype=np.float32), len(xyz), axis=0)
    return xyz, rgb


def list_windows(sequence_dir: Path, columns: int) -> list[tuple[int, int, Path]]:
    window_root = sequence_dir / "windows"
    if not window_root.exists():
        raise FileNotFoundError(f"Missing windows directory: {window_root}")
    windows: list[tuple[int, int, int, Path]] = []
    for path in window_root.iterdir():
        match = WINDOW_PATTERN.match(path.name)
        if match and path.is_dir():
            index, start, end = (int(value) for value in match.groups())
            windows.append((index, start, end, path))
    windows.sort(key=lambda item: item[0])
    if len(windows) < columns:
        available = ", ".join(f"{start}-{end}" for _, start, end, _ in windows)
        raise ValueError(
            f"{sequence_dir.name} has only {len(windows)} windows, but {columns} columns "
            f"were requested. Available windows: {available}"
        )
    return [(start, end, path) for _, start, end, path in windows[:columns]]


def load_sequence_clouds(
    sequence_dir: Path,
    columns: int,
    voxel_size: float,
) -> tuple[list[tuple[int, int]], list[np.ndarray], list[np.ndarray]]:
    windows = list_windows(sequence_dir, columns)
    labels: list[tuple[int, int]] = []
    clouds: list[np.ndarray] = []
    colors: list[np.ndarray] = []
    for start, end, window_dir in windows:
        path = window_dir / "pointcloud_utm.ply"
        if not path.exists():
            path = window_dir / "pointcloud_local.ply"
            raise FileNotFoundError(
                f"Missing pointcloud_utm.ply in {window_dir}. Local point clouds from "
                "different windows cannot be safely accumulated; export UTM clouds first."
            )
        xyz, rgb = read_binary_ply(path)
        if voxel_size > 0:
            xyz, rgb = voxel_downsample(xyz, rgb, voxel_size)
        labels.append((start, end))
        clouds.append(xyz)
        colors.append(rgb)
    return labels, clouds, colors


def voxel_downsample(
    xyz: np.ndarray,
    rgb: np.ndarray,
    voxel_size: float,
) -> tuple[np.ndarray, np.ndarray]:
    keys = np.floor(xyz / voxel_size).astype(np.int64)
    _, keep = np.unique(keys, axis=0, return_index=True)
    keep.sort()
    return xyz[keep], rgb[keep]


def load_heading(sequence_dir: Path) -> float | None:
    path = sequence_dir / "trajectory_per_frame_comparison.csv"
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    if "corrected_yaw_deg" not in frame or frame.empty:
        return None
    value = float(frame.iloc[0]["corrected_yaw_deg"])
    return value if np.isfinite(value) else None


def transform_clouds(
    clouds: list[np.ndarray],
    heading_deg: float | None,
) -> tuple[list[np.ndarray], np.ndarray]:
    all_points = np.concatenate(clouds, axis=0)
    origin = np.median(all_points, axis=0)
    centered = [cloud - origin for cloud in clouds]
    if heading_deg is None:
        return centered, origin

    yaw = np.deg2rad(heading_deg)
    cosine, sine = np.cos(yaw), np.sin(yaw)
    transformed = [
        np.column_stack(
            (
                cloud[:, 0] * cosine - cloud[:, 1] * sine,
                cloud[:, 0] * sine + cloud[:, 1] * cosine,
                cloud[:, 2],
            )
        )
        for cloud in centered
    ]
    return transformed, origin


def deterministic_limit(
    xyz: np.ndarray,
    rgb: np.ndarray,
    point_limit: int,
) -> tuple[np.ndarray, np.ndarray]:
    if point_limit <= 0 or len(xyz) <= point_limit:
        return xyz, rgb
    indices = np.linspace(0, len(xyz) - 1, point_limit, dtype=np.int64)
    return xyz[indices], rgb[indices]


def bounds_for_row(clouds: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    all_points = np.concatenate(clouds, axis=0)
    low = np.nanmin(all_points, axis=0)
    high = np.nanmax(all_points, axis=0)
    span = np.maximum(high - low, 1e-3)
    margin = span * 0.04
    return low - margin, high + margin


def draw_cloud(
    axis,
    clouds: list[np.ndarray],
    colors: list[np.ndarray],
    low: np.ndarray,
    high: np.ndarray,
    point_limit: int,
) -> None:
    all_xyz = np.concatenate(clouds, axis=0)
    all_rgb = np.concatenate(colors, axis=0)
    stage_ids = np.concatenate(
        [np.full(len(cloud), stage, dtype=np.int16) for stage, cloud in enumerate(clouds)]
    )
    all_xyz, all_rgb = deterministic_limit(all_xyz, all_rgb, point_limit)
    if len(stage_ids) > len(all_xyz):
        keep = np.linspace(0, len(stage_ids) - 1, len(all_xyz), dtype=np.int64)
        stage_ids = stage_ids[keep]

    for stage in range(len(clouds)):
        mask = stage_ids == stage
        if not np.any(mask):
            continue
        stage_rgb = np.asarray(to_rgb(STAGE_COLORS[stage % len(STAGE_COLORS)]), dtype=np.float32)
        # Keep a small amount of the original point color so roofs, trees, and
        # ground remain readable while the newly added window is identifiable.
        blend = 0.78 if stage == 0 else 0.66
        display_rgb = all_rgb[mask] * (1.0 - blend) + stage_rgb * blend
        axis.scatter(
            all_xyz[mask, 0],
            all_xyz[mask, 1],
            all_xyz[mask, 2],
            c=display_rgb,
            s=0.24,
            alpha=0.48 if stage == 0 else 0.70,
            linewidths=0,
            depthshade=False,
            rasterized=True,
        )
    span = np.maximum(high - low, 1e-3)
    display_span = span.copy()
    display_span[2] = max(display_span[2] * 2.5, max(span[:2]) * 0.16)
    axis.set_xlim(low[0], high[0])
    axis.set_ylim(low[1], high[1])
    axis.set_zlim(low[2], high[2])
    axis.set_box_aspect(display_span, zoom=1.55)
    axis.view_init(elev=34, azim=-68)
    axis.set_proj_type("ortho")
    axis.set_axis_off()
    axis.set_anchor("C")
    axis.set_facecolor("white")
    axis.patch.set_alpha(0)


def main() -> None:
    args = parse_args()
    if args.columns < 1:
        raise ValueError("--columns must be at least 1")
    configure_style(args.font_size)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    sequence_specs = [
        ("Straight", args.straight_sequence),
        ("Curve", args.curve_sequence),
        ("Orbit", args.orbit_sequence),
    ]
    prepared = []
    for motion, sequence in sequence_specs:
        sequence_dir = args.replay_root / sequence
        if not sequence_dir.exists():
            raise FileNotFoundError(
                f"Missing {motion} sequence directory: {sequence_dir}\n"
                f"Use --{motion.lower()}-sequence to select an existing sequence."
            )
        labels, clouds, colors = load_sequence_clouds(
            sequence_dir, args.columns, args.voxel_size
        )
        transformed, _ = transform_clouds(clouds, load_heading(sequence_dir))
        low, high = bounds_for_row(transformed)
        prepared.append((motion, sequence, labels, transformed, colors, low, high))

    figure = plt.figure(
        figsize=(max(9.2, 2.05 * args.columns), 7.05),
        constrained_layout=False,
    )
    grid = figure.add_gridspec(
        nrows=4,
        ncols=args.columns,
        width_ratios=[1.0] * args.columns,
        height_ratios=[0.20, 1.0, 1.0, 1.0],
        left=0.008,
        right=0.995,
        bottom=0.055,
        top=0.985,
        hspace=0.02,
        wspace=0.004,
    )

    first_start = prepared[0][2][0][0]
    for column, (_, end) in enumerate(prepared[0][2]):
        header = figure.add_subplot(grid[0, column])
        header.axis("off")
        header.text(
            0.5,
            0.38,
            f"Frames {first_start}\u2013{end}",
            ha="center",
            va="center",
            fontsize=11.5,
            fontweight="bold",
        )

    row_markers = ("(a)", "(b)", "(c)")
    for row, (_, _, labels, clouds, colors, low, high) in enumerate(prepared, start=1):
        for column in range(args.columns):
            cumulative_clouds = clouds[: column + 1]
            cumulative_colors = colors[: column + 1]
            axis = figure.add_subplot(grid[row, column], projection="3d")
            draw_cloud(
                axis,
                cumulative_clouds,
                cumulative_colors,
                low,
                high,
                args.point_limit,
            )
            if column == 0:
                axis.text2D(
                    0.115,
                    0.965,
                    row_markers[row - 1],
                    transform=axis.transAxes,
                    ha="left",
                    va="top",
                    fontsize=13,
                    fontweight="bold",
                    color="#111111",
                )

    legend_handles = []
    for stage, (start, end) in enumerate(prepared[0][2][:3]):
        legend_handles.append(
            Patch(
                facecolor=STAGE_COLORS[stage],
                edgecolor="none",
                alpha=0.72,
                label=f"Window{stage + 1}",
            )
        )
    figure.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.005),
        ncol=3,
        frameon=False,
        fontsize=12.0,
        handlelength=1.55,
        handleheight=0.95,
        handletextpad=0.55,
        columnspacing=1.55,
    )

    stem = args.output_dir / f"cumulative_window_pointclouds_{args.columns}cols"
    figure.savefig(stem.with_suffix(".png"), dpi=args.dpi, bbox_inches="tight", pad_inches=0.03)
    figure.savefig(stem.with_suffix(".pdf"), dpi=args.dpi, bbox_inches="tight", pad_inches=0.03)
    plt.close(figure)
    print(stem.with_suffix(".png"))
    print(stem.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
