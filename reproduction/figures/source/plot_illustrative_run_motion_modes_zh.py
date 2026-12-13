from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA_ROOT, OUTPUT_ROOT, REPO_ROOT, preferred_font
SOURCE_INPUTS = DATA_ROOT / "source_inputs"

import argparse
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle
from PIL import Image, ImageEnhance


ROOT = SOURCE_INPUTS
DEFAULT_REPLAY_ROOT = ROOT / "Result" / "illustrative_run_motion_states"
DEFAULT_DATA_ROOT = ROOT / "data" / "Thermal-UAV-v2" / "test" / "changsha"
DEFAULT_SATELLITE_TIF = ROOT / "data" / "Reference_map" / "changsha" / "ref.tif"
DEFAULT_OUTPUT_DIR = ROOT / "Result" / "结果分析" / "paper_figures" / "illustrative_run"

ORBIT_SEQUENCE = "Rural_Day_Orbit_H250_P35_S02"
FORWARD_SEQUENCE = "Urban_Night_Straight_H200_P35_S01"
WINDOWS = ((0, 11), (11, 22), (22, 33))

GREEN = "#37B34A"
MATCH_GREEN = (46, 173, 103)
MATCH_RED = (217, 74, 67)
BLUE = "#2D8CBC"
DARK = "#161616"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="生成环绕运动与前向运动的中文论文示意图。"
    )
    parser.add_argument("--replay-root", type=Path, default=SOURCE_INPUTS / "illustrative_run_motion_states")
    parser.add_argument("--data-root", type=Path, default=REPO_ROOT / "data/Thermal-Oblique/test/changsha")
    parser.add_argument("--satellite-tif", type=Path, default=REPO_ROOT / "data/maps/changsha/ref.tif")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT / "source" / Path(__file__).stem)
    parser.add_argument("--orbit-sequence", default=ORBIT_SEQUENCE)
    parser.add_argument("--forward-sequence", default=FORWARD_SEQUENCE)
    parser.add_argument("--point-limit", type=int, default=90000)
    parser.add_argument("--dpi", type=int, default=450)
    parser.add_argument("--font-scale", type=float, default=1.25,
                        help="Scale all figure text; 1 uses the original font sizes.")
    parser.add_argument("--output-name", default="illustrative_run_motion_modes_zh")
    args = parser.parse_args()
    if not np.isfinite(args.font_scale) or args.font_scale <= 0:
        parser.error("--font-scale must be finite and positive")
    return args


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": [preferred_font(), "SimSun", "Microsoft YaHei", "DejaVu Sans"],
            "font.size": 9.5,
            "text.color": DARK,
            "axes.labelcolor": DARK,
            "axes.edgecolor": DARK,
            "xtick.color": DARK,
            "ytick.color": DARK,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def window_dir(sequence_dir: Path, start: int, end: int) -> Path:
    index = WINDOWS.index((start, end))
    path = sequence_dir / "windows" / f"window_{index:04d}_{start:04d}_{end:04d}"
    if not path.exists():
        raise FileNotFoundError(f"Missing window output: {path}")
    return path


def thermal_frames(data_root: Path, sequence: str) -> list[Path]:
    folder = data_root / sequence / "Thermal"
    frames = sorted(folder.glob("*.JPG"))
    if not frames:
        frames = sorted(folder.glob("*.jpg"))
    if not frames:
        raise FileNotFoundError(f"No thermal frames found in {folder}")
    return frames


def load_thermal(path: Path) -> Image.Image:
    image = Image.open(path).convert("L")
    array = np.asarray(image, dtype=np.float32)
    lo, hi = np.percentile(array, (1.0, 99.0))
    if hi > lo:
        array = np.clip((array - lo) * 255.0 / (hi - lo), 0, 255)
    image = Image.fromarray(array.astype(np.uint8))
    return ImageEnhance.Contrast(image).enhance(1.08)


def draw_input_stack(axis, frames: list[Path], start: int, end: int) -> None:
    middle = (start + end) // 2
    indices = (start, middle, end)
    x_offsets = (0.01, 0.05, 0.09)
    y_offsets = (0.16, 0.08, 0.0)
    width = 0.90

    images = [load_thermal(frames[index]) for index in indices]
    heights = [width * image.height / image.width for image in images]
    content_bottom = min(y_offsets)
    content_top = max(y0 + height for y0, height in zip(y_offsets, heights))
    vertical_shift = 0.5 - 0.5 * (content_bottom + content_top)

    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_anchor("C")
    axis.axis("off")
    for zorder, (image, x0, y0, height) in enumerate(
        zip(images, x_offsets, y_offsets, heights),
        start=1,
    ):
        y0 += vertical_shift
        axis.imshow(
            image,
            cmap="gray",
            extent=(x0, x0 + width, y0, y0 + height),
            interpolation="bilinear",
            zorder=zorder,
        )
        axis.add_patch(
            Rectangle(
                (x0, y0),
                width,
                height,
                facecolor="none",
                edgecolor="#111111",
                linewidth=1.15,
                zorder=zorder + 0.2,
            )
        )


def read_binary_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("rb") as stream:
        vertex_count = None
        while True:
            line = stream.readline()
            if not line:
                raise ValueError(f"Invalid PLY header: {path}")
            decoded = line.decode("ascii", errors="strict").strip()
            if decoded.startswith("element vertex"):
                vertex_count = int(decoded.split()[-1])
            if decoded == "end_header":
                break
        if vertex_count is None:
            raise ValueError(f"PLY vertex count is missing: {path}")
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
        vertices = np.fromfile(stream, dtype=dtype, count=vertex_count)

    xyz = np.column_stack((vertices["x"], vertices["y"], vertices["z"]))
    rgb = np.column_stack((vertices["r"], vertices["g"], vertices["b"]))
    valid = np.isfinite(xyz).all(axis=1)
    xyz, rgb = xyz[valid], rgb[valid]
    return xyz, rgb.astype(np.float32) / 255.0


def draw_pointcloud(
    axis,
    path: Path,
    point_limit: int,
    heading_deg: float | None = None,
) -> None:
    xyz, rgb = read_binary_ply(path)
    centered = xyz - np.median(xyz, axis=0)
    if point_limit > 0 and len(centered) > point_limit:
        display_indices = np.linspace(0, len(centered) - 1, point_limit, dtype=np.int64)
        pca_points = centered[display_indices]
    else:
        display_indices = np.arange(len(centered), dtype=np.int64)
        pca_points = centered
    if heading_deg is not None and np.isfinite(heading_deg):
        # UTM axes are east, north, up. Rotate them into the middle camera's
        # right, forward, up frame so every cloud is viewed from behind the UAV.
        yaw = np.deg2rad(float(heading_deg))
        east = centered[:, 0]
        north = centered[:, 1]
        xyz = np.column_stack(
            (
                east * np.cos(yaw) - north * np.sin(yaw),
                east * np.sin(yaw) + north * np.cos(yaw),
                centered[:, 2],
            )
        )
    else:
        covariance = np.cov(pca_points, rowvar=False)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        basis = eigenvectors[:, np.argsort(eigenvalues)[::-1]]
        xyz = centered @ basis
        if np.ptp(xyz[:, 0]) < np.ptp(xyz[:, 1]):
            xyz = xyz[:, (1, 0, 2)]
        if np.nanmedian(xyz[:, 2]) < 0:
            xyz[:, 2] *= -1

    low = np.min(xyz, axis=0)
    high = np.max(xyz, axis=0)
    span = np.maximum(high - low, 1e-3)
    xyz = xyz[display_indices]
    rgb = rgb[display_indices]

    axis.scatter(
        xyz[:, 0],
        xyz[:, 1],
        xyz[:, 2],
        c=rgb,
        s=0.30,
        linewidths=0,
        depthshade=False,
        rasterized=True,
    )
    margin = span * 0.025
    axis.set_xlim(low[0] - margin[0], high[0] + margin[0])
    axis.set_ylim(low[1] - margin[1], high[1] + margin[1])
    axis.set_zlim(low[2] - margin[2], high[2] + margin[2])
    display_span = span.copy()
    display_span[2] = max(display_span[2] * 2.5, max(span[:2]) * 0.16)
    axis.set_box_aspect(display_span, zoom=1.84)
    axis.set_anchor("C")
    axis.set_proj_type("ortho")
    axis.view_init(elev=36, azim=-90 if heading_deg is not None else -65)
    axis.set_axis_off()
    axis.set_facecolor("white")
    axis.patch.set_alpha(0)


def choose_matching_image(path: Path, mode: str) -> Path:
    if mode == "orbit":
        candidate = path / "minima_inlier_matches.jpg"
        if candidate.exists():
            return candidate

    preferred: list[Path] = []
    if mode == "forward":
        preferred.extend(
            sorted(
                path.glob(
                    "bev_guided_ly_retry/ly_yaw_attempt_*/multiframe_3d_utm/frame_06/"
                    "ransac_inlier_matches.jpg"
                )
            )
        )
        preferred.extend(
            sorted(
                path.glob(
                    "ly_yaw_attempt_*/multiframe_3d_utm/frame_06/ransac_inlier_matches.jpg"
                )
            )
        )
    preferred.extend(sorted(path.rglob("ransac_inlier_matches.jpg")))
    preferred.extend(sorted(path.rglob("minima_inlier_matches.jpg")))
    if not preferred:
        raise FileNotFoundError(f"No matching visualization found in {path}")
    return preferred[0]


def load_rotated_color_satellite(
    output_window: Path,
    image_path: Path,
    satellite_tif: Path,
) -> np.ndarray:
    import rasterio
    from rasterio.windows import Window

    frame_name = image_path.parent.name
    if not frame_name.startswith("frame_"):
        raise ValueError(f"Cannot infer local frame index from {image_path}")
    local_index = int(frame_name.split("_")[-1])
    result = json.loads((output_window / "window_result.json").read_text(encoding="utf-8"))
    records = result.get("anchor", {}).get("per_frame", [])
    record = next((item for item in records if int(item.get("local_idx", -1)) == local_index), None)
    if record is None:
        raise ValueError(f"Missing frame {local_index} satellite crop metadata in {output_window}")

    crop = record["satellite_crop_bounds_utm"]
    size = int(crop["tile_size_px"])
    pad = int(record.get("satellite_rotation_context_px", 0))
    x0 = int(crop["source_x0_px"]) - pad
    y0 = int(crop["source_y0_px"]) - pad
    padded_size = size + 2 * pad
    with rasterio.open(satellite_tif) as dataset:
        rgb = dataset.read(
            indexes=(1, 2, 3),
            window=Window(x0, y0, padded_size, padded_size),
            boundless=True,
            fill_value=255,
        )
    rgb = np.moveaxis(rgb, 0, -1)
    rotation = float(record.get("satellite_rotation_deg", 0.0))
    matrix = cv2.getRotationMatrix2D((padded_size * 0.5, padded_size * 0.5), rotation, 1.0)
    rotated = cv2.warpAffine(
        rgb,
        matrix,
        (padded_size, padded_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    start = (padded_size - size) // 2
    return rotated[start : start + size, start : start + size].copy()


def compose_color_match_visual(
    image_path: Path,
    output_window: Path,
    mode: str,
    satellite_tif: Path,
) -> Image.Image:
    original = np.asarray(Image.open(image_path).convert("RGB"))
    height, width = original.shape[:2]

    if mode == "orbit":
        left_path = output_window / "bev_match_input.jpg"
        right_path = output_window / "satellite_crop.jpg"
        right = np.asarray(Image.open(right_path).convert("RGB"))
    else:
        left_path = image_path.parent / "uav_match_input.jpg"
        right = load_rotated_color_satellite(output_window, image_path, satellite_tif)
    left = np.asarray(Image.open(left_path).convert("RGB"))

    split = left.shape[1]
    right_width = width - split
    if right.shape[:2] != (height, right_width):
        right = cv2.resize(right, (right_width, height), interpolation=cv2.INTER_LINEAR)
    if left.shape[0] > height:
        left = cv2.resize(left, (split, height), interpolation=cv2.INTER_AREA)

    canvas = np.zeros_like(original)
    canvas[: left.shape[0], :split] = left
    canvas[:, split:] = right

    color_range = np.ptp(original.astype(np.int16), axis=2).astype(np.float32)
    alpha = np.clip((color_range - 8.0) / 48.0, 0.0, 1.0) * 0.62
    green = np.asarray(MATCH_GREEN, dtype=np.float32)
    composed = canvas.astype(np.float32) * (1.0 - alpha[..., None]) + green * alpha[..., None]
    composed = np.clip(composed, 0, 255).astype(np.uint8)

    line_mask = (color_range > 20.0).astype(np.uint8) * 255
    detected = cv2.HoughLinesP(
        line_mask,
        rho=1.0,
        theta=np.pi / 720.0,
        threshold=25,
        minLineLength=max(20, int(width * 0.18)),
        maxLineGap=18,
    )
    endpoints: dict[tuple[int, int], tuple[int, int]] = {}
    if detected is not None:
        split_margin = max(4, int(width * 0.025))
        grid = max(4, int(width / 850))
        for x1, y1, x2, y2 in detected[:, 0]:
            left_point, right_point = ((x1, y1), (x2, y2)) if x1 <= x2 else ((x2, y2), (x1, y1))
            if left_point[0] >= split - split_margin or right_point[0] <= split + split_margin:
                continue
            for point in (left_point, right_point):
                key = (int(round(point[0] / grid)), int(round(point[1] / grid)))
                endpoints.setdefault(key, (int(point[0]), int(point[1])))
    radius = max(5, int(round(width / 700)))
    for point in endpoints.values():
        cv2.circle(composed, point, radius + 1, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(composed, point, radius, MATCH_RED, -1, cv2.LINE_AA)
    return Image.fromarray(composed)


def letterbox_image(
    image: Image.Image,
    canvas_size: tuple[int, int] = (1600, 800),
    background: tuple[int, int, int] = (52, 52, 52),
) -> Image.Image:
    canvas_width, canvas_height = canvas_size
    scale = min(canvas_width / image.width, canvas_height / image.height)
    resized_size = (
        max(1, int(round(image.width * scale))),
        max(1, int(round(image.height * scale))),
    )
    resized = image.resize(resized_size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", canvas_size, color=background)
    offset = (
        (canvas_width - resized.width) // 2,
        (canvas_height - resized.height) // 2,
    )
    canvas.paste(resized, offset)
    return canvas


def draw_matching(
    axis,
    image_path: Path,
    left_label: str,
    output_window: Path,
    mode: str,
    satellite_tif: Path,
) -> None:
    image = compose_color_match_visual(image_path, output_window, mode, satellite_tif)
    # Forward matching panels keep a common canvas size, but their padding blends
    # into the page instead of reading as an additional outer frame.
    background = (255, 255, 255) if mode == "forward" else (52, 52, 52)
    image = letterbox_image(image, background=background)
    axis.imshow(image, interpolation="bilinear")
    axis.set_anchor("C")
    axis.axis("off")
    label_style = dict(
        transform=axis.transAxes,
        va="top",
        fontsize=7.8,
        fontweight="bold",
        color="white",
        bbox=dict(facecolor="black", edgecolor="none", alpha=0.58, pad=1.6),
        zorder=8,
    )
    label_y = 0.91 if mode == "forward" else 0.97
    axis.text(0.02, label_y, left_label, ha="left", **label_style)
    axis.text(0.98, label_y, "卫星图", ha="right", **label_style)


def trajectory_xy(frame: pd.DataFrame, prefix: str) -> np.ndarray:
    return frame[[f"{prefix}_easting", f"{prefix}_northing"]].to_numpy(float)


def satellite_bounds(frame: pd.DataFrame, end: int, target_ratio: float = 1.45) -> tuple[float, float, float, float]:
    prefix_frame = frame.iloc[: end + 1]
    points = np.vstack(
        (
            trajectory_xy(prefix_frame, "gt"),
            trajectory_xy(prefix_frame, "corrected"),
        )
    )
    low = np.nanmin(points, axis=0)
    high = np.nanmax(points, axis=0)
    center = (low + high) / 2.0
    span = np.maximum(high - low, 20.0)
    span *= 1.22
    if span[0] / span[1] < target_ratio:
        span[0] = span[1] * target_ratio
    else:
        span[1] = span[0] / target_ratio
    return (
        float(center[0] - span[0] / 2.0),
        float(center[0] + span[0] / 2.0),
        float(center[1] - span[1] / 2.0),
        float(center[1] + span[1] / 2.0),
    )


def load_satellite_crop(
    satellite_tif: Path,
    bounds: tuple[float, float, float, float],
    output_width: int = 900,
) -> np.ndarray:
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds

    left, right, bottom, top = bounds
    output_height = max(1, int(round(output_width * (top - bottom) / (right - left))))
    with rasterio.open(satellite_tif) as dataset:
        window = from_bounds(left, bottom, right, top, transform=dataset.transform)
        image = dataset.read(
            indexes=(1, 2, 3),
            window=window,
            out_shape=(3, output_height, output_width),
            resampling=Resampling.bilinear,
            boundless=True,
            fill_value=255,
        )
    image = np.moveaxis(image, 0, -1).astype(np.float32)
    for channel in range(3):
        values = image[..., channel]
        lo, hi = np.percentile(values, (1.0, 99.0))
        if hi > lo:
            image[..., channel] = np.clip((values - lo) * 255.0 / (hi - lo), 0, 255)
    return image.astype(np.uint8)


def draw_trajectory_on_satellite(
    axis,
    frame: pd.DataFrame,
    cumulative_end: int,
    satellite: np.ndarray,
    bounds: tuple[float, float, float, float],
    show_legend: bool = False,
) -> None:
    segment = frame.iloc[: cumulative_end + 1]
    gt = trajectory_xy(segment, "gt")
    scalloc = trajectory_xy(segment, "corrected")
    left, right, bottom, top = bounds

    axis.imshow(
        satellite,
        extent=(left, right, bottom, top),
        origin="upper",
        interpolation="bilinear",
        alpha=0.78,
        zorder=0,
    )
    axis.plot(gt[:, 0], gt[:, 1], color=GREEN, linewidth=2.25, label="真值", zorder=3)
    axis.plot(scalloc[:, 0], scalloc[:, 1], color=BLUE, linewidth=2.05, alpha=0.84, label="ScalLoc", zorder=4)

    boundary_indices = [index for index in (11, 22, 33) if index <= cumulative_end]
    heading_size = 0.050 * min(right - left, top - bottom)
    for global_index in boundary_indices:
        local_index = min(global_index, len(scalloc) - 1)
        yaw_deg = float(frame.iloc[global_index]["corrected_yaw_deg"])
        yaw_rad = np.deg2rad(yaw_deg)
        center = scalloc[local_index]
        forward = np.array([np.sin(yaw_rad), np.cos(yaw_rad)])
        rightward = np.array([np.cos(yaw_rad), -np.sin(yaw_rad)])
        tip = center + 0.62 * heading_size * forward
        tail = center - 0.38 * heading_size * forward
        vertices = np.vstack(
            (
                tip,
                tail + 0.34 * heading_size * rightward,
                tail - 0.34 * heading_size * rightward,
            )
        )
        axis.add_patch(
            Polygon(
                vertices,
                closed=True,
                facecolor=BLUE,
                edgecolor="white",
                linewidth=0.8,
                joinstyle="round",
                zorder=7,
            )
        )

    if show_legend:
        handles = [
            Line2D([0], [0], color=GREEN, linewidth=1.8, label="真值"),
            Line2D([0], [0], color=BLUE, linewidth=1.8, marker="^", markersize=5.0, label="ScalLoc"),
        ]
        axis.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(0.018, 0.985),
            borderaxespad=0.0,
            frameon=True,
            facecolor="white",
            edgecolor="none",
            framealpha=0.78,
            fontsize=6.7,
            handlelength=1.5,
            handletextpad=0.45,
            borderpad=0.25,
        )

    axis.set_xlim(left, right)
    axis.set_ylim(bottom, top)
    axis.set_aspect("equal", adjustable="box")
    axis.set_anchor("C")
    axis.axis("off")


def row_label(axis, text: str) -> None:
    axis.axis("off")
    axis.text(
        0.5,
        0.5,
        text,
        ha="center",
        va="center",
        rotation=90,
        fontsize=9.7,
        fontweight="bold",
        color=DARK,
    )


def column_headers(fig, specs, labels: tuple[str, ...]) -> None:
    for column, label in enumerate(labels, start=1):
        axis = fig.add_subplot(specs[column])
        axis.axis("off")
        axis.text(
            0.5,
            0.48,
            label,
            ha="center",
            va="center",
            fontsize=10.7,
            fontweight="bold",
            color=DARK,
        )


def draw_panel(
    fig,
    grid,
    row_start: int,
    replay_root: Path,
    data_root: Path,
    satellite_tif: Path,
    sequence: str,
    mode: str,
    point_limit: int,
) -> None:
    sequence_dir = replay_root / sequence
    trajectory_path = sequence_dir / "trajectory_per_frame_comparison.csv"
    if not trajectory_path.exists():
        raise FileNotFoundError(f"Missing trajectory comparison: {trajectory_path}")
    trajectory = pd.read_csv(trajectory_path)
    frames = thermal_frames(data_root, sequence)
    map_bounds = satellite_bounds(trajectory, WINDOWS[-1][1])
    satellite = load_satellite_crop(satellite_tif, map_bounds)

    for row_offset, (start, end) in enumerate(WINDOWS):
        row = row_start + row_offset
        row_label(fig.add_subplot(grid[row, 0]), f"帧 {start}–{end}")
        output_window = window_dir(sequence_dir, start, end)

        input_axis = fig.add_subplot(grid[row, 1])
        draw_input_stack(input_axis, frames, start, end)

        cloud_axis = fig.add_subplot(grid[row, 2], projection="3d")
        middle_index = min((start + end) // 2, len(trajectory) - 1)
        heading_deg = float(trajectory.iloc[middle_index]["corrected_yaw_deg"])
        cloud_path = output_window / "pointcloud_utm.ply"
        draw_pointcloud(cloud_axis, cloud_path, point_limit, heading_deg=heading_deg)

        matching_axis = fig.add_subplot(grid[row, 3])
        matching_path = choose_matching_image(output_window, mode)
        draw_matching(
            matching_axis,
            matching_path,
            "BEV" if mode == "orbit" else "倾斜热红外",
            output_window,
            mode,
            satellite_tif,
        )

        trajectory_axis = fig.add_subplot(grid[row, 4])
        draw_trajectory_on_satellite(
            trajectory_axis,
            trajectory,
            end,
            satellite,
            map_bounds,
            show_legend=True,
        )


def main() -> None:
    args = parse_args()
    configure_style()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    figure = plt.figure(figsize=(10.8, 11.2), constrained_layout=False)
    grid = figure.add_gridspec(
        nrows=11,
        ncols=5,
        width_ratios=(0.16, 1.20, 1.38, 2.00, 1.50),
        height_ratios=(0.18, 1.0, 1.0, 1.0, 0.22, 0.07, 0.18, 1.0, 1.0, 1.0, 0.22),
        left=0.004,
        right=0.995,
        bottom=0.025,
        top=0.978,
        hspace=0.035,
        wspace=0.004,
    )

    header_labels = ("输入窗口", "VGGT 重建", "图像匹配", "窗口传播")
    column_headers(
        figure,
        [grid[0, column] for column in range(5)],
        header_labels,
    )
    column_headers(
        figure,
        [grid[6, column] for column in range(5)],
        header_labels,
    )

    draw_panel(
        figure,
        grid,
        1,
        args.replay_root,
        args.data_root,
        args.satellite_tif,
        args.orbit_sequence,
        "orbit",
        args.point_limit,
    )
    draw_panel(
        figure,
        grid,
        7,
        args.replay_root,
        args.data_root,
        args.satellite_tif,
        args.forward_sequence,
        "forward",
        args.point_limit,
    )

    for row, label, vertical_position in (
        (4, "(a) 环绕运动", 0.52),
        (10, "(b) 前向运动", 0.52),
    ):
        axis = figure.add_subplot(grid[row, 1:])
        axis.axis("off")
        axis.text(
            0.5,
            vertical_position,
            label,
            ha="center",
            va="center",
            fontsize=12.5,
            fontweight="bold",
            color=DARK,
        )

    from matplotlib.text import Text
    for text in figure.findobj(match=Text):
        text.set_fontsize(text.get_fontsize() * args.font_scale)
    stem = args.output_dir / args.output_name
    png_path = stem.with_suffix(".png")
    pdf_path = stem.with_suffix(".pdf")
    figure.savefig(png_path, dpi=args.dpi, bbox_inches="tight", pad_inches=0.04)
    figure.savefig(pdf_path, dpi=args.dpi, bbox_inches="tight", pad_inches=0.04)
    plt.close(figure)
    print(png_path)
    print(pdf_path)


if __name__ == "__main__":
    main()
