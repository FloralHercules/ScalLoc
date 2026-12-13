#!/usr/bin/env python3
"""生成 Thermal-UAV-v2 飞行轨迹的中文论文插图。"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA_ROOT, OUTPUT_ROOT, REPO_ROOT, preferred_font
SOURCE_INPUTS = DATA_ROOT / "source_inputs"

import argparse
import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.windows import Window, from_bounds


# 中文使用宋体，英文、数字和单位优先使用 Times New Roman。
plt.rcParams["font.family"] = [
    preferred_font(),
    "SimSun",
    "Microsoft YaHei",
    "DejaVu Sans",
]
plt.rcParams["mathtext.fontset"] = "stix"


ROUTE_COLORS = {
    "Straight": "#22B8CF",
    "Curve": "#FFD166",
    "Orbit": "#EF476F",
}
ROUTE_ORDER = ("Straight", "Curve", "Orbit")
ROUTE_LABELS = {
    "Straight": "直线",
    "Curve": "曲线",
    "Orbit": "环绕",
}
NAME_PATTERN = re.compile(
    r"^(?P<domain>Urban|Rural)_(?P<lighting>Day|Night)_"
    r"(?P<route>Straight|Curve|Orbit)_H(?P<height>\d+)_"
    r"P(?P<pitch>\d+)_S(?P<run>\d+)$"
)


@dataclass(frozen=True)
class Track:
    name: str
    route: str
    x: np.ndarray
    y: np.ndarray

    @property
    def center(self) -> tuple[float, float]:
        return float(np.median(self.x)), float(np.median(self.y))


def parse_args() -> argparse.Namespace:
    repo_root = SOURCE_INPUTS
    parser = argparse.ArgumentParser(
        description="Plot all Thermal-UAV-v2 trajectories on the georeferenced reference map."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=REPO_ROOT / "data/Thermal-Oblique/test/changsha",
        help="Directory containing the 216 sequence directories.",
    )
    parser.add_argument(
        "--reference-map",
        type=Path,
        default=REPO_ROOT / "data/maps/changsha/ref.tif",
        help="Georeferenced satellite GeoTIFF.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_ROOT / "source" / Path(__file__).stem,
        help="Directory for the PNG and PDF figures.",
    )
    parser.add_argument(
        "--output-name",
        default="thermal_uav_v2_trajectories_zh",
        help="Output filename without an extension.",
    )
    parser.add_argument(
        "--map-view",
        choices=("full", "tracks"),
        default="full",
        help="Use the complete reference map or crop around all trajectories.",
    )
    parser.add_argument(
        "--background-width",
        type=int,
        default=3600,
        help="Maximum raster width loaded from the large GeoTIFF.",
    )
    parser.add_argument("--dpi", type=int, default=600, help="PNG output resolution.")
    parser.add_argument(
        "--pdf-dpi",
        type=int,
        default=300,
        help="Raster background resolution in PDF; trajectories and text remain vector.",
    )
    parser.add_argument(
        "--max-png-mb",
        type=float,
        default=30.0,
        help="Maximum PNG size; adaptive lossless palette compression is used if needed.",
    )
    parser.add_argument(
        "--no-insets",
        action="store_true",
        help="Create only the overview panel.",
    )
    parser.add_argument(
        "--align-width",
        action="store_true",
        help="Size the overview panel to the map aspect so its width lines up with the insets.",
    )
    return parser.parse_args()


def classify_route(sequence_name: str) -> str:
    match = NAME_PATTERN.match(sequence_name)
    if not match:
        raise ValueError(f"Unexpected Thermal-UAV-v2 sequence name: {sequence_name}")
    return match.group("route")


def read_tracks(dataset_root: Path, transformer: Transformer) -> list[Track]:
    csv_paths = sorted(dataset_root.glob("*/Thermal_info.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"No sequence Thermal_info.csv files found under {dataset_root}")

    tracks: list[Track] = []
    for csv_path in csv_paths:
        lon_lat: list[tuple[float, float]] = []
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                try:
                    lon, lat = float(row["lon"]), float(row["lat"])
                except (KeyError, TypeError, ValueError):
                    continue
                if math.isfinite(lon) and math.isfinite(lat):
                    lon_lat.append((lon, lat))
        if len(lon_lat) < 2:
            print(f"Warning: skipping {csv_path.parent.name}; fewer than two valid coordinates")
            continue

        lon = np.asarray([point[0] for point in lon_lat])
        lat = np.asarray([point[1] for point in lon_lat])
        x, y = transformer.transform(lon, lat)
        tracks.append(
            Track(
                name=csv_path.parent.name,
                route=classify_route(csv_path.parent.name),
                x=np.asarray(x),
                y=np.asarray(y),
            )
        )
    return tracks


def bounds_for_tracks(tracks: list[Track], margin_fraction: float = 0.06) -> tuple[float, ...]:
    left = min(float(track.x.min()) for track in tracks)
    right = max(float(track.x.max()) for track in tracks)
    bottom = min(float(track.y.min()) for track in tracks)
    top = max(float(track.y.max()) for track in tracks)
    margin = margin_fraction * max(right - left, top - bottom)
    return left - margin, bottom - margin, right + margin, top + margin


def read_background(
    dataset: rasterio.DatasetReader,
    max_width: int,
    requested_bounds: tuple[float, float, float, float] | None = None,
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    if requested_bounds is None:
        window = Window(0, 0, dataset.width, dataset.height)
    else:
        window = from_bounds(*requested_bounds, transform=dataset.transform)
        window = window.round_offsets().round_lengths()
        window = window.intersection(Window(0, 0, dataset.width, dataset.height))
    scale = min(1.0, max_width / window.width)
    out_width = max(1, round(window.width * scale))
    out_height = max(1, round(window.height * scale))
    band_count = min(3, dataset.count)
    image = dataset.read(
        indexes=list(range(1, band_count + 1)),
        window=window,
        out_shape=(band_count, out_height, out_width),
        resampling=Resampling.bilinear,
    )
    image = np.moveaxis(image, 0, -1)
    if image.shape[-1] == 1:
        image = np.repeat(image, 3, axis=-1)
    image = image.astype(np.float32)
    if image.max() > 1.0:
        image /= np.iinfo(dataset.dtypes[0]).max

    # A restrained background preserves geographic context while keeping tracks legible.
    gray = np.sum(image[..., :3] * np.array([0.2126, 0.7152, 0.0722]), axis=-1, keepdims=True)
    image = np.clip((0.55 * image[..., :3] + 0.45 * gray) * 0.72, 0.0, 1.0)
    left, bottom, right, top = dataset.window_bounds(window)
    extent = (left, right, bottom, top)
    return image, extent


def representative_track(tracks: list[Track], route: str) -> Track:
    # These three locations are spatially separated, which keeps overview callouts readable.
    preferred_by_route = {
        "Straight": "Urban_Night_Straight_H200_P35_S01",
        "Curve": "Rural_Night_Curve_H200_P35_S01",
        "Orbit": "Urban_Day_Orbit_H200_P35_S01",
    }
    preferred = preferred_by_route[route]
    for track in tracks:
        if track.name == preferred:
            return track
    candidates = [track for track in tracks if track.route == route]
    candidates.sort(key=lambda track: track.name)
    return candidates[len(candidates) // 2]


def inset_bounds(track: Track) -> tuple[float, float, float, float]:
    left, right = float(track.x.min()), float(track.x.max())
    bottom, top = float(track.y.min()), float(track.y.max())
    width = max(right - left, 300.0)
    height = max(top - bottom, 300.0)
    size = max(width, height) * 1.28
    center_x, center_y = (left + right) / 2, (bottom + top) / 2
    return center_x - size / 2, center_y - size / 2, center_x + size / 2, center_y + size / 2


def plot_background(ax: plt.Axes, image: np.ndarray, extent: tuple[float, ...]) -> None:
    ax.imshow(image, extent=extent, origin="upper", interpolation="bilinear", rasterized=True)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def add_scale_bar(ax: plt.Axes, length_m: float = 1000.0) -> None:
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    margin_x = 0.045 * (x1 - x0)
    margin_y = 0.055 * (y1 - y0)
    start_x = x1 - margin_x - length_m
    y = y0 + margin_y
    ax.plot([start_x, start_x + length_m], [y, y], color="white", lw=4.2, solid_capstyle="butt")
    ax.plot([start_x, start_x + length_m], [y, y], color="#151515", lw=1.8, solid_capstyle="butt")
    ax.text(
        start_x + length_m / 2,
        y + 0.018 * (y1 - y0),
        f"{length_m / 1000:g} km",
        ha="center",
        va="bottom",
        color="white",
        fontsize=8,
        weight="bold",
        path_effects=[],
    )


def add_north_arrow(ax: plt.Axes) -> None:
    ax.annotate(
        "N",
        xy=(0.955, 0.94),
        xytext=(0.955, 0.84),
        xycoords="axes fraction",
        ha="center",
        va="center",
        color="white",
        fontsize=9,
        weight="bold",
        arrowprops={"arrowstyle": "-|>", "color": "white", "lw": 1.4},
    )


def draw_overview(
    ax: plt.Axes,
    tracks: list[Track],
    image: np.ndarray,
    extent: tuple[float, ...],
    view_bounds: tuple[float, ...],
    representatives: list[Track],
) -> None:
    plot_background(ax, image, extent)
    for route in ROUTE_ORDER:
        for track in (item for item in tracks if item.route == route):
            ax.plot(
                track.x,
                track.y,
                color=ROUTE_COLORS[route],
                lw=0.55,
                alpha=0.24,
                solid_capstyle="round",
                zorder=2,
            )
    left, bottom, right, top = view_bounds
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, top)

    for track in representatives:
        box_left, box_bottom, box_right, box_top = inset_bounds(track)
        ax.add_patch(
            Rectangle(
                (box_left, box_bottom),
                box_right - box_left,
                box_top - box_bottom,
                fill=False,
                edgecolor="white",
                linewidth=0.8,
                linestyle=(0, (4, 2)),
                alpha=0.9,
                zorder=4,
            )
        )

    legend_handles = [
        Line2D([0], [0], color=ROUTE_COLORS[route], lw=2.2, label=ROUTE_LABELS[route])
        for route in ROUTE_ORDER
    ]
    legend = ax.legend(
        handles=legend_handles,
        loc="upper left",
        ncol=3,
        frameon=True,
        borderpad=0.45,
        handlelength=1.6,
        columnspacing=1.1,
        fontsize=8,
    )
    legend.get_frame().set_facecolor("white")
    legend.get_frame().set_edgecolor("none")
    legend.get_frame().set_alpha(0.88)
    ax.text(
        0.012,
        0.018,
        "全部 216 条轨迹",
        transform=ax.transAxes,
        color="white",
        fontsize=9,
        weight="bold",
        ha="left",
        va="bottom",
    )
    add_scale_bar(ax)
    add_north_arrow(ax)


def draw_detail(
    ax: plt.Axes,
    representative: Track,
    tracks: list[Track],
    image: np.ndarray,
    extent: tuple[float, ...],
) -> None:
    plot_background(ax, image, extent)
    left, bottom, right, top = inset_bounds(representative)
    for track in tracks:
        intersects = not (
            float(track.x.max()) < left
            or float(track.x.min()) > right
            or float(track.y.max()) < bottom
            or float(track.y.min()) > top
        )
        if intersects:
            ax.plot(track.x, track.y, color="white", lw=0.45, alpha=0.17, zorder=2)
    color = ROUTE_COLORS[representative.route]
    ax.plot(representative.x, representative.y, color="#111111", lw=2.8, alpha=0.75, zorder=3)
    ax.plot(representative.x, representative.y, color=color, lw=1.65, zorder=4)
    ax.scatter(representative.x[0], representative.y[0], s=28, c=color, edgecolors="white", lw=0.8, zorder=5)
    ax.scatter(
        representative.x[-1],
        representative.y[-1],
        s=36,
        c=color,
        edgecolors="white",
        marker="s",
        lw=0.8,
        zorder=5,
    )
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, top)
    ax.text(
        0.025,
        0.955,
        ROUTE_LABELS[representative.route],
        transform=ax.transAxes,
        color="white",
        fontsize=8.5,
        weight="bold",
        ha="left",
        va="top",
    )
    ax.text(
        0.025,
        0.045,
        "起点  ●     终点  ■",
        transform=ax.transAxes,
        color="white",
        fontsize=7,
        ha="left",
        va="bottom",
    )


def create_figure(
    tracks: list[Track],
    image: np.ndarray,
    extent: tuple[float, ...],
    map_bounds: tuple[float, ...],
    include_insets: bool,
    align_width: bool,
    representatives: list[Track],
    detail_backgrounds: list[tuple[np.ndarray, tuple[float, ...]]],
) -> plt.Figure:
    margin = 0.006
    if include_insets:
        if align_width:
            # Size the overview panel to the map's aspect ratio so its rendered
            # width lines up with the three inset panels below, while keeping
            # the white gaps (wspace/hspace) between the panels.
            map_left, map_bottom, map_right, map_top = map_bounds
            map_aspect = (map_right - map_left) / (map_top - map_bottom)
            wspace = 0.025
            hspace = 0.025
            figure_width = 7.2
            grid_frac = 1.0 - 2.0 * margin
            grid_width = figure_width * grid_frac
            inset_height = grid_width / (3.0 + 2.0 * wspace)
            overview_height = grid_width / map_aspect
            figure_height = (overview_height + inset_height) * (1.0 + hspace / 2.0) / grid_frac

            figure = plt.figure(figsize=(figure_width, figure_height), facecolor="white")
            grid = figure.add_gridspec(
                2, 3, height_ratios=(overview_height, inset_height), hspace=hspace, wspace=wspace
            )
        else:
            figure = plt.figure(figsize=(7.2, 6.15), facecolor="white")
            grid = figure.add_gridspec(2, 3, height_ratios=(2.2, 1.0), hspace=0.025, wspace=0.025)
        overview_ax = figure.add_subplot(grid[0, :])
        detail_axes = [figure.add_subplot(grid[1, index]) for index in range(3)]
    else:
        figure, overview_ax = plt.subplots(figsize=(7.2, 4.9), facecolor="white")
        detail_axes = []

    draw_overview(overview_ax, tracks, image, extent, map_bounds, representatives if include_insets else [])
    for ax, representative, background in zip(
        detail_axes, representatives, detail_backgrounds
    ):
        detail_image, detail_extent = background
        draw_detail(ax, representative, tracks, detail_image, detail_extent)
    figure.subplots_adjust(left=margin, right=1.0 - margin, bottom=margin, top=1.0 - margin)
    return figure


def save_png_under_limit(
    figure: plt.Figure,
    output_path: Path,
    dpi: int,
    max_size_mb: float,
) -> tuple[float, str]:
    """Save a high-DPI PNG and reduce its palette only when the size limit requires it."""
    byte_limit = round(max_size_mb * 1024 * 1024)
    temporary_path = output_path.with_name(f".{output_path.stem}.uncompressed.png")
    figure.savefig(temporary_path, dpi=dpi, facecolor="white")
    compression = "RGB"
    try:
        with Image.open(temporary_path) as source:
            rgb = source.convert("RGB")
            rgb.save(
                output_path,
                format="PNG",
                optimize=True,
                compress_level=9,
                dpi=(dpi, dpi),
            )
            if output_path.stat().st_size > byte_limit:
                for colors in (256, 192, 160, 128, 96, 64):
                    quantized = rgb.quantize(
                        colors=colors,
                        method=Image.Quantize.MEDIANCUT,
                        dither=Image.Dither.FLOYDSTEINBERG,
                    )
                    quantized.save(
                        output_path,
                        format="PNG",
                        optimize=True,
                        compress_level=9,
                        dpi=(dpi, dpi),
                    )
                    compression = f"adaptive {colors}-color palette"
                    if output_path.stat().st_size <= byte_limit:
                        break
    finally:
        temporary_path.unlink(missing_ok=True)

    size_mb = output_path.stat().st_size / (1024 * 1024)
    if size_mb > max_size_mb:
        print(
            f"Warning: smallest PNG is {size_mb:.2f} MB, above the requested "
            f"{max_size_mb:.2f} MB limit"
        )
    return size_mb, compression


def main() -> None:
    args = parse_args()
    if args.background_width < 500:
        raise ValueError("--background-width must be at least 500 pixels")
    if args.dpi < 72:
        raise ValueError("--dpi must be at least 72")
    if args.pdf_dpi < 72:
        raise ValueError("--pdf-dpi must be at least 72")
    if args.max_png_mb <= 0:
        raise ValueError("--max-png-mb must be positive")

    with rasterio.open(args.reference_map) as dataset:
        if dataset.crs is None:
            raise ValueError(f"Reference map has no CRS: {args.reference_map}")
        transformer = Transformer.from_crs("EPSG:4326", dataset.crs, always_xy=True)
        tracks = read_tracks(args.dataset_root, transformer)
        image, extent = read_background(dataset, args.background_width)
        representatives = [representative_track(tracks, route) for route in ROUTE_ORDER]
        detail_backgrounds = (
            [read_background(dataset, 1600, inset_bounds(track)) for track in representatives]
            if not args.no_insets
            else []
        )
        map_bounds = (
            (dataset.bounds.left, dataset.bounds.bottom, dataset.bounds.right, dataset.bounds.top)
            if args.map_view == "full"
            else bounds_for_tracks(tracks)
        )

    if len(tracks) != 216:
        print(f"Warning: expected 216 trajectories, found {len(tracks)}")
    figure = create_figure(
        tracks,
        image,
        extent,
        map_bounds,
        not args.no_insets,
        args.align_width,
        representatives,
        detail_backgrounds,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    png_path = args.output_dir / f"{args.output_name}.png"
    pdf_path = args.output_dir / f"{args.output_name}.pdf"
    png_size_mb, png_compression = save_png_under_limit(
        figure, png_path, args.dpi, args.max_png_mb
    )
    try:
        figure.savefig(pdf_path, dpi=args.pdf_dpi, facecolor="white")
    except PermissionError:
        pdf_path = pdf_path.with_name(f"{pdf_path.stem}_compact.pdf")
        figure.savefig(pdf_path, dpi=args.pdf_dpi, facecolor="white")
        print(f"Warning: the original PDF was open; used {pdf_path.name} instead")
    plt.close(figure)
    print(f"Loaded {len(tracks)} trajectories")
    print(f"Saved {png_path} ({png_size_mb:.2f} MB, {png_compression}, {args.dpi} dpi)")
    print(f"Saved {pdf_path}")


if __name__ == "__main__":
    main()
