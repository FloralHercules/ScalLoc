"""Plot selected GT and predicted trajectories for publication examples."""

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

import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.lines import Line2D
from rasterio.enums import Resampling
from rasterio.windows import Window, from_bounds


SEQUENCE_PATTERN = re.compile(
    r"^(?P<scene>Urban|Rural)_(?P<lighting>Day|Night)_"
    r"(?P<motion>Straight|Curve|Orbit)_H(?P<height>\d+)_P(?P<pitch>\d+)_S(?P<sample>\d+)$"
)
METHOD_ORDER = ("ScalLoc", "OrthoTrack", "VGGT-SLAM")
DEFAULT_SEQUENCES = (
    "Urban_Night_Straight_H200_P35_S01",
    "Rural_Night_Curve_H200_P35_S01",
    "Urban_Day_Orbit_H200_P35_S01",
)
COLORS = {
    "GT": "#2FBF5B",
    "ScalLoc": "#0072B2",
    "OrthoTrack": "#CC79A7",
    "VGGT-SLAM": "#202020",
}
LINESTYLES = {
    "GT": "-",
    "ScalLoc": "-",
    "OrthoTrack": (0, (5, 1.5, 1, 1.5)),
    "VGGT-SLAM": (0, (3, 1.4)),
}


@dataclass(frozen=True)
class Trajectory:
    easting: np.ndarray
    northing: np.ndarray

    def finite_points(self) -> np.ndarray:
        points = np.column_stack((self.easting, self.northing))
        return points[np.all(np.isfinite(points), axis=1)]


def parse_args() -> argparse.Namespace:
    workspace = SOURCE_INPUTS
    parser = argparse.ArgumentParser(
        description="Plot selected comparison trajectories with an optional satellite background."
    )
    parser.add_argument(
        "--sequences",
        nargs="+",
        default=list(DEFAULT_SEQUENCES),
        help="Sequence directory names to plot, in panel order.",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=METHOD_ORDER,
        default=list(METHOD_ORDER),
        help="Prediction methods to include. GT is always shown.",
    )
    satellite_group = parser.add_mutually_exclusive_group()
    satellite_group.add_argument(
        "--satellite",
        dest="satellite",
        action="store_true",
        help="Overlay trajectories on the georeferenced satellite map (default).",
    )
    satellite_group.add_argument(
        "--no-satellite",
        dest="satellite",
        action="store_false",
        help="Use a clean background without satellite imagery.",
    )
    parser.set_defaults(satellite=True)
    parser.add_argument(
        "--bounds-source",
        choices=("all", "gt-scaloc", "gt"),
        default="all",
        help="Trajectories used to determine each panel extent.",
    )
    parser.add_argument(
        "--reference-map",
        type=Path,
        default=REPO_ROOT / "data/maps/changsha/ref.tif",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_ROOT / "source" / Path(__file__).stem,
    )
    parser.add_argument(
        "--output-name",
        default=None,
        help="Output stem. Defaults to selected_trajectories_satellite/plain.",
    )
    parser.add_argument("--columns", type=int, default=0, help="Panel columns; 0 selects automatically.")
    parser.add_argument("--margin-ratio", type=float, default=0.08)
    parser.add_argument("--minimum-margin-m", type=float, default=25.0)
    parser.add_argument("--background-width", type=int, default=1800)
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--font-scale", type=float, default=1.5,
                        help="Scale all figure text; 1 restores the original font sizes.")
    parser.add_argument(
        "--show-coordinates",
        action="store_true",
        help="Show UTM coordinate ticks instead of the clean paper layout.",
    )
    parser.add_argument(
        "--scalloc-dir", type=Path, default=SOURCE_INPUTS / "results"
    )
    parser.add_argument(
        "--orthotrack-csv",
        type=Path,
        default=(
            workspace
            / "Other_methods"
            / "logs"
            / "Orthotrack"
            / "experiments"
            / "full_gate_fix_20260822"
            / "OrthoTrack"
            / "batch_per_frame.csv"
        ),
    )
    parser.add_argument(
        "--vggt-slam-csv",
        type=Path,
        default=(
            workspace
            / "Other_methods"
            / "logs"
            / "VGGT-SLAM"
            / "experiments"
            / "full_persistent_20260825"
            / "VGGT-SLAM"
            / "batch_per_frame.csv"
        ),
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    invalid = [name for name in args.sequences if SEQUENCE_PATTERN.fullmatch(name) is None]
    if invalid:
        raise ValueError(f"Invalid sequence names: {invalid}")
    if len(set(args.sequences)) != len(args.sequences):
        raise ValueError("--sequences contains duplicates")
    if args.columns < 0:
        raise ValueError("--columns must be non-negative")
    if args.margin_ratio < 0 or args.minimum_margin_m < 0:
        raise ValueError("Margins must be non-negative")
    if args.background_width < 256:
        raise ValueError("--background-width must be at least 256")
    if not math.isfinite(args.font_scale) or args.font_scale <= 0:
        raise ValueError("--font-scale must be finite and positive")
    if args.dpi < 72:
        raise ValueError("--dpi must be at least 72")
    if args.satellite and not args.reference_map.exists():
        raise FileNotFoundError(args.reference_map)


def load_internal_sequence(result_dir: Path, sequence: str) -> tuple[Trajectory, Trajectory]:
    path = result_dir / sequence / "trajectory_per_frame_comparison.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(
        path,
        usecols=["frame_index", "gt_easting", "gt_northing", "corrected_easting", "corrected_northing"],
    ).sort_values("frame_index")
    gt = Trajectory(
        pd.to_numeric(frame["gt_easting"], errors="coerce").to_numpy(),
        pd.to_numeric(frame["gt_northing"], errors="coerce").to_numpy(),
    )
    prediction = Trajectory(
        pd.to_numeric(frame["corrected_easting"], errors="coerce").to_numpy(),
        pd.to_numeric(frame["corrected_northing"], errors="coerce").to_numpy(),
    )
    return gt, prediction


def load_external_results(path: Path, sequences: set[str]) -> dict[str, Trajectory]:
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(
        path,
        usecols=["sequence", "frame_index", "pred_easting", "pred_northing"],
    )
    frame = frame.loc[frame["sequence"].isin(sequences)]
    results: dict[str, Trajectory] = {}
    for sequence, group in frame.groupby("sequence", sort=False):
        group = group.sort_values("frame_index")
        results[str(sequence)] = Trajectory(
            pd.to_numeric(group["pred_easting"], errors="coerce").to_numpy(),
            pd.to_numeric(group["pred_northing"], errors="coerce").to_numpy(),
        )
    missing = sequences - set(results)
    if missing:
        raise RuntimeError(f"Missing sequences in {path}: {sorted(missing)}")
    return results


def load_trajectories(
    args: argparse.Namespace,
) -> tuple[dict[str, Trajectory], dict[str, dict[str, Trajectory]]]:
    gt_by_sequence: dict[str, Trajectory] = {}
    predictions = {method: {} for method in args.methods}
    internal_sources = {"ScalLoc": args.scalloc_dir}
    for sequence in args.sequences:
        gt, _ = load_internal_sequence(args.scalloc_dir, sequence)
        gt_by_sequence[sequence] = gt
        for method in args.methods:
            if method not in internal_sources:
                continue
            method_gt, method_prediction = load_internal_sequence(
                internal_sources[method], sequence
            )
            if len(method_gt.easting) != len(gt.easting):
                raise RuntimeError(f"{method}/{sequence}: frame-count mismatch")
            predictions[method][sequence] = method_prediction

    selected = set(args.sequences)
    external_sources = {
        "OrthoTrack": args.orthotrack_csv,
        "VGGT-SLAM": args.vggt_slam_csv,
    }
    for method, path in external_sources.items():
        if method in args.methods:
            predictions[method] = load_external_results(path, selected)
    return gt_by_sequence, predictions


def selected_bounds(
    sequence: str,
    gt: Trajectory,
    predictions: dict[str, dict[str, Trajectory]],
    methods: list[str],
    source: str,
    margin_ratio: float,
    minimum_margin_m: float,
) -> tuple[float, float, float, float]:
    tracks = [gt]
    if source == "all":
        tracks.extend(predictions[method][sequence] for method in methods)
    elif source == "gt-scaloc" and "ScalLoc" in methods:
        tracks.append(predictions["ScalLoc"][sequence])
    points = np.concatenate([track.finite_points() for track in tracks], axis=0)
    if len(points) == 0:
        raise RuntimeError(f"No finite coordinates for {sequence}")
    left, bottom = np.min(points, axis=0)
    right, top = np.max(points, axis=0)
    span = max(float(right - left), float(top - bottom), 1.0)
    margin = max(minimum_margin_m, margin_ratio * span)
    return left - margin, bottom - margin, right + margin, top + margin


def square_bounds(bounds: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    left, bottom, right, top = bounds
    size = max(right - left, top - bottom)
    center_x = (left + right) / 2
    center_y = (bottom + top) / 2
    return (
        center_x - size / 2,
        center_y - size / 2,
        center_x + size / 2,
        center_y + size / 2,
    )


def read_satellite_crop(
    dataset: rasterio.DatasetReader,
    bounds: tuple[float, float, float, float],
    max_width: int,
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    left = max(bounds[0], dataset.bounds.left)
    bottom = max(bounds[1], dataset.bounds.bottom)
    right = min(bounds[2], dataset.bounds.right)
    top = min(bounds[3], dataset.bounds.top)
    if left >= right or bottom >= top:
        raise ValueError("Selected trajectory bounds do not overlap the reference map")
    window = from_bounds(left, bottom, right, top, transform=dataset.transform)
    window = window.round_offsets().round_lengths().intersection(
        Window(0, 0, dataset.width, dataset.height)
    )
    scale = min(1.0, max_width / max(window.width, 1))
    out_width = max(1, round(window.width * scale))
    out_height = max(1, round(window.height * scale))
    band_count = min(dataset.count, 3)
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
    if np.issubdtype(np.dtype(dataset.dtypes[0]), np.integer):
        image /= np.iinfo(dataset.dtypes[0]).max
    elif np.nanmax(image) > 1.0:
        image /= np.nanmax(image)
    image = np.clip(image[..., :3], 0.0, 1.0)
    gray = np.sum(image * np.array([0.2126, 0.7152, 0.0722]), axis=-1, keepdims=True)
    image = 0.62 * image + 0.38 * gray
    image = np.clip(0.72 * image + 0.28, 0.0, 1.0)
    raster_left, raster_bottom, raster_right, raster_top = dataset.window_bounds(window)
    return image, (raster_left, raster_right, raster_bottom, raster_top)


def scale_bar_length(bounds: tuple[float, float, float, float]) -> float:
    width = bounds[2] - bounds[0]
    target = max(width * 0.22, 1.0)
    exponent = 10 ** math.floor(math.log10(target))
    return max(candidate * exponent for candidate in (1, 2, 5) if candidate * exponent <= target)


def add_scale_bar(axis: plt.Axes, bounds: tuple[float, float, float, float]) -> None:
    left, bottom, right, top = bounds
    length = scale_bar_length(bounds)
    x0 = left + 0.055 * (right - left)
    y0 = bottom + 0.06 * (top - bottom)
    line = axis.plot([x0, x0 + length], [y0, y0], color="black", linewidth=1.8, zorder=20)[0]
    line.set_path_effects([path_effects.Stroke(linewidth=3.2, foreground="white"), path_effects.Normal()])
    label = f"{length / 1000:g} km" if length >= 1000 else f"{length:g} m"
    text = axis.text(
        x0 + length / 2,
        y0 + 0.018 * (top - bottom),
        label,
        ha="center",
        va="bottom",
        fontsize=7,
        color="black",
        zorder=21,
    )
    text.set_path_effects([path_effects.withStroke(linewidth=2.2, foreground="white")])


def add_north_arrow(axis: plt.Axes) -> None:
    annotation = axis.annotate(
        "N",
        xy=(0.94, 0.94),
        xytext=(0.94, 0.80),
        xycoords="axes fraction",
        ha="center",
        va="center",
        fontsize=8,
        fontweight="bold",
        color="black",
        arrowprops={"arrowstyle": "-|>", "color": "black", "lw": 1.1},
        zorder=25,
    )
    annotation.set_path_effects([path_effects.withStroke(linewidth=2.2, foreground="white")])


def plot_track(axis: plt.Axes, track: Trajectory, label: str) -> None:
    linewidth = {"GT": 2.6, "VGGT-SLAM": 1.65, "OrthoTrack": 1.35, "ScalLoc": 1.9}[label]
    zorder = {"GT": 5, "OrthoTrack": 8, "VGGT-SLAM": 10, "ScalLoc": 11}[label]
    alpha = 0.76 if label == "ScalLoc" else (0.94 if label in ("GT", "VGGT-SLAM") else 0.86)
    stroke_alpha = 0.34 if label == "ScalLoc" else 0.62
    line = axis.plot(
        track.easting,
        track.northing,
        color=COLORS[label],
        linestyle=LINESTYLES[label],
        linewidth=linewidth,
        alpha=alpha,
        solid_capstyle="round",
        zorder=zorder,
    )[0]
    line.set_path_effects(
        [
            path_effects.Stroke(
                linewidth=linewidth + 1.15,
                foreground="white",
                alpha=stroke_alpha,
            ),
            path_effects.Normal(),
        ]
    )


def mark_endpoints(
    axis: plt.Axes,
    gt: Trajectory,
    predictions: dict[str, Trajectory],
    methods: list[str],
) -> None:
    points = gt.finite_points()
    if len(points) == 0:
        return
    start, end = points[0], points[-1]
    axis.scatter(
        [start[0]],
        [start[1]],
        s=34,
        marker="o",
        facecolor=COLORS["GT"],
        edgecolor="white",
        linewidth=1.2,
        zorder=30,
    )
    endpoint_tracks = [("GT", gt)] + [
        (method, predictions[method]) for method in reversed(methods)
    ]
    marker_sizes = np.linspace(58, 28, len(endpoint_tracks))
    for marker_index, ((label, track), marker_size) in enumerate(
        zip(endpoint_tracks, marker_sizes)
    ):
        track_points = track.finite_points()
        if len(track_points) == 0:
            continue
        endpoint = track_points[-1]
        axis.scatter(
            [endpoint[0]],
            [endpoint[1]],
            s=float(marker_size),
            marker="s",
            facecolor=COLORS[label],
            edgecolor="white",
            linewidth=1.15,
            alpha=0.9 if label != "ScalLoc" else 0.78,
            zorder=30 + marker_index,
        )
    for point, label, offset in ((start, "S", (4, 4)), (end, "E", (4, -9))):
        text = axis.annotate(
            label,
            xy=point,
            xytext=offset,
            textcoords="offset points",
            fontsize=7,
            fontweight="bold",
            color="black",
            zorder=31,
        )
        text.set_path_effects([path_effects.withStroke(linewidth=2.2, foreground="white")])


def metric_rows(
    sequences: list[str],
    gt_by_sequence: dict[str, Trajectory],
    predictions: dict[str, dict[str, Trajectory]],
    methods: list[str],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for sequence in sequences:
        gt = gt_by_sequence[sequence]
        for method in methods:
            prediction = predictions[method][sequence]
            count = min(len(gt.easting), len(prediction.easting))
            error = np.hypot(
                prediction.easting[:count] - gt.easting[:count],
                prediction.northing[:count] - gt.northing[:count],
            )
            error = error[np.isfinite(error)]
            rows.append(
                {
                    "sequence": sequence,
                    "method": method,
                    "frames": len(error),
                    "position_me": float(np.mean(error)),
                    "position_median": float(np.median(error)),
                    "position_p95": float(np.percentile(error, 95)),
                    "position_final": float(error[-1]),
                }
            )
    return rows


def write_metrics(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_latex(path: Path, pdf_name: str, panel_count: int) -> None:
    panel_word = "trajectory" if panel_count == 1 else "trajectories"
    lines = [
        r"\begin{figure*}[t]",
        r"\centering",
        rf"\includegraphics[width=\textwidth]{{figures/trajectory_examples/{pdf_name}}}",
        rf"\caption{{Qualitative trajectory comparison on selected Thermal-Oblique {panel_word}. Ground truth and predictions from all evaluated methods are shown in UTM coordinates.}}",
        r"\label{fig:selected_trajectory_comparison}",
        r"\end{figure*}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def create_figure(
    args: argparse.Namespace,
    gt_by_sequence: dict[str, Trajectory],
    predictions: dict[str, dict[str, Trajectory]],
) -> plt.Figure:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [preferred_font(), "Times", "DejaVu Serif"],
            "font.size": 8,
            "text.color": "black",
            "axes.labelcolor": "black",
            "axes.titlecolor": "black",
            "xtick.color": "black",
            "ytick.color": "black",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    panel_count = len(args.sequences)
    columns = args.columns or min(3, panel_count)
    columns = min(columns, panel_count)
    rows = math.ceil(panel_count / columns)
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(3.15 * columns, 3.05 * rows + 0.48),
        squeeze=False,
        facecolor="white",
    )
    flat_axes = axes.ravel()
    raster = rasterio.open(args.reference_map) if args.satellite else None
    try:
        for panel_index, sequence in enumerate(args.sequences):
            axis = flat_axes[panel_index]
            gt = gt_by_sequence[sequence]
            bounds = square_bounds(
                selected_bounds(
                    sequence,
                    gt,
                    predictions,
                    args.methods,
                    args.bounds_source,
                    args.margin_ratio,
                    args.minimum_margin_m,
                )
            )
            if raster is not None:
                image, extent = read_satellite_crop(raster, bounds, args.background_width)
                axis.imshow(
                    image,
                    extent=extent,
                    origin="upper",
                    interpolation="bilinear",
                    rasterized=True,
                    zorder=0,
                )
            else:
                axis.set_facecolor("#FAFAF8")
                axis.grid(True, color="#D8D8D5", linewidth=0.55, alpha=0.8, zorder=0)

            plot_track(axis, gt, "GT")
            for method in reversed(args.methods):
                plot_track(axis, predictions[method][sequence], method)
            mark_endpoints(
                axis,
                gt,
                {method: predictions[method][sequence] for method in args.methods},
                args.methods,
            )
            add_scale_bar(axis, bounds)
            add_north_arrow(axis)
            axis.set_xlim(bounds[0], bounds[2])
            axis.set_ylim(bounds[1], bounds[3])
            axis.set_aspect("equal", adjustable="box")
            if args.show_coordinates:
                axis.ticklabel_format(style="plain", useOffset=False)
                axis.tick_params(labelsize=6, length=2.5, width=0.6)
                axis.set_xlabel("Easting")
                axis.set_ylabel("Northing")
            else:
                axis.set_xticks([])
                axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_color("#303030")
                spine.set_linewidth(0.7)

        for axis in flat_axes[panel_count:]:
            axis.set_visible(False)
    finally:
        if raster is not None:
            raster.close()

    handles = [
        Line2D(
            [0],
            [0],
            color=COLORS[label],
            linestyle=LINESTYLES[label],
            linewidth={"GT": 2.6, "VGGT-SLAM": 1.65, "OrthoTrack": 1.35, "ScalLoc": 1.9}[label],
            alpha=0.76 if label == "ScalLoc" else 0.94,
            label=label,
        )
        for label in ("GT", *args.methods)
    ]
    figure.legend(
        handles=handles,
        loc="upper center",
        ncol=min(len(handles), 6),
        frameon=False,
        fontsize=8,
        handlelength=2.8,
        columnspacing=1.4,
        bbox_to_anchor=(0.5, 0.985),
    )
    figure.subplots_adjust(left=0.025, right=0.985, top=0.89, bottom=0.10, wspace=0.11, hspace=0.34)
    for panel_index in range(panel_count):
        position = flat_axes[panel_index].get_position()
        figure.text(
            (position.x0 + position.x1) / 2,
            position.y0 - 0.038,
            f"({chr(97 + panel_index)})",
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
            color="black",
        )
    # Scale explicit text sizes as well as labels inherited from rcParams.
    from matplotlib.text import Text
    for text in figure.findobj(match=Text):
        text.set_fontsize(text.get_fontsize() * args.font_scale)
    extra = max(0.0, args.font_scale - 1.0)
    figure.subplots_adjust(top=0.89 - 0.055 * extra, bottom=0.10 + 0.025 * extra)
    for panel_index, text in enumerate(figure.texts):
        position = flat_axes[panel_index].get_position()
        text.set_position(((position.x0 + position.x1) / 2,
                           position.y0 - 0.038 - 0.018 * extra))
    return figure


def main() -> None:
    args = parse_args()
    validate_args(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_name = args.output_name or (
        "selected_trajectories_satellite" if args.satellite else "selected_trajectories_plain"
    )

    gt_by_sequence, predictions = load_trajectories(args)
    metrics = metric_rows(args.sequences, gt_by_sequence, predictions, args.methods)
    figure = create_figure(args, gt_by_sequence, predictions)
    png_path = args.output_dir / f"{output_name}.png"
    pdf_path = args.output_dir / f"{output_name}.pdf"
    figure.savefig(png_path, dpi=args.dpi, bbox_inches="tight", facecolor="white")
    try:
        figure.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    except PermissionError:
        pdf_path = pdf_path.with_name(f"{pdf_path.stem}_updated.pdf")
        figure.savefig(pdf_path, bbox_inches="tight", facecolor="white")
        print(f"Primary PDF is open; wrote fallback PDF: {pdf_path}")
    plt.close(figure)

    write_metrics(args.output_dir / f"{output_name}_metrics.csv", metrics)
    write_latex(
        args.output_dir / f"{output_name}_figure.tex",
        pdf_path.name,
        len(args.sequences),
    )
    print(f"Plotted {len(args.sequences)} sequences and {len(args.methods)} methods")
    print(f"Satellite background: {args.satellite}")
    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")


if __name__ == "__main__":
    main()
