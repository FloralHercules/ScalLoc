from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA_ROOT, OUTPUT_ROOT, REPO_ROOT, preferred_font
SOURCE_INPUTS = DATA_ROOT / "source_inputs"

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image


ROOT = SOURCE_INPUTS
DEFAULT_OUTPUT_DIR = ROOT / "Result" / "结果分析" / "paper_figures" / "track_ba"

BLUE = "#2D7FB8"
GREEN = "#31B45B"
ORANGE = "#E87523"
GRAY = "#8A9196"
DARK = "#171717"
LIGHT_BLUE = "#EAF4FA"
LIGHT_GREEN = "#ECF8F0"
LIGHT_ORANGE = "#FFF3E8"
LIGHT_GRAY = "#F4F5F5"
TRACK_COLORS = ("#00A6A6", "#CC79A7", "#D99A00")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw the Track-BA method framework.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT / "source" / Path(__file__).stem)
    parser.add_argument("--dpi", type=int, default=450)
    return parser.parse_args()


def box(
    axis,
    xy: tuple[float, float],
    width: float,
    height: float,
    facecolor: str,
    edgecolor: str = "#555555",
    linewidth: float = 1.0,
    radius: float = 0.08,
    zorder: int = 1,
):
    patch = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        zorder=zorder,
    )
    axis.add_patch(patch)
    return patch


def arrow(
    axis,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str = DARK,
    linewidth: float = 1.35,
    linestyle: str = "-",
    connectionstyle: str = "arc3",
    mutation_scale: float = 12.0,
    zorder: int = 4,
) -> None:
    axis.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=mutation_scale,
            linewidth=linewidth,
            linestyle=linestyle,
            color=color,
            connectionstyle=connectionstyle,
            shrinkA=0,
            shrinkB=0,
            zorder=zorder,
        )
    )


def draw_lock(axis, center: tuple[float, float], scale: float = 1.0) -> None:
    x, y = center
    axis.add_patch(
        Arc(
            (x, y + 0.08 * scale),
            0.25 * scale,
            0.27 * scale,
            theta1=0,
            theta2=180,
            color=DARK,
            linewidth=1.15,
            zorder=9,
        )
    )
    axis.add_patch(
        Rectangle(
            (x - 0.15 * scale, y - 0.13 * scale),
            0.30 * scale,
            0.22 * scale,
            facecolor="white",
            edgecolor=DARK,
            linewidth=1.05,
            zorder=9,
        )
    )


def draw_camera(
    axis,
    center: tuple[float, float],
    direction: tuple[float, float],
    scale: float,
    color: str,
    linestyle: str = "-",
    alpha: float = 1.0,
    linewidth: float = 1.5,
    fill: bool = True,
    zorder: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    center_array = np.asarray(center, dtype=float)
    forward = np.asarray(direction, dtype=float)
    forward /= max(float(np.linalg.norm(forward)), 1e-12)
    side = np.array([-forward[1], forward[0]])
    image_center = center_array + forward * scale
    half_width = scale * 0.34
    corner_a = image_center + side * half_width
    corner_b = image_center - side * half_width

    axis.plot(
        [center_array[0], corner_a[0]], [center_array[1], corner_a[1]],
        color=color, linestyle=linestyle, linewidth=linewidth, alpha=alpha, zorder=zorder,
    )
    axis.plot(
        [center_array[0], corner_b[0]], [center_array[1], corner_b[1]],
        color=color, linestyle=linestyle, linewidth=linewidth, alpha=alpha, zorder=zorder,
    )
    axis.plot(
        [corner_a[0], corner_b[0]], [corner_a[1], corner_b[1]],
        color=color, linestyle=linestyle, linewidth=linewidth, alpha=alpha, zorder=zorder,
    )
    if fill and linestyle == "-":
        axis.fill(
            [center_array[0], corner_a[0], corner_b[0]],
            [center_array[1], corner_a[1], corner_b[1]],
            color=color,
            alpha=0.08 * alpha,
            zorder=zorder - 1,
        )
    axis.add_patch(
        Circle(
            center_array,
            radius=0.065 * scale,
            facecolor=color,
            edgecolor="white" if linestyle == "-" else color,
            linewidth=0.65,
            alpha=alpha,
            zorder=zorder + 1,
        )
    )
    return center_array, corner_a, corner_b


def draw_track_strip(axis) -> None:
    frame_x = (3.40, 5.02, 6.64)
    frame_y = 4.12
    frame_w = 1.18
    frame_h = 0.88
    observations = (
        ((0.29, 0.62), (0.69, 0.33), (0.49, 0.78)),
        ((0.36, 0.59), (0.61, 0.38), (0.55, 0.73)),
        ((0.43, 0.55), (0.53, 0.43), (0.61, 0.67)),
    )
    projected_offsets = ((-0.06, 0.04), (0.055, -0.035), (-0.04, -0.045))

    absolute_points: list[list[tuple[float, float]]] = []
    for frame_index, x in enumerate(frame_x):
        axis.add_patch(
            Rectangle(
                (x, frame_y), frame_w, frame_h,
                facecolor="#FBFCFC", edgecolor="#555555", linewidth=0.9, zorder=2,
            )
        )
        axis.text(
            x + frame_w / 2, frame_y + frame_h + 0.10,
            rf"$I_{frame_index}$", ha="center", va="bottom", fontsize=9.5,
        )
        frame_points: list[tuple[float, float]] = []
        for track_index, (px, py) in enumerate(observations[frame_index]):
            point = (x + px * frame_w, frame_y + py * frame_h)
            frame_points.append(point)
            offset = projected_offsets[track_index]
            predicted = (point[0] + offset[0], point[1] + offset[1])
            axis.plot(
                [predicted[0], point[0]], [predicted[1], point[1]],
                color=ORANGE, linewidth=1.0, alpha=0.92, zorder=5,
            )
            axis.plot(
                predicted[0], predicted[1], marker="x", markersize=4.6,
                markeredgewidth=1.0, color=ORANGE, zorder=6,
            )
            axis.plot(
                point[0], point[1], marker="o", markersize=5.0,
                markeredgewidth=0.65, markeredgecolor="white",
                color=TRACK_COLORS[track_index], zorder=7,
            )
        absolute_points.append(frame_points)

    for track_index, color in enumerate(TRACK_COLORS):
        points = [absolute_points[frame][track_index] for frame in range(3)]
        axis.plot(
            [point[0] for point in points], [point[1] for point in points],
            color=color, linewidth=0.85, linestyle=(0, (2, 2)), alpha=0.45, zorder=1,
        )

    axis.text(5.61, 3.90, r"cross-frame observations $\mathbf{u}_{i,j}$", ha="center", fontsize=8.5)
    axis.text(7.87, 4.63, "observed", color=DARK, fontsize=7.6, va="center")
    axis.plot(7.70, 4.63, marker="o", markersize=5, color=TRACK_COLORS[0])
    axis.text(7.87, 4.33, "projected", color=DARK, fontsize=7.6, va="center")
    axis.plot(7.70, 4.33, marker="x", markersize=5, color=ORANGE)
    axis.text(7.87, 4.03, "residual", color=DARK, fontsize=7.6, va="center")
    axis.plot([7.66, 7.78], [4.03, 4.03], color=ORANGE, linewidth=1.2)


def draw_sparse_geometry(axis) -> None:
    refined_centers = np.asarray(((3.75, 3.35), (5.45, 3.55), (7.15, 3.34)))
    initial_centers = refined_centers + np.asarray(((0.0, 0.0), (-0.25, 0.20), (0.28, 0.22)))
    landmarks = np.asarray(((4.36, 1.42), (5.56, 1.18), (6.75, 1.48)))

    axis.plot(
        refined_centers[:, 0], refined_centers[:, 1],
        color=BLUE, linewidth=1.35, alpha=0.45, zorder=2,
    )
    for frame_index, center in enumerate(refined_centers):
        if frame_index > 0:
            draw_camera(
                axis,
                tuple(initial_centers[frame_index]),
                (0.0, -1.0),
                0.55,
                GRAY,
                linestyle="--",
                alpha=0.75,
                linewidth=1.25,
                fill=False,
                zorder=3,
            )
            arrow(
                axis,
                tuple(initial_centers[frame_index]),
                tuple(center),
                color=ORANGE,
                linewidth=1.15,
                connectionstyle="arc3,rad=0.18",
                mutation_scale=9,
                zorder=5,
            )
        draw_camera(axis, tuple(center), (0.0, -1.0), 0.58, BLUE, zorder=7)
        axis.text(
            center[0], center[1] + 0.24,
            rf"$C_{frame_index}$", ha="center", fontsize=9.2, color=BLUE,
        )

    draw_lock(axis, (3.48, 3.72), scale=0.72)
    axis.text(3.18, 3.70, "fixed", ha="right", va="center", fontsize=7.8)

    for track_index, landmark in enumerate(landmarks):
        for center in refined_centers:
            axis.plot(
                [center[0], landmark[0]], [center[1], landmark[1]],
                color=TRACK_COLORS[track_index], linewidth=0.78,
                alpha=0.27, zorder=1,
            )
        axis.plot(
            landmark[0], landmark[1], marker="o", markersize=7.2,
            markeredgecolor="white", markeredgewidth=0.8,
            color=GREEN, zorder=8,
        )
        axis.text(
            landmark[0] + 0.10, landmark[1] - 0.17,
            rf"$\mathbf{{Z}}_{track_index + 1}$", fontsize=8.6, color=GREEN,
        )

    axis.plot([3.35, 3.64], [0.80, 0.80], color=GRAY, linestyle="--", linewidth=1.25)
    axis.text(3.73, 0.80, "VGGT pose", fontsize=7.7, va="center", color="#62686C")
    axis.plot([5.05, 5.34], [0.80, 0.80], color=BLUE, linewidth=1.5)
    axis.text(5.43, 0.80, "refined pose", fontsize=7.7, va="center", color=BLUE)
    axis.plot(6.83, 0.80, marker="o", markersize=6.6, color=GREEN)
    axis.text(6.98, 0.80, "sparse landmark", fontsize=7.7, va="center", color=GREEN)


def draw_vggt_input(axis) -> None:
    box(axis, (0.25, 0.68), 2.30, 4.72, LIGHT_GRAY, edgecolor="#555555", linewidth=1.1)
    axis.text(
        1.40, 5.10, "VGGT window\nreconstruction",
        ha="center", va="center", fontsize=11.0, fontweight="bold",
    )

    draw_camera(axis, (0.66, 4.18), (0.75, -0.66), 0.42, GRAY, linewidth=1.25)
    draw_camera(axis, (1.02, 4.31), (0.75, -0.66), 0.42, GRAY, linewidth=1.25)
    draw_camera(axis, (1.38, 4.42), (0.75, -0.66), 0.42, GRAY, linewidth=1.25)
    axis.text(1.70, 4.24, "Initial camera\nposes", fontsize=8.7, va="center")

    depth_x, depth_y = 0.54, 2.72
    for index, color in enumerate(("#DDEAF2", "#A9D2E5", "#66A9CC", "#347FAE")):
        axis.add_patch(
            Rectangle(
                (depth_x + index * 0.18, depth_y + index * 0.055),
                0.62,
                0.68,
                facecolor=color,
                edgecolor="white",
                linewidth=0.4,
                zorder=2 + index,
            )
        )
    axis.text(1.70, 3.08, "First-frame\ndepth", fontsize=8.7, va="center")

    for track_index, color in enumerate(TRACK_COLORS):
        xs = np.asarray((0.62, 0.96, 1.30))
        ys = 1.79 + track_index * 0.19 + np.asarray((0.03, -0.02, 0.04))
        axis.plot(xs, ys, color=color, linestyle=(0, (2, 2)), linewidth=0.85, alpha=0.7)
        axis.scatter(xs, ys, s=18, color=color, edgecolor="white", linewidth=0.45, zorder=5)
    axis.text(1.70, 2.03, "Cross-frame\n2D tracks", fontsize=8.7, va="center")

    box(axis, (0.72, 0.93), 1.36, 0.42, "white", edgecolor=BLUE, linewidth=1.0, radius=0.05)
    axis.text(1.40, 1.14, r"calibrated $\mathbf{K}$", ha="center", va="center", fontsize=8.8, color=BLUE)


def draw_update_loop(axis) -> None:
    axis.text(
        10.64, 5.08, r"Alternating optimization ($\times 2$)",
        ha="center", va="center", fontsize=10.3, fontweight="bold",
    )
    box(axis, (9.43, 3.38), 2.42, 1.40, LIGHT_BLUE, edgecolor=BLUE, linewidth=1.25)
    axis.text(10.64, 4.48, "Pose update", ha="center", fontsize=10.5, fontweight="bold", color=BLUE)
    axis.text(10.64, 4.08, "RANSAC-EPnP", ha="center", fontsize=8.8)
    axis.text(10.64, 3.78, "LM refinement on inliers", ha="center", fontsize=8.4)
    axis.text(10.64, 3.51, r"fix $\{\mathbf{Z}_j\}$; update $\{\mathbf{R}_i,\mathbf{t}_i\}$", ha="center", fontsize=7.8)

    box(axis, (9.43, 1.47), 2.42, 1.27, LIGHT_GREEN, edgecolor=GREEN, linewidth=1.25)
    axis.text(10.64, 2.42, "Landmark update", ha="center", fontsize=10.5, fontweight="bold", color="#208F45")
    axis.text(10.64, 2.02, "Multi-view triangulation", ha="center", fontsize=8.7)
    axis.text(10.64, 1.66, r"fix $\{\mathbf{R}_i,\mathbf{t}_i\}$; update $\{\mathbf{Z}_j\}$", ha="center", fontsize=7.8)

    arrow(axis, (11.87, 3.91), (11.87, 2.33), color=ORANGE, connectionstyle="arc3,rad=-0.34")
    arrow(axis, (9.40, 1.99), (9.40, 3.78), color=ORANGE, connectionstyle="arc3,rad=-0.34")
    box(axis, (9.43, 0.54), 2.42, 0.58, LIGHT_ORANGE, edgecolor=ORANGE, linewidth=1.0, radius=0.05)
    axis.text(10.64, 0.83, "PnP failure: retain VGGT pose", ha="center", va="center", fontsize=8.0)


def draw_output(axis) -> None:
    box(axis, (12.60, 1.35), 1.95, 3.24, "#F8FAFB", edgecolor="#555555", linewidth=1.1)
    axis.text(13.58, 4.30, "Track-BA output", ha="center", fontsize=10.8, fontweight="bold")
    draw_camera(axis, (13.06, 3.48), (0.55, -0.83), 0.52, BLUE, linewidth=1.5)
    draw_camera(axis, (13.48, 3.62), (0.55, -0.83), 0.52, BLUE, linewidth=1.5)
    draw_camera(axis, (13.90, 3.75), (0.55, -0.83), 0.52, BLUE, linewidth=1.5)
    axis.text(13.58, 2.87, "Refined window poses", ha="center", fontsize=8.8, color=BLUE)

    rng = np.random.default_rng(3)
    points = rng.normal(size=(42, 2)) * np.array([0.44, 0.20]) + np.array([13.57, 2.12])
    axis.scatter(points[:, 0], points[:, 1], s=4.2, color=GRAY, alpha=0.60, linewidths=0)
    axis.text(13.58, 1.62, "Dense point map retained", ha="center", fontsize=8.3, color="#62686C")


def create_figure() -> plt.Figure:
    figure, axis = plt.subplots(figsize=(14.7, 6.0), facecolor="none")
    axis.set_xlim(0.0, 14.8)
    axis.set_ylim(0.20, 5.90)
    axis.set_aspect("equal", adjustable="box")
    axis.axis("off")

    draw_vggt_input(axis)

    box(axis, (2.95, 0.50), 6.05, 5.15, "#FFFFFF", edgecolor="#444444", linewidth=1.15)
    axis.text(
        5.98, 5.43, "Track observations and sparse local geometry",
        ha="center", fontsize=10.8, fontweight="bold",
    )
    draw_track_strip(axis)
    draw_sparse_geometry(axis)

    draw_update_loop(axis)
    draw_output(axis)

    arrow(axis, (2.56, 4.18), (2.94, 4.18), color=GRAY)
    arrow(axis, (2.56, 3.08), (2.94, 3.08), color=GRAY)
    arrow(axis, (2.56, 2.00), (2.94, 2.00), color=GRAY)
    arrow(axis, (2.08, 1.14), (2.94, 1.14), color=BLUE)
    arrow(axis, (9.01, 3.82), (9.42, 3.82), color=BLUE)
    arrow(axis, (11.87, 3.02), (12.59, 3.02), color=BLUE)

    axis.text(2.74, 1.38, "initialize", ha="center", va="bottom", fontsize=7.4, color=BLUE)
    return figure


def save_figure(figure: plt.Figure, output_dir: Path, dpi: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / "track_ba_framework.png"
    pdf_path = output_dir / "track_ba_framework.pdf"
    svg_path = output_dir / "track_ba_framework.svg"
    figure.savefig(png_path, dpi=dpi, bbox_inches="tight", pad_inches=0.02, transparent=True)
    figure.savefig(pdf_path, bbox_inches="tight", pad_inches=0.02, transparent=True)
    figure.savefig(svg_path, bbox_inches="tight", pad_inches=0.02, transparent=True)
    with Image.open(png_path) as image:
        rgba = image.convert("RGBA")
        mask = rgba.getchannel("A").point(lambda value: 255 if value > 4 else 0)
        bounds = mask.getbbox()
        if bounds is not None:
            margin = max(12, int(round(dpi * 0.04)))
            crop = (
                max(0, bounds[0] - margin),
                max(0, bounds[1] - margin),
                min(rgba.width, bounds[2] + margin),
                min(rgba.height, bounds[3] + margin),
            )
            rgba.crop(crop).save(png_path, dpi=(dpi, dpi))
    plt.close(figure)


def main() -> None:
    args = parse_args()
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [preferred_font(), "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 9,
            "text.color": DARK,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    figure = create_figure()
    save_figure(figure, args.output_dir, args.dpi)
    print(f"Saved Track-BA framework to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
