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
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image


ROOT = SOURCE_INPUTS
DEFAULT_OUTPUT_DIR = (
    ROOT / "Result" / "结果分析" / "paper_figures" / "motion_state_3d"
)

TRAJECTORY_COLOR = "#36B55C"
CAMERA_COLOR = "#2878B5"
VIEW_COLOR = "#00A6A6"
MOTION_COLOR = "#E87523"
GROUND_COLOR = "#F2F4F3"
GRID_COLOR = "#C9CFCD"
TEXT_COLOR = "#111111"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Draw paper-ready 3D illustrations of the two motion states."
    )
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT / "source" / Path(__file__).stem)
    parser.add_argument("--dpi", type=int, default=450)
    return parser.parse_args()


def normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(vector))
    return vector / max(norm, 1e-12)


def camera_basis(view_direction: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    forward = normalize(view_direction)
    reference = np.array([0.0, 0.0, 1.0])
    right = np.cross(forward, reference)
    if np.linalg.norm(right) < 1e-8:
        reference = np.array([0.0, 1.0, 0.0])
        right = np.cross(forward, reference)
    right = normalize(right)
    up = normalize(np.cross(right, forward))
    return forward, right, up


def draw_camera(
    axis,
    center: np.ndarray,
    view_direction: np.ndarray,
    scale: float = 0.68,
) -> None:
    forward, right, up = camera_basis(view_direction)
    image_center = center + forward * scale
    half_width = scale * 0.36
    half_height = scale * 0.27
    corners = np.asarray(
        [
            image_center - right * half_width - up * half_height,
            image_center + right * half_width - up * half_height,
            image_center + right * half_width + up * half_height,
            image_center - right * half_width + up * half_height,
        ]
    )
    for corner in corners:
        axis.plot(
            [center[0], corner[0]],
            [center[1], corner[1]],
            [center[2], corner[2]],
            color=CAMERA_COLOR,
            linewidth=1.05,
            alpha=0.88,
            zorder=7,
        )
    polygon = Poly3DCollection(
        [corners],
        facecolor=CAMERA_COLOR,
        edgecolor=CAMERA_COLOR,
        linewidth=0.7,
        alpha=0.12,
    )
    axis.add_collection3d(polygon)
    axis.scatter(
        [center[0]], [center[1]], [center[2]],
        s=17, color=CAMERA_COLOR, edgecolor="white", linewidth=0.55, zorder=10,
    )


def draw_ground(axis, limit: float = 6.2) -> None:
    grid = np.linspace(-limit, limit, 13)
    xx, yy = np.meshgrid(grid, grid)
    zz = np.zeros_like(xx)
    axis.plot_surface(
        xx,
        yy,
        zz,
        color=GROUND_COLOR,
        edgecolor=GRID_COLOR,
        linewidth=0.32,
        alpha=0.72,
        shade=False,
        zorder=0,
    )


def style_axis(axis, title: str) -> None:
    axis.set_title(title, fontsize=15, fontweight="bold", color=TEXT_COLOR, pad=14)
    axis.set_xlabel("East", labelpad=4)
    axis.set_ylabel("North", labelpad=4)
    axis.set_zlabel("Height", labelpad=5)
    axis.set_xlim(-6.2, 6.2)
    axis.set_ylim(-6.2, 6.2)
    axis.set_zlim(0.0, 6.8)
    axis.set_box_aspect((1.0, 1.0, 0.62))
    axis.view_init(elev=25, azim=-51)
    axis.set_proj_type("ortho")
    axis.grid(False)
    axis.xaxis.pane.set_alpha(0.0)
    axis.yaxis.pane.set_alpha(0.0)
    axis.zaxis.pane.set_alpha(0.0)
    axis.tick_params(labelsize=8, pad=0, colors=TEXT_COLOR)
    for axis_object in (axis.xaxis, axis.yaxis, axis.zaxis):
        axis_object.line.set_color("#444444")


def add_legend(figure: plt.Figure) -> None:
    handles = [
        Line2D([0], [0], color=TRAJECTORY_COLOR, linewidth=2.7, label="Camera trajectory"),
        Line2D([0], [0], color=MOTION_COLOR, linewidth=2.0, label="Motion direction"),
        Line2D([0], [0], color=VIEW_COLOR, linewidth=2.0, label="Horizontal viewing direction"),
        Line2D([0], [0], color=CAMERA_COLOR, linewidth=2.0, label="Camera frustum"),
    ]
    figure.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
        ncol=2,
        frameon=False,
        fontsize=9,
        handlelength=2.5,
        columnspacing=1.7,
    )


def save_figure(figure: plt.Figure, output_dir: Path, stem: str, dpi: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / f"{stem}.png"
    figure.savefig(
        png_path, dpi=dpi, bbox_inches="tight", pad_inches=0.02, transparent=True,
    )
    with Image.open(png_path) as image:
        rgba = image.convert("RGBA")
        mask = rgba.getchannel("A").point(lambda value: 255 if value > 4 else 0)
        bounds = mask.getbbox()
        if bounds is not None:
            margin = max(12, int(round(dpi * 0.05)))
            left = max(0, bounds[0] - margin)
            top = max(0, bounds[1] - margin)
            right = min(rgba.width, bounds[2] + margin)
            bottom = min(rgba.height, bounds[3] + margin)
            rgba.crop((left, top, right, bottom)).save(
                png_path, dpi=(dpi, dpi), quality=95,
            )
    figure.savefig(
        output_dir / f"{stem}.pdf", bbox_inches="tight",
        pad_inches=0.02, transparent=True,
    )
    plt.close(figure)


def draw_forward_state(output_dir: Path, dpi: int) -> None:
    positions = np.column_stack(
        [
            np.zeros(7),
            np.linspace(-4.7, 4.7, 7),
            np.full(7, 5.2),
        ]
    )
    view_3d = normalize(np.array([0.0, 0.82, -0.57]))
    figure = plt.figure(figsize=(5.2, 3.8), facecolor="white")
    axis = figure.add_subplot(111, projection="3d")
    axis.plot(
        positions[:, 0], positions[:, 1], positions[:, 2],
        color=TRAJECTORY_COLOR, linewidth=3.0, zorder=6,
    )

    for index in (0, 2, 4, 6):
        center = positions[index]
        draw_camera(axis, center, view_3d, scale=0.82)

    axis.set_xlim(-2.0, 2.0)
    axis.set_ylim(-5.5, 5.5)
    axis.set_zlim(4.0, 6.35)
    axis.set_box_aspect((0.42, 1.0, 0.28), zoom=1.0)
    axis.view_init(elev=22, azim=-51)
    axis.set_proj_type("ortho")
    axis.set_axis_off()
    figure.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    save_figure(figure, output_dir, "state_forward_motion_3d", dpi)


def draw_rotation_state(output_dir: Path, dpi: int) -> None:
    angles = np.deg2rad(np.linspace(-125.0, 125.0, 9))
    radius = 4.35
    positions = np.column_stack(
        [radius * np.cos(angles), radius * np.sin(angles), np.full(len(angles), 5.2)]
    )

    figure = plt.figure(figsize=(5.2, 3.8), facecolor="white")
    axis = figure.add_subplot(111, projection="3d")
    axis.plot(
        positions[:, 0], positions[:, 1], positions[:, 2],
        color=TRAJECTORY_COLOR, linewidth=3.0, zorder=6,
    )

    for index in (0, 2, 4, 6, 8):
        center = positions[index]
        view_3d = normalize(np.array([-center[0], -center[1], -center[2]]))
        draw_camera(axis, center, view_3d, scale=0.82)

    axis.set_xlim(-5.25, 5.25)
    axis.set_ylim(-5.25, 5.25)
    axis.set_zlim(4.0, 6.35)
    axis.set_box_aspect((1.0, 1.0, 0.28), zoom=1.0)
    axis.view_init(elev=22, azim=-51)
    axis.set_proj_type("ortho")
    axis.set_axis_off()
    figure.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    save_figure(figure, output_dir, "state_rotation_motion_3d", dpi)


def main() -> None:
    args = parse_args()
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [preferred_font(), "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "text.color": TEXT_COLOR,
            "axes.labelcolor": TEXT_COLOR,
            "axes.titlecolor": TEXT_COLOR,
            "xtick.color": TEXT_COLOR,
            "ytick.color": TEXT_COLOR,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    draw_forward_state(args.output_dir, args.dpi)
    draw_rotation_state(args.output_dir, args.dpi)
    print(f"Saved motion-state figures to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
