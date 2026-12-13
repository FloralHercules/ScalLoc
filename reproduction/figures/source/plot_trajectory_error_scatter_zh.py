"""绘制所有对比方法逐轨迹的位置误差与航向误差中文图。"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA_ROOT, OUTPUT_ROOT, REPO_ROOT, preferred_font
SOURCE_INPUTS = DATA_ROOT / "source_inputs"

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter


SEQUENCE_PATTERN = re.compile(
    r"^(?P<scene>Urban|Rural)_(?P<lighting>Day|Night)_"
    r"(?P<motion>Straight|Curve|Orbit)_H(?P<height>\d+)_P(?P<pitch>\d+)_S(?P<sample>\d+)$"
)
MOTION_ORDER = {"Straight": 0, "Curve": 1, "Orbit": 2}
METHOD_ORDER = ("ScalLoc", "Direct-only", "BEV-only", "OrthoTrack", "VGGT-SLAM")
COLORS = {
    "ScalLoc": "#0072B2",
    "Direct-only": "#009E73",
    "BEV-only": "#E69F00",
    "OrthoTrack": "#CC79A7",
    "VGGT-SLAM": "#5B5B5B",
}
MARKERS = {
    "ScalLoc": "D",
    "Direct-only": "o",
    "BEV-only": "s",
    "OrthoTrack": "^",
    "VGGT-SLAM": "P",
}


def parse_args() -> argparse.Namespace:
    workspace = SOURCE_INPUTS
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, default=SOURCE_INPUTS)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_ROOT / "source" / Path(__file__).stem,
    )
    parser.add_argument("--font-scale", type=float, default=1.2,
                        help="Scale all figure text; 1 uses the original font sizes.")
    parser.add_argument("--output-name", default="trajectory_error_scatter_zh")
    args = parser.parse_args()
    if not np.isfinite(args.font_scale) or args.font_scale <= 0:
        parser.error("--font-scale must be finite and positive")
    return args


def load_internal_summary(
    path: Path,
) -> tuple[dict[str, tuple[float, float]], tuple[float, float]]:
    values: dict[str, tuple[float, float]] = {}
    position_sum = 0.0
    position_count = 0
    yaw_sum = 0.0
    yaw_count = 0
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("kind") != "corrected":
                continue
            sequence = (row.get("dataset_name") or "").strip()
            if not SEQUENCE_PATTERN.fullmatch(sequence):
                continue
            values[sequence] = (
                float(row["position_mean_m"]),
                float(row["yaw_abs_mean_deg"]),
            )
            sequence_position_count = int(row["sample_count"])
            sequence_yaw_count = int(row["yaw_sample_count"])
            position_sum += float(row["position_mean_m"]) * sequence_position_count
            position_count += sequence_position_count
            yaw_sum += float(row["yaw_abs_mean_deg"]) * sequence_yaw_count
            yaw_count += sequence_yaw_count
    if position_count == 0 or yaw_count == 0:
        raise RuntimeError(f"No valid corrected samples in {path}")
    return values, (position_sum / position_count, yaw_sum / yaw_count)


def load_external_per_frame(
    path: Path,
) -> tuple[dict[str, tuple[float, float]], tuple[float, float]]:
    grouped_position: dict[str, list[float]] = defaultdict(list)
    grouped_yaw: dict[str, list[float]] = defaultdict(list)
    position_sum = 0.0
    position_count = 0
    yaw_sum = 0.0
    yaw_count = 0
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            sequence = (row.get("sequence") or "").strip()
            if not SEQUENCE_PATTERN.fullmatch(sequence):
                continue
            position = row.get("position_error_m")
            yaw = row.get("yaw_error_deg")
            if position not in (None, ""):
                position_value = float(position)
                grouped_position[sequence].append(position_value)
                position_sum += position_value
                position_count += 1
            if yaw not in (None, ""):
                yaw_value = abs(float(yaw))
                grouped_yaw[sequence].append(yaw_value)
                yaw_sum += yaw_value
                yaw_count += 1

    values: dict[str, tuple[float, float]] = {}
    for sequence in grouped_position:
        position_errors = grouped_position[sequence]
        yaw_errors = grouped_yaw[sequence]
        if position_errors and yaw_errors:
            values[sequence] = (
                float(np.mean(position_errors)),
                float(np.mean(yaw_errors)),
            )
    if position_count == 0 or yaw_count == 0:
        raise RuntimeError(f"No valid per-frame samples in {path}")
    return values, (position_sum / position_count, yaw_sum / yaw_count)


def sequence_sort_key(sequence: str) -> tuple[object, ...]:
    match = SEQUENCE_PATTERN.fullmatch(sequence)
    if match is None:
        return (99, sequence)
    return (
        MOTION_ORDER[match.group("motion")],
        match.group("scene"),
        match.group("lighting"),
        int(match.group("height")),
        int(match.group("pitch")),
        int(match.group("sample")),
    )


def load_all_methods(
    workspace: Path,
) -> tuple[
    dict[str, dict[str, tuple[float, float]]],
    dict[str, tuple[float, float]],
]:
    result_root = workspace / "Result"
    other_root = workspace / "Other_methods" / "logs"
    sources = {
        "ScalLoc": (
            load_internal_summary,
            result_root / "结果分析" / "batch_sequence_metrics.csv",
        ),
        "Direct-only": (
            load_internal_summary,
            result_root / "LY-only_20260822_222418" / "batch_sequence_metrics.csv",
        ),
        "BEV-only": (
            load_internal_summary,
            result_root / "BEV-only_20260823_024214" / "batch_sequence_metrics.csv",
        ),
        "OrthoTrack": (
            load_external_per_frame,
            other_root
            / "Orthotrack"
            / "experiments"
            / "full_gate_fix_20260822"
            / "OrthoTrack"
            / "batch_per_frame.csv",
        ),
        "VGGT-SLAM": (
            load_external_per_frame,
            other_root
            / "VGGT-SLAM"
            / "experiments"
            / "full_persistent_20260825"
            / "VGGT-SLAM"
            / "batch_per_frame.csv",
        ),
    }
    methods: dict[str, dict[str, tuple[float, float]]] = {}
    weighted_means: dict[str, tuple[float, float]] = {}
    for method, (loader, path) in sources.items():
        methods[method], weighted_means[method] = loader(path)

    expected = set(methods["ScalLoc"])
    for method, values in methods.items():
        missing = expected - set(values)
        extra = set(values) - expected
        if missing or extra:
            raise RuntimeError(
                f"{method} sequence mismatch: missing={len(missing)}, extra={len(extra)}"
            )
    if len(expected) != 216:
        raise RuntimeError(f"Expected 216 trajectories, found {len(expected)}")
    return methods, weighted_means


def write_data_csv(
    output_path: Path,
    sequences: list[str],
    methods: dict[str, dict[str, tuple[float, float]]],
) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "trajectory_index",
                "sequence",
                "motion",
                "method",
                "mean_position_error_m",
                "mean_abs_yaw_error_deg",
            ]
        )
        for index, sequence in enumerate(sequences, start=1):
            match = SEQUENCE_PATTERN.fullmatch(sequence)
            assert match is not None
            for method in METHOD_ORDER:
                position, yaw = methods[method][sequence]
                writer.writerow(
                    [index, sequence, match.group("motion"), method, f"{position:.6f}", f"{yaw:.6f}"]
                )


def add_motion_regions(axis: plt.Axes) -> None:
    axis.axvspan(72.5, 144.5, color="#f5f5f5", zorder=0)
    axis.axvline(72.5, color="#a8a8a8", linewidth=0.65, linestyle=(0, (2, 2)), zorder=1)
    axis.axvline(144.5, color="#a8a8a8", linewidth=0.65, linestyle=(0, (2, 2)), zorder=1)
    for center, label in ((36.5, "直线"), (108.5, "曲线"), (180.5, "环绕")):
        axis.text(
            center,
            0.975,
            label,
            transform=axis.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=7,
            color="#333333",
        )


def make_legend(axis: plt.Axes, means: dict[str, float], unit: str) -> None:
    handles = []
    for method in METHOD_ORDER:
        handles.append(
            Line2D(
                [0],
                [0],
                color=COLORS[method],
                marker=MARKERS[method],
                markersize=3.7,
                linewidth=0.8,
                linestyle=(0, (3, 2)),
                label=f"{method}: {means[method]:.2f} {unit}",
            )
        )
    legend = axis.legend(
        handles=handles,
        loc="lower right",
        frameon=True,
        framealpha=0.93,
        fontsize=6.2,
        borderpad=0.45,
        labelspacing=0.3,
        handlelength=2.3,
    )
    legend.get_frame().set_edgecolor("#c7c7c7")
    legend.get_frame().set_linewidth(0.5)


def plot_scatter(
    output_dir: Path,
    sequences: list[str],
    methods: dict[str, dict[str, tuple[float, float]]],
    weighted_means: dict[str, tuple[float, float]],
    font_scale: float = 1.2,
    output_name: str = "trajectory_error_scatter_zh",
) -> Path:
    plt.rcParams.update(
        {
            "font.family": [preferred_font(), "SimSun", "Microsoft YaHei", "DejaVu Sans"],
            "font.size": 7.5,
            "text.color": "black",
            "axes.labelcolor": "black",
            "axes.titlecolor": "black",
            "xtick.color": "black",
            "ytick.color": "black",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.05), facecolor="white")
    metric_settings = (
        (0, "平均位置误差 (m)", (0.8, 1200), (1, 3, 10, 30, 100, 300, 1000), "m"),
        (1, "平均绝对航向误差 (°)", (0.08, 160), (0.1, 0.3, 1, 3, 10, 30, 100), "°"),
    )
    base_x = np.arange(1, len(sequences) + 1, dtype=float)
    offsets = np.linspace(-0.28, 0.28, len(METHOD_ORDER))

    for axis, (metric_index, ylabel, ylim, yticks, unit) in zip(axes, metric_settings):
        add_motion_regions(axis)
        means: dict[str, float] = {}
        for offset, method in zip(offsets, METHOD_ORDER):
            values = np.asarray(
                [methods[method][sequence][metric_index] for sequence in sequences],
                dtype=float,
            )
            values = np.maximum(values, 1e-3)
            means[method] = weighted_means[method][metric_index]
            axis.scatter(
                base_x + offset,
                values,
                s=9 if method == "ScalLoc" else 7,
                marker=MARKERS[method],
                color=COLORS[method],
                alpha=0.72 if method == "ScalLoc" else 0.58,
                edgecolors="none",
                zorder=4 if method == "ScalLoc" else 3,
            )
            axis.axhline(
                means[method],
                color=COLORS[method],
                linewidth=0.8,
                linestyle=(0, (3, 2)),
                alpha=0.85,
                zorder=2,
            )

        axis.set_yscale("log")
        axis.set_ylim(*ylim)
        axis.set_yticks(yticks)
        axis.yaxis.set_major_formatter(ScalarFormatter())
        axis.yaxis.set_minor_formatter(plt.NullFormatter())
        axis.set_xlim(0, 217)
        axis.set_xticks((1, 36, 72, 108, 144, 180, 216))
        axis.set_xlabel("轨迹编号", fontsize=8.5)
        axis.set_ylabel(ylabel, fontsize=8.5)
        axis.grid(True, which="major", color="#d7d7d7", linewidth=0.55, alpha=0.8)
        axis.tick_params(which="major", length=2.5, width=0.6)
        for spine in axis.spines.values():
            spine.set_color("#3a3a3a")
            spine.set_linewidth(0.65)
        make_legend(axis, means, unit)

    figure.subplots_adjust(left=0.082, right=0.985, bottom=0.21, top=0.96, wspace=0.25)
    figure.text(0.285, 0.055, "(a) 位置误差", ha="center", va="center", fontweight="bold", fontsize=9)
    figure.text(0.785, 0.055, "(b) 航向误差", ha="center", va="center", fontweight="bold", fontsize=9)
    from matplotlib.text import Text
    for text in figure.findobj(match=Text):
        text.set_fontsize(text.get_fontsize() * font_scale)
    extra = max(0.0, font_scale - 1.0)
    figure.subplots_adjust(bottom=0.21 + 0.08 * extra, wspace=0.25 + 0.25 * extra)
    for axis, text in zip(axes, figure.texts):
        position = axis.get_position()
        text.set_x((position.x0 + position.x1) / 2)
    figure.savefig(output_dir / f"{output_name}.png", dpi=600, bbox_inches="tight")
    pdf_path = output_dir / f"{output_name}.pdf"
    try:
        figure.savefig(pdf_path, bbox_inches="tight")
    except PermissionError:
        pdf_path = output_dir / f"{output_name}_updated.pdf"
        figure.savefig(pdf_path, bbox_inches="tight")
        print(f"Primary PDF is open; wrote fallback PDF: {pdf_path}")
    plt.close(figure)
    return pdf_path


def write_figure_latex(output_path: Path, pdf_name: str) -> None:
    lines = [
        r"\begin{figure*}[t]",
        r"\centering",
        rf"\includegraphics[width=\textwidth]{{figures/{pdf_name}}}",
        r"\caption{所有对比方法的逐轨迹误差：（a）平均位置误差；（b）平均绝对航向误差。虚线表示各方法基于全部帧计算的加权平均误差，纵轴均采用对数尺度。}",
        r"\label{fig:trajectory_error_scatter_zh}",
        r"\end{figure*}",
    ]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    methods, weighted_means = load_all_methods(args.workspace)
    sequences = sorted(methods["ScalLoc"], key=sequence_sort_key)

    write_data_csv(args.output_dir / f"{args.output_name}_data.csv", sequences, methods)
    pdf_path = plot_scatter(args.output_dir, sequences, methods, weighted_means, args.font_scale, args.output_name)
    write_figure_latex(args.output_dir / f"{args.output_name}_figure.tex", pdf_path.name)

    print(f"Loaded {len(sequences)} common trajectories for {len(methods)} methods")
    for method in METHOD_ORDER:
        position, yaw = weighted_means[method]
        print(f"{method:12s} position={position:8.3f} m | yaw={yaw:7.3f} deg")
    print(f"Artifacts written to: {args.output_dir}")


if __name__ == "__main__":
    main()
