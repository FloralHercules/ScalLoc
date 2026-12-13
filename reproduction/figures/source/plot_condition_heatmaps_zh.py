"""Generate paper-ready condition statistics and Height x Pitch heatmaps."""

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
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.ticker import ScalarFormatter


NAME_PATTERN = re.compile(
    r"^(?P<scene>Urban|Rural)_(?P<lighting>Day|Night)_"
    r"(?P<motion>Straight|Curve|Orbit)_H(?P<height>\d+)_P(?P<pitch>\d+)_S\d+$"
)
MOTIONS = ("Straight", "Curve", "Orbit")
HEIGHTS = (150, 200, 250)
PITCHES = (30, 35, 40)


def parse_args() -> argparse.Namespace:
    workspace = SOURCE_INPUTS
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--result-dir",
        type=Path,
        default=SOURCE_INPUTS / "results",
        help="Directory containing batch_sequence_metrics.csv and trajectory outputs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_ROOT / "source" / Path(__file__).stem,
    )
    parser.add_argument("--font-scale", type=float, default=1.2,
                        help="Scale figure text relative to the original sizes.")
    args = parser.parse_args()
    if not np.isfinite(args.font_scale) or args.font_scale <= 0:
        parser.error("--font-scale must be finite and positive")
    return args


def load_sequence_names(result_dir: Path) -> list[str]:
    summary_path = result_dir / "batch_sequence_metrics.csv"
    with summary_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    names = []
    for row in rows:
        name = (row.get("dataset_name") or row.get("sequence") or "").strip()
        is_final_result = not row.get("kind") or row.get("kind") == "corrected"
        if is_final_result and NAME_PATTERN.fullmatch(name):
            names.append(name)
    if not names:
        raise RuntimeError(f"No valid sequence names found in {summary_path}")
    return list(dict.fromkeys(names))


def find_frame_csv(result_dir: Path, sequence: str) -> Path:
    candidates = list(result_dir.rglob(f"{sequence}/trajectory_per_frame_comparison.csv"))
    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected one per-frame CSV for {sequence}, found {len(candidates)}"
        )
    return candidates[0]


def load_records(result_dir: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for sequence in load_sequence_names(result_dir):
        metadata = NAME_PATTERN.fullmatch(sequence)
        assert metadata is not None
        frame_path = find_frame_csv(result_dir, sequence)
        with frame_path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))

        for row in rows:
            error = (
                row.get("corrected_position_error_m")
                or row.get("position_error_m")
                or row.get("position_error")
            )
            yaw_error = row.get("corrected_yaw_error_deg") or row.get("yaw_error_deg")
            if error in (None, "") or yaw_error in (None, ""):
                continue
            records.append(
                {
                    "scene": metadata.group("scene"),
                    "lighting": metadata.group("lighting"),
                    "motion": metadata.group("motion"),
                    "height": int(metadata.group("height")),
                    "pitch": int(metadata.group("pitch")),
                    "error": float(error),
                    "yaw_error": abs(float(yaw_error)),
                }
            )
    if not records:
        raise RuntimeError("No per-frame position errors were loaded")
    return records


def summarize(errors: list[float]) -> dict[str, float]:
    values = np.asarray(errors, dtype=float)
    return {
        "frames": float(values.size),
        "me": float(values.mean()),
        "sd": float(values.std(ddof=0)),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "r5": float(np.mean(values <= 5) * 100),
        "r10": float(np.mean(values <= 10) * 100),
        "r20": float(np.mean(values <= 20) * 100),
    }


def condition_statistics(
    records: list[dict[str, object]],
) -> dict[tuple[str, str], dict[str, float]]:
    grouped_position: dict[tuple[str, str], list[float]] = defaultdict(list)
    grouped_yaw: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in records:
        key = (str(row["scene"]), str(row["lighting"]))
        grouped_position[key].append(float(row["error"]))
        grouped_yaw[key].append(float(row["yaw_error"]))

    stats = {key: summarize(values) for key, values in grouped_position.items()}
    for key, yaw_errors in grouped_yaw.items():
        values = np.asarray(yaw_errors, dtype=float)
        stats[key].update(
            {
                "yaw_r3": float(np.mean(values <= 3) * 100),
                "yaw_r5": float(np.mean(values <= 5) * 100),
                "yaw_r10": float(np.mean(values <= 10) * 100),
            }
        )
    return stats


def height_pitch_statistics(
    records: list[dict[str, object]],
) -> dict[str, dict[str, np.ndarray]]:
    grouped: dict[tuple[str, int, int], list[float]] = defaultdict(list)
    for row in records:
        grouped[(str(row["motion"]), int(row["height"]), int(row["pitch"]))].append(
            float(row["error"])
        )

    matrices: dict[str, dict[str, np.ndarray]] = {}
    for motion in MOTIONS:
        me_matrix = np.full((len(HEIGHTS), len(PITCHES)), np.nan)
        acc20_matrix = np.full((len(HEIGHTS), len(PITCHES)), np.nan)
        for row_index, height in enumerate(HEIGHTS):
            for column_index, pitch in enumerate(PITCHES):
                errors = grouped[(motion, height, pitch)]
                if errors:
                    values = np.asarray(errors, dtype=float)
                    me_matrix[row_index, column_index] = np.mean(values)
                    acc20_matrix[row_index, column_index] = np.mean(values <= 20) * 100
        matrices[motion] = {"me": me_matrix, "acc20": acc20_matrix}
    return matrices


def write_condition_csv(
    output_path: Path, stats: dict[tuple[str, str], dict[str, float]]
) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "scene",
                "lighting",
                "frames",
                "me",
                "sd",
                "median",
                "p95",
                "r5",
                "r10",
                "r20",
                "yaw_r3",
                "yaw_r5",
                "yaw_r10",
            ]
        )
        for scene, lighting in (("Urban", "Day"), ("Urban", "Night"), ("Rural", "Day"), ("Rural", "Night")):
            values = stats[(scene, lighting)]
            writer.writerow(
                [scene, lighting, int(values["frames"])]
                + [
                    f"{values[key]:.4f}"
                    for key in (
                        "me",
                        "sd",
                        "median",
                        "p95",
                        "r5",
                        "r10",
                        "r20",
                        "yaw_r3",
                        "yaw_r5",
                        "yaw_r10",
                    )
                ]
            )


def write_latex_table(
    output_path: Path, stats: dict[tuple[str, str], dict[str, float]]
) -> None:
    def row(scene: str, lighting: str, scene_cell: str) -> str:
        value = stats[(scene, lighting)]
        accuracy = f'{value["r5"]:.2f} / {value["r10"]:.2f} / {value["r20"]:.2f}'
        yaw_accuracy = (
            f'{value["yaw_r3"]:.2f} / {value["yaw_r5"]:.2f} / {value["yaw_r10"]:.2f}'
        )
        me_sd = f'{value["me"]:.2f} \\pm {value["sd"]:.2f}'
        median = f'{value["median"]:.2f}'
        if (scene, lighting) == ("Urban", "Day"):
            accuracy = f"\\textbf{{{accuracy}}}"
            median = f"\\textbf{{{median}}}"
        if (scene, lighting) == ("Urban", "Night"):
            yaw_accuracy = f"\\textbf{{{yaw_accuracy}}}"
        if (scene, lighting) == ("Rural", "Day"):
            me_sd = f"\\mathbf{{{me_sd}}}"
        return (
            f"{scene_cell} & {lighting} & {accuracy} & {yaw_accuracy} & "
            f"${me_sd}$ & {median} \\\\"
        )

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Performance across scene and lighting conditions.}",
        r"\label{tab:scene_lighting}",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"\textbf{Scene} & \textbf{Lighting} & \makecell{\textbf{Pos.}\\\textbf{Acc@5/10/20}} & \makecell{\textbf{Yaw}\\\textbf{Acc@3/5/10}} & \textbf{ME $\pm$ SD} & \textbf{MedE} \\",
        r"\midrule",
        row("Urban", "Day", r"\multirow{2}{*}{Urban}"),
        row("Urban", "Night", ""),
        r"\midrule",
        row("Rural", "Day", r"\multirow{2}{*}{Rural}"),
        row("Rural", "Night", ""),
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_heatmap_csv(
    output_path: Path, matrices: dict[str, dict[str, np.ndarray]]
) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["motion", "height", "pitch", "me", "acc20"])
        for motion in MOTIONS:
            for row_index, height in enumerate(HEIGHTS):
                for column_index, pitch in enumerate(PITCHES):
                    writer.writerow([
                        motion,
                        height,
                        pitch,
                        f'{matrices[motion]["me"][row_index, column_index]:.4f}',
                        f'{matrices[motion]["acc20"][row_index, column_index]:.4f}',
                    ])


def write_figure_latex(output_path: Path) -> None:
    lines = [
        r"\begin{figure*}[t]",
        r"\centering",
        r"\includegraphics[width=\textwidth]{figures/height_pitch_heatmaps_zh_large_font.pdf}",
        r"\caption{不同飞行高度与俯仰角下直线、曲线和环绕轨迹的定位性能：(a) 平均位置误差；(b) 位置误差不超过 20 m 的帧占比。每行的三类轨迹使用统一色标。}",
        r"\label{fig:height_pitch_me}",
        r"\end{figure*}",
    ]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_heatmaps(
    output_dir: Path, matrices: dict[str, dict[str, np.ndarray]], font_scale: float = 1.2
) -> None:
    plt.rcParams.update(
        {
            "font.family": [preferred_font(), "SimSun", "Microsoft YaHei", "DejaVu Sans"],
            "font.serif": [preferred_font(), "Times", "DejaVu Serif"],
            "font.size": 7.5,
            "text.color": "black",
            "axes.labelcolor": "black",
            "axes.titlecolor": "black",
            "xtick.color": "black",
            "ytick.color": "black",
            "axes.labelsize": 8,
            "axes.titlesize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    me_cmap = LinearSegmentedColormap.from_list(
        "nature_teal",
        ["#f8faf8", "#e6f0ed", "#c7dfda", "#9fc9c3", "#6f9da3"],
        N=256,
    )
    acc_cmap = LinearSegmentedColormap.from_list(
        "nature_green",
        ["#f7fbf4", "#e5f2df", "#c5e1c1", "#91c6aa", "#5b9c90"],
        N=256,
    )
    me_norm = LogNorm(vmin=7, vmax=110)
    acc_norm = plt.Normalize(vmin=30, vmax=100)

    figure = plt.figure(figsize=(7.2, 4.55), facecolor="white")
    grid = figure.add_gridspec(
        2,
        4,
        width_ratios=(1, 1, 1, 0.055),
        height_ratios=(1, 1),
        wspace=0.46,
        hspace=0.72,
    )
    axes = [[figure.add_subplot(grid[row, column]) for column in range(3)] for row in range(2)]
    color_axes = [figure.add_subplot(grid[row, 3]) for row in range(2)]

    metric_settings = (
        ("me", "平均位置误差 (m)", me_cmap, me_norm, (10, 20, 40, 80)),
        ("acc20", "20 m 内定位准确率 (%)", acc_cmap, acc_norm, (50, 70, 90)),
    )
    for metric_index, (metric, metric_label, cmap, norm, ticks) in enumerate(metric_settings):
        image = None
        for motion_index, motion in enumerate(MOTIONS):
            axis = axes[metric_index][motion_index]
            matrix = matrices[motion][metric]
            image = axis.imshow(matrix, cmap=cmap, norm=norm, aspect="equal")
            axis.set_xticks(range(len(PITCHES)), labels=PITCHES)
            axis.set_yticks(range(len(HEIGHTS)), labels=HEIGHTS)
            axis.set_xlabel("俯仰角 (°)", labelpad=3)
            axis.set_ylabel("高度 (m)", labelpad=4)
            axis.set_title({"Straight": "直线轨迹", "Curve": "曲线轨迹", "Orbit": "环绕轨迹"}[motion], loc="center", fontweight="bold", fontsize=9.5, pad=5)

            axis.set_xticks(np.arange(-0.5, len(PITCHES), 1), minor=True)
            axis.set_yticks(np.arange(-0.5, len(HEIGHTS), 1), minor=True)
            axis.grid(which="minor", color="white", linewidth=1.0)
            axis.tick_params(which="both", length=0, pad=2)
            for spine in axis.spines.values():
                spine.set_linewidth(0.6)
                spine.set_color("#333333")

            for row_index in range(matrix.shape[0]):
                for column_index in range(matrix.shape[1]):
                    value = matrix[row_index, column_index]
                    axis.text(
                        column_index,
                        row_index,
                        f"{value:.2f}",
                        ha="center",
                        va="center",
                        color="black",
                        fontsize=7.2,
                        fontweight="medium",
                    )

        assert image is not None
        colorbar = figure.colorbar(image, cax=color_axes[metric_index], ticks=ticks)
        if metric == "me":
            colorbar.ax.yaxis.set_major_formatter(ScalarFormatter())
            colorbar.ax.minorticks_off()
        colorbar.set_label(metric_label, rotation=90, labelpad=5)
        colorbar.outline.set_linewidth(0.6)
        colorbar.ax.tick_params(length=2.5, width=0.6, pad=2)

    figure.subplots_adjust(left=0.075, right=0.965, bottom=0.14, top=0.96)
    row_center_x = (
        axes[0][0].get_position().x0 + axes[0][-1].get_position().x1
    ) / 2
    row_label_offset = 0.115
    for row_index, label in enumerate(("(a)", "(b)")):
        row_bottom = min(axis.get_position().y0 for axis in axes[row_index])
        figure.text(
            row_center_x,
            row_bottom - row_label_offset,
            label,
            ha="center",
            va="center",
            fontweight="bold",
            fontsize=11,
        )
    from matplotlib.text import Text
    for text in figure.findobj(match=Text):
        text.set_fontsize(text.get_fontsize() * font_scale)
    figure.savefig(output_dir / "height_pitch_heatmaps_zh_large_font.png", dpi=600, bbox_inches="tight")
    figure.savefig(output_dir / "height_pitch_heatmaps_zh_large_font.pdf", bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    records = load_records(args.result_dir)
    condition_stats = condition_statistics(records)
    matrices = height_pitch_statistics(records)

    write_condition_csv(args.output_dir / "scene_lighting_metrics.csv", condition_stats)
    write_latex_table(args.output_dir / "scene_lighting_table.tex", condition_stats)
    write_heatmap_csv(args.output_dir / "height_pitch_heatmaps_zh_large_font_metrics.csv", matrices)
    write_figure_latex(args.output_dir / "height_pitch_heatmaps_zh_large_font_figure.tex")
    plot_heatmaps(args.output_dir, matrices, args.font_scale)

    print(f"Loaded {len(records)} frames from {len(load_sequence_names(args.result_dir))} sequences")
    print(f"Artifacts written to: {args.output_dir}")


if __name__ == "__main__":
    main()
