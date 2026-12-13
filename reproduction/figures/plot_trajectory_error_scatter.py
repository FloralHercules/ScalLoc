"""Draw Figure 6 from audited per-trajectory means; no model inference."""
from pathlib import Path
from common import DATA_ROOT, OUTPUT_ROOT, REPO_ROOT, preferred_font
FONT = preferred_font()
import argparse
import csv
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
import numpy as np


METHODS = ["OrthoTrack", "DROID-SLAM", "DROID-SLAM-C", "Planar-H", "ScalLoc"]
LABELS = ["OrthoTrack", r"DROID-SLAM$^{\mathrm{S}}$", r"DROID-SLAM$^{\mathrm{R}}$",
          r"MINIMA$_{\mathrm{RoMa}}$ + Homography", "ScalLoc"]
COLORS = ["#C7408B", "#595959", "#009E73", "#D78C00", "#0072B2"]
MARKERS = ["^", "s", "P", "D", "o"]
METRICS = [("mean_position_error_m", "Mean Position Error (m)", "(a) Position Error"),
           ("mean_abs_yaw_error_deg", "Mean Absolute Yaw Error (deg)", "(b) Yaw Error")]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_ROOT / "scatter")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT / "scatter")
    args = parser.parse_args()
    rows = read_csv(args.data_dir / "trajectory_metrics.csv")
    means = {r["method"]: r for r in read_csv(args.data_dir / "overall_means.csv")}
    keyed = {(r["method"], int(r["trajectory_index"])): r for r in rows}
    assert len(rows) == len(keyed) == 1080
    for method in METHODS:
        assert int(means[method]["frame_count"]) == 28112
        assert int(means[method]["trajectory_count"]) == 216
        subset = [keyed[method, i] for i in range(1, 217)]
        assert sum(int(r["frame_count"]) for r in subset) == 28112
        for i, row in enumerate(subset):
            assert row["motion"] == ("Straight", "Curve", "Orbit")[i // 72]
            assert row["sequence"] == keyed["ScalLoc", i + 1]["sequence"]
        for metric, _, _ in METRICS:
            weighted = sum(int(r["frame_count"]) * float(r[metric]) for r in subset) / 28112
            assert abs(weighted - float(means[method][metric])) < 1e-8
    plt.rcParams.update({
        "font.family": FONT, "font.size": 11.2,
        "mathtext.fontset": "custom", "mathtext.rm": FONT,
        "mathtext.it": FONT + ":italic", "mathtext.bf": FONT + ":bold",
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.linewidth": .8, "axes.labelsize": 11.5,
        "xtick.labelsize": 10.5, "ytick.labelsize": 10.5,
    })
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 4.1), facecolor="white")
    fig.subplots_adjust(left=.080, right=.990, bottom=.24, top=.79, wspace=.28)
    offsets = np.linspace(-.28, .28, 5)
    x = np.arange(1, 217, dtype=float)
    ranges = {}
    for ax, (metric, ylabel, panel) in zip(axes, METRICS):
        all_values = np.asarray([float(r[metric]) for r in rows])
        assert np.isfinite(all_values).all() and np.all(all_values >= 0)
        is_yaw = metric == "mean_abs_yaw_error_deg"
        lo = -.02 if is_yaw else min(.8, float(all_values.min()) / 1.25)
        hi = max(1200 if metric == "mean_position_error_m" else 160, float(all_values.max()) * 1.2)
        ticks = [m * 10.0 ** exponent for exponent in range(-5, 6) for m in (1, 3)
                 if lo <= m * 10.0 ** exponent <= hi]
        if is_yaw:
            ticks = [0] + [v for v in ticks if v >= .1]
        ax.axvspan(72.5, 144.5, color="#F3F4F5", zorder=0)
        for boundary in (72.5, 144.5):
            ax.axvline(boundary, color="#A8A8A8", linewidth=.65, linestyle=(0, (2, 2)), zorder=1)
        for center, name in ((36.5, "Straight"), (108.5, "Curve"), (180.5, "Orbit")):
            ax.text(center, 1.025, name, transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=11.2)
        for offset, method, color, marker in zip(offsets, METHODS, COLORS, MARKERS):
            values = np.asarray([float(keyed[method, i][metric]) for i in range(1, 217)])
            ax.scatter(x + offset, values, s=12 if method == "ScalLoc" else 10,
                       marker=marker, color=color, alpha=.88 if method == "ScalLoc" else .64,
                       linewidths=0, zorder=4 if method == "ScalLoc" else 3)
            ax.axhline(float(means[method][metric]), color=color, linewidth=.85,
                       linestyle=(0, (4, 3)), alpha=.90, zorder=2)
        if is_yaw:
            ax.set_yscale("symlog", linthresh=.1, linscale=.45)
        else:
            assert all_values.min() > 0
            ax.set_yscale("log")
        ax.set_ylim(lo, hi)
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(0, 217)
        ax.set_xticks((1, 36, 72, 108, 144, 180, 216))
        ax.set_xlabel("Trajectory Index", labelpad=6)
        ax.set_ylabel(ylabel, labelpad=5)
        ax.tick_params(which="major", length=3, width=.65)
        ax.tick_params(which="minor", length=1.5, width=.4)
        ax.grid(axis="y", which="major", color="#D9DDE1", linewidth=.55, zorder=0)
        ax.text(.5, -.32, panel, transform=ax.transAxes,
                ha="center", va="top", fontsize=12.5, fontweight="bold")
        ranges[metric] = {"minimum": float(all_values.min()), "maximum": float(all_values.max()),
                          "axis_limits": [lo, hi], "points": len(all_values), "clipped_points": 0,
                          "zero_values": int(np.count_nonzero(all_values == 0)),
                          "scale": "linear from 0 to 0.1, logarithmic above 0.1" if is_yaw else "log"}
    handles = [Line2D([], [], color=c, marker=m, linestyle="none", markersize=7,
                      markeredgewidth=0, label=l) for c, m, l in zip(COLORS, MARKERS, LABELS)]
    fig.legend(handles=handles[:3], loc="upper center", bbox_to_anchor=(.53, 1.025),
               ncol=3, frameon=False, fontsize=11.8, columnspacing=1.6, handletextpad=.4)
    fig.legend(handles=handles[3:], loc="upper center", bbox_to_anchor=(.53, .94),
               ncol=2, frameon=False, fontsize=11.8, columnspacing=2.0, handletextpad=.4)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "trajectory_error_scatter"
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=.04,
                metadata={"Title": "Trajectory-wise errors of five localization methods"})
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=.04)
    plt.close(fig)
    audit = {"methods": dict(zip(METHODS, LABELS)), "statistics": "One trajectory-mean error per point; dashed line is pooled frame mean.",
             "no_inference": True, "ranges": ranges,
             "data_sha256": hashlib.sha256((args.data_dir / "trajectory_metrics.csv").read_bytes()).hexdigest(),
             "means_sha256": hashlib.sha256((args.data_dir / "overall_means.csv").read_bytes()).hexdigest(),
             "means": means}
    (args.output_dir / "plot_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps({"pdf": str(path.with_suffix(".pdf")), "ranges": ranges}, ensure_ascii=False))


if __name__ == "__main__":
    main()
