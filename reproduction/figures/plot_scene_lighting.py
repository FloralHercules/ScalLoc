"""Reproduce the five-method scene/lighting figure from audited frame metrics.

No inference, fitting, interpolation, or averaging of trajectory summaries.
The adjacent group_metrics.csv retains full precision; display rounding is last.
"""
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


GROUPS = ["Urban-Day", "Urban-Night", "Rural-Day", "Rural-Night"]
METHODS = ["OrthoTrack", "DROID-SLAM", "DROID-SLAM-C", "Planar-H", "ScalLoc"]
LABELS = ["OrthoTrack", r"DROID-SLAM$^{\mathrm{S}}$",
          r"DROID-SLAM$^{\mathrm{R}}$", r"MINIMA$_{\mathrm{RoMa}}$ + Homography", "ScalLoc"]
COLORS = ["#C7408B", "#595959", "#009E73", "#D78C00", "#0072B2"]
MARKERS = ["^", "s", "P", "D", "o"]
PANELS = [
    ("ME_m", "(a) ME", (10, 750), [10, 20, 50, 100, 200, 500]),
    ("MedE_m", "(b) MedE", (4, 650), [5, 10, 20, 50, 100, 200, 500]),
    ("pos_acc20_pct", "(c) Pos. Acc@20", (0, 105), [0, 20, 40, 60, 80, 100]),
    ("yaw_acc10_pct", "(d) Yaw Acc@10", (0, 110), [0, 20, 40, 60, 80, 100]),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT / "scene_lighting/group_metrics.csv")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT / "scene_lighting")
    args = parser.parse_args()
    with args.data.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    data = {(r["method"], r["group"]): r for r in rows}
    assert len(rows) == len(data) == 20
    expected_frames = [6910, 6799, 7121, 7282]
    for method in METHODS:
        for group, n in zip(GROUPS, expected_frames):
            row = data[(method, group)]
            assert int(row["trajectories"]) == 54
            assert int(row["expected_frames"]) == n
            assert int(row["position_frames"]) == int(row["yaw_frames"]) == n
    plt.rcParams.update({
        "font.family": FONT, "font.size": 12,
        "mathtext.fontset": "custom", "mathtext.rm": FONT,
        "mathtext.it": FONT + ":italic", "mathtext.bf": FONT + ":bold",
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": .85,
        "xtick.labelsize": 11.5, "ytick.labelsize": 11.5,
    })
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 6.8))
    fig.subplots_adjust(left=.075, right=.99, top=.875, bottom=.13, wspace=.20, hspace=.56)
    centers = np.arange(4, dtype=float)
    offsets = np.linspace(-.29, .29, 5)
    plotted = []
    for ax, (metric, title, ylim, ticks) in zip(axes.flat, PANELS):
        if metric in ("ME_m", "MedE_m"):
            ax.set_yscale("log")
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.tick_params(axis="y", which="minor", length=0)
        ax.set_ylim(*ylim)
        ax.set_xlim(-.52, 3.52)
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.set_xticks(centers, [g.replace("-", "\n") for g in GROUPS])
        ax.tick_params(axis="x", length=0, pad=7)
        ax.tick_params(axis="y", length=3)
        ax.set_xlabel(title, fontsize=13, fontweight="bold", labelpad=12)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DDE1E5", linewidth=.65)
        ax.axvline(1.5, color="#C9CDD2", linewidth=.85, linestyle=(0, (3, 4)), zorder=0)
        for mi, (method, label, color, marker) in enumerate(zip(METHODS, LABELS, COLORS, MARKERS)):
            values = np.array([float(data[(method, group)][metric]) for group in GROUPS])
            assert np.isfinite(values).all()
            x = centers + offsets[mi]
            ax.scatter(x, values, s=65 if method == "ScalLoc" else 53,
                       color=color, marker=marker, edgecolors="white", linewidths=.6, zorder=4)
            for group, value in zip(GROUPS, values):
                plotted.append({"method": method, "group": group, "metric": metric, "value": float(value)})
            if method == "ScalLoc":
                for gi, (xi, value) in enumerate(zip(x, values)):
                    below = metric == "pos_acc20_pct" and gi == 3
                    ax.annotate(f"{value:.2f}", (xi, value), xytext=(0, -11 if below else 8),
                                textcoords="offset points", ha="center", va="top" if below else "bottom",
                                color=color, fontsize=10.4, fontweight="bold", annotation_clip=False)
    handles = [Line2D([], [], color=c, marker=m, linestyle="none", markersize=8,
                      markeredgecolor="white", markeredgewidth=.6, label=l)
               for c, m, l in zip(COLORS, MARKERS, LABELS)]
    fig.legend(handles=handles[:3], loc="upper center", bbox_to_anchor=(.53, 1.0),
               ncol=3, frameon=False, fontsize=12.5, columnspacing=1.5, handletextpad=.4)
    fig.legend(handles=handles[3:], loc="upper center", bbox_to_anchor=(.53, .951),
               ncol=2, frameon=False, fontsize=12.5, columnspacing=2.0, handletextpad=.4)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.output_dir / "scene_lighting_five_methods"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=.04,
                metadata={"Title": "Scene and lighting comparison of five localization methods",
                          "Subject": "Frame-weighted metrics; no missing or fallback frames excluded"})
    fig.savefig(stem.with_suffix(".png"), dpi=240, bbox_inches="tight", pad_inches=.04)
    plt.close(fig)
    (args.output_dir / "figure_data.json").write_text(json.dumps({
        "source_csv": str(args.data.resolve()),
        "source_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "style": "Grouped points; no interpolation or connecting lines. Log scale only for ME and MedE.",
        "labels": "Only ScalLoc point values are annotated; every method is plotted with distinct color and shape.",
        "values": plotted,
    }, indent=2), encoding="utf-8")
    report = ["# Scene and lighting comparison", "", "Rendered from the bundled full-precision group_metrics.csv.",
              "Five configurations; 216 trajectories and 28112 frames per configuration.",
              "Source provenance and limitations: reproduction/figures/README.md."]
    (args.output_dir / "README.md").write_text("\n".join(report), encoding="utf-8")
    print(stem.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
