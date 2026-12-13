"""Render separate persistent-bias and anchor-outage panels from audited points.

The archived combined figure is the numerical source. This portable split layout
reproduces its data, not the unarchived final manuscript typesetting operation.
"""
from __future__ import annotations

import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from common import DATA_ROOT, OUTPUT_ROOT, preferred_font

METRICS = ("ME", "MedE", "P95")
COLORS = ("#0072B2", "#D55E00", "#007F7B")
PANELS = {
    "E4": ("robustness_persistent_bias", "Persistent prior bias", 7),
    "E5": ("robustness_anchor_outage", "Consecutive anchor outage", 4),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT / "robustness" / "plot_points.csv")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT / "robustness")
    args = parser.parse_args()
    with args.data.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 33 or any(int(r["n_trajectories"]) != 12 or int(r["n_frames"]) != 1663 for r in rows):
        raise ValueError("Expected 33 points from 12 trajectories / 1663 frames per condition.")
    for row in rows:
        value = Decimal(row["value_m_raw"])
        if not value.is_finite() or value < 0:
            raise ValueError("Invalid error value")
        if str(value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)) != row["display_m_2dp"]:
            raise ValueError("Stored display value differs from raw numerical source")
    font = preferred_font()
    plt.rcParams.update({"font.family": font, "font.size": 10, "pdf.fonttype": 42,
                         "ps.fonttype": 42, "svg.fonttype": "path"})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_files = []
    for group, (stem, title, expected_count) in PANELS.items():
        subset = [r for r in rows if r["source_group"] == group]
        records = {(int(r["order"]), r["metric"]): r for r in subset}
        if len(records) != expected_count * 3 or set(records) != {(i, m) for i in range(expected_count) for m in METRICS}:
            raise ValueError(f"Incomplete or duplicate points for {group}")
        labels = [records[(i, "ME")]["condition_label"] for i in range(expected_count)]
        fig, ax = plt.subplots(figsize=(7.4, 1.6 + expected_count * .70))
        y = np.arange(expected_count)
        for index, (metric, color) in enumerate(zip(METRICS, COLORS)):
            values = [float(records[(i, metric)]["value_m_raw"]) for i in range(expected_count)]
            bars = ax.barh(y + (index - 1) * .23, values, height=.20, color=color, label=metric)
            ax.bar_label(bars, labels=[records[(i, metric)]["display_m_2dp"] for i in range(expected_count)],
                         padding=3, fontsize=9)
        maximum = max(float(r["value_m_raw"]) for r in subset)
        ax.set_xlim(0, maximum * 1.18)
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.set_xlabel("Position error (m)")
        ax.set_title(title, pad=30)
        ax.legend(ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.01))
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#DEE3E8", linewidth=.6)
        fig.tight_layout()
        for suffix in ("pdf", "png", "svg"):
            path = args.output_dir / f"{stem}.{suffix}"
            fig.savefig(path, dpi=240, bbox_inches="tight")
            output_files.append(path.name)
        plt.close(fig)
    report = {"ready": True, "points": len(rows), "trajectories_per_condition": 12,
              "frames_per_condition": 1663, "font": font,
              "source_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
              "outputs": output_files, "layout": "portable split redraw; not byte-identical manuscript typesetting",
              "aggregation": "pooled per-frame error within each condition; not trajectory macro means",
              "recovery_timing": "offline replay, not measured onboard latency"}
    (args.output_dir / "reproduction.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
