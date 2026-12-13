"""Plot retained branch-candidate diagnostics from the original 216 trajectories.

This script only reads audited offline results and does not run localization.
Reproduce: python plot_anchor_candidates_216.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from common import DATA_ROOT, OUTPUT_ROOT, REPO_ROOT, preferred_font
FONT = preferred_font()

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch
import numpy as np

BASE = "anchor_candidate_outcomes_216"
CATEGORIES = ("accepted_good", "accepted_bad", "rejected_good", "rejected_bad")
COLORS = ("#65B9AA", "#E79C80", "#F0CC72", "#77A9D3")
LABELS = ("Accepted, position error < 20 m", "Accepted, position error ≥ 20 m",
          "Rejected, position error < 20 m", "Rejected, position error ≥ 20 m")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    script = Path(__file__).resolve()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA_ROOT / "anchor_candidates")
    parser.add_argument("--output", "--output-dir", type=Path, default=OUTPUT_ROOT / "anchor_candidates")
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    csv_path, validation_path = source / "pie_data.csv", source / "validation_public.json"
    validation = json.loads(validation_path.read_text(encoding="utf-8-sig"))
    assert validation["ready"] and not validation["errors"]
    assert validation["sequences"] == 216 and validation["windows"] == 2618
    assert validation["threshold_m"] == 20
    assert sha256(csv_path) == validation["artifacts"]["pie_data.csv"]["sha256"]
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8-sig", newline="")))
    assert len(rows) == 8
    plt.rcParams.update({"font.family": FONT, "font.size": 10,
                         "pdf.fonttype": 42, "ps.fonttype": 42,
                         "svg.fonttype": "none", "text.color": "#20252A",
                         "figure.facecolor": "white", "axes.facecolor": "white"})
    fig = plt.figure(figsize=(18 / 2.54, 9 / 2.54))
    all_labels = []
    audit_rows = []
    axes = [fig.add_axes((0.015, 0.13, 0.475, 0.72)),
            fig.add_axes((0.51, 0.13, 0.475, 0.72))]
    for panel, (branch, ax) in enumerate(zip(("Direct", "BEV"), axes)):
        by_category = {r["category"]: r for r in rows if r["branch"] == branch}
        assert set(by_category) == set(CATEGORIES)
        counts = [int(by_category[c]["count"]) for c in CATEGORIES]
        n = sum(counts)
        assert n == {"Direct": 1673, "BEV": 1009}[branch]
        archived = next(x for x in validation["branch_counts"] if x["branch"] == branch)
        for category, count in zip(CATEGORIES, counts):
            record = by_category[category]
            assert count == archived[category]
            assert int(record["branch_denominator"]) == n
            assert abs(float(record["pct_of_branch"]) - 100 * count / n) < 1e-10
            assert record["comparison"] == "error < threshold"
            audit_rows.append({"branch": branch, "category": category, "count": count,
                               "denominator": n, "percentage": f"{100 * count / n:.2f}"})
        wedges, _ = ax.pie(counts, colors=COLORS, startangle=90, counterclock=False,
                           wedgeprops={"width": 0.44, "edgecolor": "white", "linewidth": 1.0},
                           normalize=True, radius=1)
        for i, (wedge, count) in enumerate(zip(wedges, counts)):
            angle = np.deg2rad((wedge.theta1 + wedge.theta2) / 2)
            x, y = np.cos(angle), np.sin(angle)
            label = f"{count}\n{100 * count / n:.2f}%"
            if branch == "Direct" and i in (2, 3):
                tx, ty = (-0.94, 1.20) if i == 2 else (0.94, 1.20)
                text = ax.annotate(label, xy=(x * 1.01, y * 1.01), xytext=(tx, ty),
                                   fontsize=10, ha="center", va="center", linespacing=1.05,
                                   arrowprops={"arrowstyle": "-", "color": "#66717B", "lw": 0.75,
                                               "connectionstyle": "angle,angleA=0,angleB=90,rad=0"})
            elif branch == "BEV" and i == 2:
                text = ax.annotate(label, xy=(x * 1.01, y * 1.01), xytext=(-1.28, -0.03),
                                   fontsize=10, ha="center", va="center", linespacing=1.05,
                                   arrowprops={"arrowstyle": "-", "color": "#66717B", "lw": 0.75})
            else:
                text = ax.text(x * 0.78, y * 0.78, label, ha="center", va="center",
                               fontsize=10.5, linespacing=1.1)
            all_labels.append(text)
        all_labels.append(ax.text(0, 0.06, f"{n:,}", fontsize=15, ha="center", va="center", fontweight="bold"))
        all_labels.append(ax.text(0, -0.17, "Anchor candidates", fontsize=9, ha="center", va="center"))
        ax.set_xlim(-1.58, 1.58)
        ax.set_ylim(-1.16, 1.43)
        ax.set_aspect("equal")
        ax.axis("off")
        all_labels.append(fig.text(0.2525 if panel == 0 else 0.7475, 0.065,
                                   "(a) Direct" if panel == 0 else "(b) BEV", fontsize=11,
                                   fontweight="bold", ha="center", va="center"))
    # Column-major legend ordering preserves accepted/rejected pairs on each row.
    legend_order = (0, 2, 1, 3)
    legend = fig.legend([Patch(facecolor=COLORS[i], edgecolor="none") for i in legend_order],
                       [LABELS[i] for i in legend_order], loc="upper center",
                       bbox_to_anchor=(0.5, 0.995), ncol=2, frameon=False,
                       handlelength=1.25, handletextpad=0.5, columnspacing=1.65,
                       borderaxespad=0, labelspacing=0.55, fontsize=10)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    # Text-only extents: Annotation.get_window_extent also includes its leader line.
    from matplotlib.text import Text
    label_boxes = [(t.get_text(), Text.get_window_extent(t, renderer).frozen()) for t in all_labels]
    collisions = []
    for i, (name, box) in enumerate(label_boxes):
        for other_name, other in label_boxes[i + 1:]:
            if box.overlaps(other):
                collisions.append((name, other_name))
    assert not collisions, collisions
    fig_box = fig.bbox
    assert all(fig_box.contains(b.x0, b.y0) and fig_box.contains(b.x1, b.y1) for _, b in label_boxes)
    legend_box = legend.get_window_extent(renderer)
    assert all(not b.overlaps(legend_box) for _, b in label_boxes)
    for extension in ("pdf", "png", "svg"):
        fig.savefig(output / f"{BASE}.{extension}", dpi=350, facecolor="white")
    plt.close(fig)
    with (output / f"{BASE}_data.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(audit_rows[0]))
        writer.writeheader()
        writer.writerows(audit_rows)
    report = {"ready": True, "sample": "original 216 trajectories", "windows": 2618,
              "scope": validation["scope"], "threshold_m": 20, "comparison": "error < threshold",
              "percent_denominator": "all retained candidates within each branch",
              "dimensions_cm": [18, 9], "font": FONT, "minimum_font_pt": 9,
              "text_collisions": collisions, "all_labels_inside_figure": True,
              "all_labels_clear_of_legend": True,
              "input_sha256": {p.name: sha256(p) for p in (csv_path, validation_path)},
              "output_sha256": {f"{BASE}.{ext}": sha256(output / f"{BASE}.{ext}") for ext in ("pdf", "png", "svg")},
              "script_sha256": sha256(script), "data": audit_rows}
    (output / f"{BASE}_audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"ready": True, "output": str(output), "counts": {"Direct": 1673, "BEV": 1009}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
