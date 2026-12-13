"""Figure 7: three selected trajectories, GT + five methods on shared maps.

All coordinates are archived UTM predictions. No re-alignment, smoothing,
frame selection, or method-specific map bounds are applied by this script.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from common import DATA_ROOT, OUTPUT_ROOT, REPO_ROOT, preferred_font
FONT = preferred_font()

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window, from_bounds

SEQUENCES = ["Rural_Night_Straight_H250_P30_S02", "Urban_Day_Curve_H150_P30_S01",
             "Urban_Day_Orbit_H150_P40_S01"]
METHODS = ["GT", "OrthoTrack", "DROID-SLAM", "DROID-SLAM-C", "Planar-H", "ScalLoc"]
LABELS = ["(a) GT", "(b) OrthoTrack", r"(c) DROID-SLAM$^{\mathrm{S}}$",
          r"(d) DROID-SLAM$^{\mathrm{R}}$", "(e) MINIMA$_{\\mathrm{RoMa}}$\n+ Homography", "(f) ScalLoc"]
GT_COLOR, PRED_COLOR = "#159A6B", "#E44B4B"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def common_bounds(tracks):
    xy = np.concatenate(list(tracks.values()))
    minimum, maximum = xy.min(axis=0), xy.max(axis=0)
    center = (maximum + minimum) / 2
    span = float((maximum - minimum).max())
    side = span + 2 * max(20., span * .065)
    return [float(center[0] - side / 2), float(center[1] - side / 2),
            float(center[0] + side / 2), float(center[1] + side / 2)]


def satellite_crop(dataset, bounds):
    # Shared north-up map window, without geometrically warping the RGB raster.
    if not (dataset.bounds.left <= bounds[0] < bounds[2] <= dataset.bounds.right and
            dataset.bounds.bottom <= bounds[1] < bounds[3] <= dataset.bounds.top):
        raise ValueError("Selected full trajectories extend outside the reference map")
    window = from_bounds(*bounds, transform=dataset.transform).round_offsets().round_lengths()
    window = window.intersection(Window(0, 0, dataset.width, dataset.height))
    ratio = min(1., 900. / window.width)
    image = dataset.read([1, 2, 3], window=window,
                         out_shape=(3, round(window.height * ratio), round(window.width * ratio)),
                         resampling=Resampling.bilinear)
    image = np.moveaxis(image, 0, -1).astype(float)
    if np.issubdtype(np.dtype(dataset.dtypes[0]), np.integer):
        image /= np.iinfo(dataset.dtypes[0]).max
    elif image.max() > 1:
        image /= image.max()
    gray = np.sum(image * np.array([.2126, .7152, .0722]), axis=-1, keepdims=True)
    image = np.clip(.72 * (.62 * image + .38 * gray) + .18, 0, 1)
    left, bottom, right, top = dataset.window_bounds(window)
    return image, [left, right, bottom, top]


def plot_track(ax, xy, ground_truth=False):
    line, = ax.plot(xy[:, 0], xy[:, 1], color=GT_COLOR if ground_truth else PRED_COLOR,
                    linewidth=1.65 if ground_truth else 1.7,
                    linestyle=(0, (4.3, 2.6)) if ground_truth else "-",
                    solid_capstyle="round", zorder=6 if ground_truth else 5)
    line.set_path_effects([pe.Stroke(linewidth=2.65, foreground="white", alpha=.85), pe.Normal()])
    if np.ptp(xy, axis=0).max() < 1e-6:
        ax.scatter(xy[:1, 0], xy[:1, 1], color=GT_COLOR if ground_truth else PRED_COLOR,
                   s=25, edgecolor="white", linewidth=.7, zorder=8)


def add_map_guides(ax, bounds):
    left, bottom, right, top = bounds
    target = .22 * (right - left)
    power = 10 ** math.floor(math.log10(target))
    length = max(v * power for v in [1, 2, 5] if v * power <= target)
    x = left + .055 * (right - left)
    y = bottom + .055 * (top - bottom)
    line, = ax.plot([x, x + length], [y, y], lw=2, color="white", zorder=15)
    line.set_path_effects([pe.Stroke(linewidth=3, foreground="#222222"), pe.Normal()])
    label = ax.text(x + length / 2, y + .025 * (top - bottom), f"{length:g} m",
                    fontsize=11, color="white", ha="center", va="bottom", zorder=16)
    label.set_path_effects([pe.withStroke(linewidth=2.2, foreground="#222222")])
    arrow = ax.annotate("N", (.93, .95), (.93, .80), xycoords="axes fraction",
                        ha="center", va="center", fontsize=11, color="white", fontweight="bold",
                        arrowprops={"arrowstyle": "-|>", "lw": 1.1, "color": "white"}, zorder=16)
    arrow.set_path_effects([pe.withStroke(linewidth=2, foreground="#222222")])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_ROOT / "trajectories")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT / "trajectories")
    parser.add_argument("--reference-map", type=Path,
                        default=REPO_ROOT / "data/maps/changsha/ref.tif")
    args = parser.parse_args()
    rows = read_csv(args.data_dir / "selected_tracks.csv")
    stats = {(r["sequence"], r["method"]): r for r in read_csv(args.data_dir / "selected_metrics.csv")}
    plt.rcParams.update({"font.family": FONT, "font.size": 13,
                         "mathtext.fontset": "custom", "mathtext.rm": FONT,
                         "mathtext.it": FONT + ":italic", "mathtext.bf": FONT + ":bold",
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig = plt.figure(figsize=(12, 6.6), facecolor="white")
    panel_width, gap = .1558, .0034
    panel_height = panel_width * 12 / 6.6
    left, top = .041, .944
    audit_rows = []
    column_labels = []
    with rasterio.open(args.reference_map) as dataset:
        assert dataset.crs.to_epsg() == 32649
        assert abs(dataset.transform.b) < 1e-9 and abs(dataset.transform.d) < 1e-9
        for row_index, sequence in enumerate(SEQUENCES):
            tracks, frame_ids = {}, {}
            for method in METHODS:
                selected = sorted([r for r in rows if r["sequence"] == sequence and r["method"] == method],
                                  key=lambda r: int(r["frame_index"]))
                assert selected
                ids = [int(r["frame_index"]) for r in selected]
                assert ids == list(range(len(ids)))
                frame_ids[method] = [(r["frame_index"], r["frame"]) for r in selected]
                tracks[method] = np.asarray([[float(r["easting"]), float(r["northing"])] for r in selected])
                assert np.isfinite(tracks[method]).all()
                if method != "GT":
                    assert frame_ids[method] == frame_ids["GT"]
                    errors = np.linalg.norm(tracks[method] - tracks["GT"], axis=1)
                    assert abs(float(errors.mean()) - float(stats[sequence, method]["ME_m"])) < 1e-7
                    assert abs(float(np.median(errors)) - float(stats[sequence, method]["MedE_m"])) < 1e-7
            ours = stats[sequence, "ScalLoc"]
            for metric in ("ME_m", "MedE_m"):
                assert all(float(ours[metric]) < float(stats[sequence, m][metric]) for m in METHODS[1:-1])
            bounds = common_bounds(tracks)
            image, extent = satellite_crop(dataset, bounds)
            bottom = top - panel_height * (row_index + 1) - gap * row_index * 12 / 6.6
            for column, method in enumerate(METHODS):
                ax = fig.add_axes([left + column * (panel_width + gap), bottom, panel_width, panel_height])
                ax.imshow(image, extent=extent, origin="upper", interpolation="bilinear", zorder=0)
                if method != "GT":
                    plot_track(ax, tracks[method])
                plot_track(ax, tracks["GT"], ground_truth=True)
                ax.set(xlim=(bounds[0], bounds[2]), ylim=(bounds[1], bounds[3]), aspect="equal")
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_edgecolor("#E5E5E5")
                    spine.set_linewidth(.4)
                if method == "GT":
                    add_map_guides(ax, bounds)
                else:
                    ax.text(.025, .975, f"{float(stats[sequence, method]['MedE_m']):.2f}",
                            transform=ax.transAxes, ha="left", va="top", fontsize=13,
                            fontweight="bold" if method == "ScalLoc" else "normal", color="#222222",
                            bbox={"facecolor": "white", "alpha": .94, "edgecolor": "#CCCCCC",
                                  "boxstyle": "square,pad=.12", "linewidth": .35}, zorder=20)
                if row_index == 2:
                    column_labels.append(ax.text(
                        .5, -.18, LABELS[column], transform=ax.transAxes,
                        ha="center", va="center", multialignment="center",
                        fontsize=13.7, fontweight="bold", linespacing=1.2))
            fig.text(.017, bottom + panel_height / 2, ("Straight", "Curve", "Orbit")[row_index],
                     rotation=90, ha="center", va="center", fontsize=14, fontweight="bold")
            audit_rows.append({"sequence": sequence, "frames": len(tracks["GT"]), "common_bounds_utm": bounds,
                               "raster_extent": extent, "image_shape": list(image.shape),
                               "all_predictions_visible": True, "separate_method_alignment": False,
                               "ScalLoc_best_ME_and_MedE": True})
    handles = [Line2D([], [], color=GT_COLOR, lw=2, linestyle=(0, (4.3, 2.6)), label="GT"),
               Line2D([], [], color=PRED_COLOR, lw=2, label="Prediction")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.52, 1.005),
               ncol=2, frameon=False, fontsize=14, handlelength=2.7, columnspacing=2.8)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    label_bounds = [label.get_window_extent(renderer) for label in column_labels]
    label_centers = [(box.y0 + box.y1) / 2 for box in label_bounds]
    assert max(label_centers) - min(label_centers) < 1e-6
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.output_dir / "selected_trajectories_satellite"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=.035,
                metadata={"Title": "Selected favorable localization examples, GT and five methods"})
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=.035)
    plt.close(fig)
    audit = {"selection": "Selected favorable examples where ScalLoc has the lowest ME and MedE; not a random sample.",
             "row_order": SEQUENCES, "column_order": METHODS, "coordinate_system": "EPSG:32649",
             "reference_map": args.reference_map.name, "reference_map_bytes": args.reference_map.stat().st_size,
             "tracks_sha256": sha(args.data_dir / "selected_tracks.csv"),
             "metrics_sha256": sha(args.data_dir / "selected_metrics.csv"), "rows": audit_rows,
             "column_label_alignment": {"vertical": "center", "horizontal": "center",
                                        "renderer_center_y_pixels": label_centers},
             "metric_boxes": "Position MedE in meters, two decimals", "inference_run": False}
    (args.output_dir / "figure_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(audit_rows, indent=2))


if __name__ == "__main__":
    main()
