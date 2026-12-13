"""Regenerate English failure-case figures from ScalLoc evaluation data."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA_ROOT, OUTPUT_ROOT, REPO_ROOT, preferred_font
SOURCE_INPUTS = DATA_ROOT / "source_inputs"

import argparse
import csv
import json
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
from PIL import Image
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import from_bounds


REFERENCE = "#178264"
ESTIMATE = "#ba443c"
PRIOR = "#3279a8"
WINDOW = "#f6ead2"
GRAY = "#5b6670"
MATCH_CYAN = "#1bccd4"
MATCH_RED = "#d94a43"
STUDIES = [
    ("Urban_Night_Curve_H200_P30_S02", 3, 39, "(a) Urban night, curved flight"),
    ("Urban_Day_Orbit_H150_P35_S02", 7, 85, "(b) Urban day, orbit flight"),
    ("Rural_Night_Straight_H150_P40_S01", 6, 72, "(a) Straight flight"),
    ("Rural_Night_Curve_H200_P40_S02", 3, 39, "(b) Curved flight"),
    ("Rural_Night_Orbit_H150_P30_S01", 7, 83, "(c) Orbit flight"),
]


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_case(archive, case):
    sequence, window, frame, title = case
    root = archive / sequence
    rows = read_rows(root / "trajectory_per_frame_comparison.csv")
    anchors = read_rows(root / "anchor_diagnostics.csv")
    anchor = next(row for row in anchors if int(row["window_idx"]) == window)
    reference = np.array([[float(row["gt_easting"]), float(row["gt_northing"])] for row in rows])
    estimate = np.array([[float(row["corrected_easting"]), float(row["corrected_northing"])] for row in rows])
    errors = np.array([float(row["corrected_position_error_m"]) for row in rows])
    center_frames = [int(row["center_frame"].rsplit("f", 1)[1]) for row in anchors]
    accepted = np.array([row["anchor_accepted"].lower() == "true" for row in anchors])
    assert rows[frame]["frame"].endswith(f"f{frame:04d}")
    return reference, estimate, errors, center_frames, accepted, anchor


def show_thermal(axis, dataset, sequence, frame):
    src = dataset / sequence / "Thermal" / f"{sequence}_T_f{frame:04d}.JPG"
    with Image.open(src) as im:
        axis.imshow(im)
    axis.set_axis_off()
    axis.set_title(f"Thermal frame {frame}")


def marker(axis, xy, color, style, size=7):
    axis.plot(*xy, marker=style, ms=size, color=color, mec="white", mew=0.65,
              linestyle="none", zorder=5)


def position_plot(axis, reference, estimate, frame, show_frame_offset=False):
    origin = reference[0]
    axis.plot(*(estimate - origin).T, color=ESTIMATE, lw=1.35, zorder=2)
    axis.plot(*(reference - origin).T, color=REFERENCE, ls="--", lw=1.15, zorder=3)
    if show_frame_offset:
        actual_pair = np.stack((reference[frame], estimate[frame])) - origin
        axis.plot(*actual_pair.T, color=GRAY, lw=0.9, ls=":", zorder=4)
    marker(axis, reference[frame] - origin, REFERENCE, "*", 8)
    marker(axis, estimate[frame] - origin, ESTIMATE, "o", 6)
    axis.set(xlabel="Relative east (m)", ylabel="Relative north (m)", title="Full trajectory")
    axis.set_aspect("equal", adjustable="datalim")


def error_plot(axis, errors, centers, accepted, anchor, frame, highlight=True):
    centers = np.array(centers)
    if highlight:
        axis.axvspan(int(anchor["start_idx"]), int(anchor["end_idx"]) - 1,
                     color=WINDOW, zorder=0)
    axis.axhline(20, color=GRAY, lw=0.8, ls="--", zorder=1)
    axis.plot(errors, color=ESTIMATE, lw=1.3)
    axis.plot(centers[accepted], errors[centers[accepted]], "o", mfc="white",
              mec="#333b42", ms=4.0, mew=0.95)
    axis.plot(centers[~accepted], errors[centers[~accepted]], "x",
              color=GRAY, ms=4, mew=0.9)
    axis.plot(frame, errors[frame], ".", color=ESTIMATE, ms=4)
    axis.set(xlabel="Frame index (0-based)", ylabel="Position error (m)",
             title="Per-frame error", ylim=(0, max(errors)*1.07))


def format_axis(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.xaxis.set_major_locator(MaxNLocator(4))
    axis.yaxis.set_major_locator(MaxNLocator(4))


def satellite_plot(axis, raster, origin, bounds):
    window = from_bounds(*bounds, transform=raster.transform)
    scale = min(1.0, 1000 / max(window.width, window.height))
    rgb = raster.read([1, 2, 3], window=window, resampling=Resampling.bilinear,
                      out_shape=(3, round(scale * window.height), round(scale * window.width)))
    left, bottom, right, top = bounds
    axis.imshow(np.moveaxis(rgb, 0, -1), extent=(left - origin[0], right - origin[0],
                                                bottom - origin[1], top - origin[1]))
    axis.set(xlabel="East offset (m)", ylabel="North offset (m)")


def legend(fig, include_prior=False, fontsize=9):
    items = [
        Line2D([], [], color=REFERENCE, ls="--", marker="*", label="Reference"),
        Line2D([], [], color=ESTIMATE, marker="o", label="ScalLoc"),
        Line2D([], [], color="#333b42", marker="o", mfc="white", ls="none", label="Accepted anchor"),
        Line2D([], [], color=GRAY, marker="x", ls="none", label="Rejected anchor"),
        Patch(facecolor=WINDOW, label="Analyzed window"),
        Line2D([], [], color=GRAY, ls="--", label="20 m threshold"),
    ]
    if include_prior:
        items.insert(2, Line2D([], [], color=PRIOR, marker="^", ls="none", label="Propagated prior"))
    fig.legend(handles=items, loc="upper center", bbox_to_anchor=(0.5, 0.996),
               frameon=False, ncol=len(items), fontsize=fontsize, columnspacing=1.15)


def urban_figure(args):
    fig, axes = plt.subplots(2, 4, figsize=(13.2, 6.85),
                             gridspec_kw={"width_ratios": (1.15, 1, 1.05, 1.23)})
    fig.subplots_adjust(left=0.04, right=0.98, top=0.86, bottom=0.14, wspace=0.49, hspace=0.94)
    legend(fig, include_prior=True)
    with rasterio.open(args.raster) as sat:
        for i, (sequence, _, frame, title) in enumerate(STUDIES[:2]):
            case = STUDIES[i]
            ref, est, errors, centers, accepted, anchor = load_case(args.archive, case)
            a, b, c, d = axes[i]
            show_thermal(a, args.dataset, sequence, frame)
            position_plot(c, ref, est, frame)
            error_plot(d, errors, centers, accepted, anchor, frame, highlight=(i == 0))
            if i == 0:
                origin = ref[frame]
                bounds = (origin[0] - 112, origin[1] - 130, origin[0] + 112, origin[1] + 94)
                satellite_plot(b, sat, origin, bounds)
                prior = np.array([float(anchor["prior_center_e"]), float(anchor["prior_center_n"])])
                candidate = np.array([float(anchor["candidate_center_e"]), float(anchor["candidate_center_n"])])
                marker(b, (0, 0), REFERENCE, "*", 10)
                marker(b, prior - origin, PRIOR, "^", 7)
                marker(b, candidate - origin, ESTIMATE, "o", 7)
                b.set_title("Accepted candidate")
                status = (f'Prior {float(anchor["prior_center_to_gt_m"]):.1f} m → '
                          f'candidate {float(anchor["candidate_center_to_gt_m"]):.1f} m\n'
                          f'{anchor["inlier_count"]} inliers ({float(anchor["inlier_ratio"]):.1%})')
            else:
                origin = ref[frame]
                pmin = np.minimum(ref[frame], est[frame])
                pmax = np.maximum(ref[frame], est[frame])
                middle = (pmin + pmax) / 2
                half = max(pmax - pmin)/2 + 70
                satellite_plot(b, sat, origin, (*[middle[0]-half, middle[1]-half],
                                                 *[middle[0]+half, middle[1]+half]))
                marker(b, (0, 0), REFERENCE, "*", 10)
                marker(b, est[frame]-origin, ESTIMATE, "o", 7)
                b.set_title("Positions at peak error")
                status = f"{accepted.sum()}/{len(accepted)} anchors accepted\nPeak error {errors[frame]:.1f} m"
            a.text(0.5, -0.09, status, transform=a.transAxes, ha="center", va="top", fontsize=9)
            for axis in (b, c, d):
                format_axis(axis)
            fig.text(0.5, 0.48 if i == 0 else 0.043, title, ha="center", weight="bold", fontsize=11)
    return fig


def match_panel(axis, path, use_rgb_crop=False):
    with np.load(path) as data:
        bev = data["image0"][..., ::-1]
        left = data["p0"]
        right = data["p1"]
        satellite = data["image1"][..., ::-1]
    if use_rgb_crop:
        with Image.open(path.parent / "satellite_crop.jpg") as im:
            satellite_rgb = np.asarray(im.convert("RGB"))
        assert satellite_rgb.shape == satellite.shape
        satellite = satellite_rgb
    height = 600
    widths = [round(image.shape[1] * height / image.shape[0]) for image in (bev, satellite)]
    gap = 12
    offset = widths[0] + gap
    axis.imshow(bev, extent=(0, widths[0], height, 0))
    axis.imshow(satellite, extent=(offset, offset + widths[1], height, 0))
    assert left.shape == right.shape and len(left) > 0
    p0 = (left + .5) * [widths[0] / bev.shape[1], height / bev.shape[0]]
    p1 = (right + .5) * [widths[1] / satellite.shape[1], height / satellite.shape[0]] + [offset, 0]
    alpha = 0.75 if len(left) <= 50 else 0.30 if len(left) <= 250 else 0.17
    axis.add_collection(LineCollection(np.stack((p0, p1), axis=1),
                                        colors=MATCH_CYAN, linewidths=0.56, alpha=alpha))
    for pts in (p0, p1):
        axis.scatter(*pts.T, s=4.2, c=MATCH_RED, edgecolors="white", linewidths=.10, zorder=3)
    full_width = offset + widths[1]
    axis.set(xlim=(0, full_width), ylim=(height, 0))
    axis.set_axis_off()
    return len(left)


def rural_figure(args):
    fig = plt.figure(figsize=(12.8, 8.95))
    grid = fig.add_gridspec(
        3, 7, width_ratios=(1.00, .08, 1.86, .36, 1.10, .36, 1.17),
        left=.025, right=.982, top=.916, bottom=.115, wspace=0, hspace=.83,
    )
    axes = [[fig.add_subplot(grid[row, col]) for col in (0, 2, 4, 6)]
            for row in range(3)]
    legend(fig, fontsize=11.5)
    for i, case in enumerate(STUDIES[2:]):
        sequence, window, frame, title = case
        ref, est, errors, centers, accepted, anchor = load_case(args.diagnostics, case)
        directory = args.diagnostics / sequence
        with (directory / "window_anchor_summary.json").open(encoding="utf-8-sig") as stream:
            summary = json.load(stream)["window_summaries"][window]["anchor"]
        inliers = int(anchor["inlier_count"])
        valid = int(anchor["valid_matches"])
        ratio = float(anchor["inlier_ratio"])
        rmse = float(anchor["rmse_m"])
        scale = float(anchor["scale"])
        decision = "Accepted" if accepted[window] else "Rejected"
        assert centers[window] == frame and inliers == int(summary["inlier_count"])
        a, b, c, d = axes[i]
        show_thermal(a, args.dataset, sequence, frame)
        if i == 2:
            path, = directory.glob(f"windows/window_{window:04d}_*/minima_inlier_matches.npz")
            count = match_panel(b, path, use_rgb_crop=True)
            assert count == inliers and "low_inlier_ratio" in anchor["reason"]
            assert "residual_scale_out_of_range" in anchor["reason"]
            detail = f"{decision} · Ratio <16%, scale >1.42"
            b.set_title("Thermal BEV to satellite")
        else:
            local_idx = frame - int(anchor["start_idx"])
            yaw = float(summary["chosen_yaw_offset_deg"])
            pattern = f"windows/window_{window:04d}_*/ly_yaw_attempt_*_{yaw:+06.1f}deg"
            attempt, = directory.glob(pattern)
            path = attempt / f"multiframe_3d_utm/frame_{local_idx:02d}/ransac_inlier_matches.npz"
            count = match_panel(b, path)
            assert count <= inliers and int(summary["inlier_frame_count"]) >= 1
            detail = decision
            b.set_title("Oblique thermal to satellite")
        position_plot(c, ref, est, frame, show_frame_offset=True)
        error_plot(d, errors, centers, accepted, anchor, frame)
        d.set_title("Per-frame position error")
        for axis in (a, b, c, d):
            axis.title.set_fontsize(13.5)
        for axis in (c, d):
            format_axis(axis)
            axis.xaxis.label.set_size(12)
            axis.yaxis.label.set_size(12)
            axis.tick_params(labelsize=11)
        support = f"Inliers {inliers:,}/{valid:,} ({ratio:.2%})"
        b.text(.5, -.065, f"{support}\n"
               f"Fit RMSE {rmse:.2f} m · Scale {scale:.3f}\n{detail}",
               ha="center", va="top", fontsize=11.5, transform=b.transAxes)
        a.text(.5, -.08, f'{accepted.sum()}/{len(accepted)} anchors accepted\n'
               f'Frame error {errors[frame]:.2f} m', ha="center", va="top", fontsize=11.5,
               transform=a.transAxes)
        fig.text(.5, d.get_position().y0 - .095, title, ha="center", weight="bold", fontsize=14)
        print(f"{sequence}: f{frame:04d}, {decision}, {count} drawn, {inliers}/{valid}, "
              f"RMSE={rmse:.3f}, scale={scale:.4f}, frame error={errors[frame]:.3f}")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=REPO_ROOT / "data/Thermal-Oblique/test/changsha")
    parser.add_argument("--raster", type=Path, default=REPO_ROOT / "data/maps/changsha/ref.tif")
    parser.add_argument("--diagnostics", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUTPUT_ROOT / "source" / "failure_cases")
    parser.add_argument("--rural-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": preferred_font(), "font.size": 11, "axes.titlesize": 11,
                         "pdf.fonttype": 42,
                         "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9})
    figures = [(rural_figure, "scalloc_rural_night_failure_en")]
    if not args.rural_only:
        figures.insert(0, (urban_figure, "scalloc_urban_failure_cases_en"))
    for draw, name in figures:
        fig = draw(args)
        output = args.out / f"{name}.png"
        fig.savefig(output, dpi=260, facecolor="white")
        fig.savefig(output.with_suffix(".pdf"), dpi=320, facecolor="white")
        plt.close(fig)
        print(output)


if __name__ == "__main__":
    main()
