# Historical lower-level figure sources

These scripts retain the original numerical and rendering logic with portable defaults. They are source material, not a claim that every manuscript panel is produced by a single unchanged command. Command-line arguments override all data/output locations. Default outputs are under `outputs/reproduction/figures/source/<script-name>`; bulky legacy inputs belong under `reproduction/data/figures/source_inputs` or an explicitly supplied external directory.

| Source | Required external inputs | Status |
| --- | --- | --- |
| `plot_thermal_uav_v2_trajectories.py` and `_zh.py` | Thermal-Oblique sequence directories with `Thermal_info.csv` and representative JPGs; satellite GeoTIFF | Dataset overview source. The old internal name Thermal-UAV-v2 is retained in filenames only; default data location uses Thermal-Oblique. Final overview composition was subsequently edited. |
| `plot_illustrative_run_motion_modes.py` and `_zh.py` | Replay directory with window JSON, point clouds, diagnostics and trajectories; sequence images; reference TIFF | Qualitative operation source. Use `--replay-root`, `--data-root`, `--satellite-tif`. Last manuscript layout differs from historical export. |
| `plot_cumulative_window_pointclouds_zh.py` | `illustrative_run_motion_states` replay directory containing `pointcloud_utm.ply` and trajectory CSV files | Three-motion cumulative point-cloud source; later English relabeling is separate. |
| `enlarge_labels.py` | Exact original point-cloud PDF matching the hash in the script | Historical label overlay only; original PDF is not bundled. Positional `source output` arguments; optional `--font-dir` for Times TTFs, otherwise PDF Times fonts. Latest manuscript micro-adjustments are not fully archived. |
| `make_scalloc_failure_figures.py` | `--archive` with trajectory/anchor CSV and window summaries; `--diagnostics` with matching data; images and reference map | Failure-case renderer. Use `--rural-only` for the manuscript's rural-night cases. |
| `plot_condition_heatmaps.py` and `_zh.py` | Result directory with `batch_sequence_metrics.csv` and per-sequence predictions | Original condition statistics and heatmap source; top-level `plot_height_pitch_bars.py` is the final chart style. |
| `plot_selected_trajectory_comparisons.py` | Method result directories and map; see CLI arguments | Earlier comparison layout. Use the top-level six-column script for the final selected examples. |
| `plot_trajectory_error_scatter.py` and `_zh.py` | Legacy workspace tree containing original method outputs | Earlier scatter layout. Use the top-level five-configuration script for the final plot. |
| `plot_motion_state_3d.py`, `plot_track_ba_framework.py` | No prediction input; schematic geometry is defined in the script | Historical explanatory figures, not substitutes for the final manuscript's hand-edited method diagrams. |

Optional source dependencies, in addition to NumPy/Matplotlib/Pillow/rasterio: `pandas`, `pyproj`, `opencv-python`, `pypdf`, and `reportlab`. Chinese variants require a suitable CJK font installed on the system. Dependencies are imported normally; none are downloaded by the scripts.

For example, from the repository root:

```bash
python reproduction/figures/source/plot_thermal_uav_v2_trajectories.py --dataset-root /path/to/Thermal-Oblique/test/changsha --reference-map /path/to/ref.tif
python reproduction/figures/source/plot_cumulative_window_pointclouds_zh.py --replay-root /path/to/illustrative_run_motion_states
python reproduction/figures/source/make_scalloc_failure_figures.py --archive /path/to/full-results --diagnostics /path/to/matching-diagnostics --dataset /path/to/Thermal-Oblique/test/changsha --raster /path/to/ref.tif --rural-only
```

No raw images, maps, model outputs, point clouds, manuscript PDFs or large binary assets are shipped in this directory. Full historical rendering was not rerun during packaging; CLI and syntax checks are distinct from figure reproduction.
