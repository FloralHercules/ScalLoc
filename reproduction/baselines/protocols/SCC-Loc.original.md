# SCC-Loc-Sequential on Thermal-UAV-v2

This adapter converts SCC-Loc into an online, first-frame-anchored baseline for
Thermal-UAV-v2. The original SCC-Loc implementation is left unchanged.

## Prior budget

- Frame 0 uses GT position, yaw, height, pitch, and roll as a hard anchor.
- By default, later-frame height and pitch are used as onboard sensor priors for
  GSD, crop geometry, and pose validation. Disable them with
  `--no-use-per-frame-height-pitch-prior`.
- Later frames do not use GT position or yaw for crop selection, retrieval,
  matching, gating, pose estimation, or recovery.
- Other later-frame labels are used only by the shared evaluator after
  inference.

## Pipeline

1. Propagate position and yaw using a robust velocity estimate from recent
   accepted poses.
2. Intersect the predicted optical axis with the first-frame ground plane and
   create a GSD-scaled, yaw-aligned local map crop.
3. Run MINIMA-RoMa matching, SCC-Loc C-SATSF filtering, homography MAGSAC, and
   DSM-backed SQPnP with SCC-Loc pitch/roll refinement. P3P and EPnP remain
   available as command-line ablations.
4. If local matching or pose estimation is rejected, crop a larger map region
   and split it into overlapping tiles at the predicted query scale.
5. Rank the tiles with the DINOv2 backbone shared by MINIMA-RoMa. Run the full
   matching and pose pipeline on the Top-3 tiles.
6. Select the best valid pose using SCC-Loc's inlier, reprojection, uncertainty,
   and retrieval-score weighting. Feed the selected pose into the next frame.
7. If all Top-3 candidates fail, emit the robustly propagated pose with
   `native_success=false`.

## Run

Complete dataset:

```powershell
python Other_methods\SCC-Loc\run_thermal_uav.py
```

One trajectory with retrieval and matching visualizations:

```powershell
python Other_methods\SCC-Loc\run_thermal_uav.py --sequence Rural_Day_Curve_H150_P30_S01 --visualize --overwrite
```

Results are written below
`Other_methods/logs/SCC-Loc/SCC-Loc-Sequential/` and use the same all-frame
metric implementation as the OrthoTrack adapter.
