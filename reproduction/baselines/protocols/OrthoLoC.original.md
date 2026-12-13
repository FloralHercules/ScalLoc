# OrthoLoC-Sequential on Thermal-UAV-v2

This adapter evaluates an online, first-frame-anchored variant of the OrthoLoC
matching and PnP pipeline. It is a project-specific sequential protocol, not the
canonical paired-image protocol from the original OrthoLoC paper.

## Prior budget

- Frame 0 uses GT position, height, yaw, pitch, and roll as a hard global anchor.
- By default, later-frame height and pitch are used as onboard sensor priors for
  GSD, crop geometry, and pose validation. Disable them with
  `--no-use-per-frame-height-pitch-prior`.
- No later-frame GT position or yaw is used for cropping, matching, gating,
  recovery, or pose estimation.
- Other later-frame labels are read only by the shared evaluator after
  inference.

## Sequential pipeline

1. Predict camera position and yaw from a robust median velocity over recent
   accepted poses. Apply the current height and pitch sensor priors while
   holding the latest accepted roll.
2. Intersect the predicted optical axis with the first-frame ground plane to
   obtain the orthophoto crop center.
3. Derive the crop size and query/map resize ratio from predicted camera GSD,
   the fixed thermal-camera intrinsics, and orthophoto GSD.
4. Rotate the map crop using predicted yaw and match it to the thermal frame
   with local MINIMA-RoMa.
5. Lift map pixels through the DSM and estimate the camera pose with RANSAC
   SQPnP followed by iterative refinement.
6. Reject physically implausible pose updates using the propagated horizontal
   state and current height/pitch priors. Retry with progressively larger local
   crops.
7. If all retries fail, emit the propagated pose with `native_success=false`.

## Run

Complete dataset:

```powershell
python Other_methods\OrthoLoC\run_thermal_uav.py --protocol sequential
```

One trajectory with match visualization:

```powershell
python Other_methods\OrthoLoC\run_thermal_uav.py --protocol sequential --sequence Rural_Day_Curve_H150_P30_S01 --visualize --overwrite
```

Results are written below
`Other_methods/logs/OrthoLoC/OrthoLoC-Sequential/`. The full-GT oracle-crop
adapter remains explicitly available through `--protocol oracle`. Sequential
mode is the default.
