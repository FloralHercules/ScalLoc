# E1 planar baseline and E2 surface-relief ablation

Prepare external paths as described in `../runtime/README.md`. These entry points use the frozen paper implementation, not the refactored application algorithm. Paths and output locations are configurable; no data or weights are bundled here.

CPU geometry check:

```bash
python reproduction/planar/verify_geometry.py
```

This checks camera-center recovery at three yaw/pitch combinations and preservation of observation rays when intersecting the fitted plane. It does not measure real-data accuracy.

## E1: Planar-H

```bash
python reproduction/planar/run_planar.py --config /path/to/runtime.json --sequences Rural_Day_Straight_H150_P30_S01 --max-frames 3 --output outputs/reproduction/planar/pilot
python reproduction/planar/run_planar.py --config /path/to/runtime.json
```

The default full output is `outputs/reproduction/planar/E1_planar_full`. Use separate pilot and full directories; protocol mismatch is rejected. The full historical E1 experiment completed 216 trajectories and 28,112 frames.

E1 uses the frozen MINIMA-RoMa matcher, calibrated planar homography, propagated crop/heading, and causal constant-velocity fallback. It uses no VGGT prediction, DSM or relative-pose model. Known first-frame position/yaw/height initialize it; later pitch and relative height are onboard inputs. All frames including initialization and fallback remain in the evaluation. Quality/innovation gates do not select candidates using ground truth. Inference exceptions preserve fallback records but prevent treating that sequence as successfully completed.

## Full reference and incomplete E2

```bash
python reproduction/planar/run_flat_anchor.py --config /path/to/runtime.json --mode full
```

This explicitly runs the same-environment Full reference and defaults to `outputs/reproduction/planar/E2_reference_full`. It is also the reference required by the robustness aggregation gate.

The historical no-relief E2 stopped after **38/216** sequences. It is not a completed result and is never launched by the commands above or the CPU verifier. A new experiment requires an explicit mode and separate output directory:

```bash
python reproduction/planar/run_flat_anchor.py --config /path/to/runtime.json --mode flat --output outputs/reproduction/planar/E2_flat_new_run
```

Flat mode retains VGGT camera motion, original fitted ground/coordinate frame, validation, branch selection and propagation; it intersects observation rays with that original plane for direct, BEV and rescue branches. It removes surface relief, not all 3D information, and must not be called a pure 2D baseline. Near-parallel or behind-camera intersections become invalid; they are not replaced with original depths. Per-call geometry evidence is written to the output directory.

`audit_extraction.py` is an optional historical sampling audit requiring an external acquisition directory containing its `pipeline.py` and original SRT files. It checks field transfer and sample selection, not physical sensor synchronization or RTK accuracy. Those acquisition resources are not part of this code package.
