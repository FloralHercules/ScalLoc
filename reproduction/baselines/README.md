# Baseline adapters and periodic map-correction replay

This directory publishes the comparison adapters, their evaluation code, and
selected local changes to the native systems. Data, checkpoints, native binaries,
compiled extensions, native trajectory caches, and full upstream repositories
remain external. No new full-dataset GPU experiment was run for this packaging.

## Paper rows and input budgets

`methods.json` explicitly marks the 12 original main-table rows. Planar-H is an
additional controlled baseline; AnyVisLoc is an auxiliary oracle experiment.

| Paper label | Published entry | Important protocol distinction |
| --- | --- | --- |
| ScalLoc | [Main runtime](../runtime/README.md) | Window reconstruction and motion-adaptive anchoring |
| Direct-only | [Historical branch runner](../runtime/history/README.md), `--mode ly_only` | Explicit `runner-switches` or `standalone-config` parameter source |
| BEV-only | [Historical branch runner](../runtime/history/README.md), `--mode bev_only` | Explicit parameter-source choice; not interchangeable with the current native pipeline |
| SCC-Loc | `adapters/SCC-Loc.py` | Sequential adaptation; frame-zero pose, later height/pitch priors, local retrieval and DSM PnP |
| OrthoLoC | `adapters/OrthoLoC.py` | Sequential adaptation by default; `--protocol oracle` is a separate per-frame GT crop experiment |
| OrthoTrack | `adapters/Orthotrack.py` | Native keyframe/LK tracking, MINIMA matcher and local visible-crop fix; initial pose prior |
| DROID-SLAM | `adapters/DROID-SLAM.py` | Native monocular output, first-pose alignment, onboard height/map-ground scale; map construction may be offline |
| ORB-SLAM3 | `adapters/ORB_SLAM3.py` | Native monocular output and height/map-ground scale, including failed frames |
| VGGT-SLAM | `adapters/VGGT-SLAM.py` | Local no-loop NumPy chain, first-window ground-height scale and enabled map-based Sim2 anchoring |
| DROID-SLAM-C | `periodic/run_periodic.py` | Frozen DROID native cache plus causal window-end map resets |
| VGGT-SLAM-C | `periodic/run_periodic.py` | Frozen VGGT native cache plus causal window-end map resets |
| ORB-SLAM3-C | `periodic/run_periodic.py` | Frozen ORB native cache plus causal window-end map resets |

These are system comparisons with unequal input information. In particular,
the published local VGGT adapter is not map-free, and DROID/ORB native height
scale uses sequence-map ground estimates and onboard relative heights. The
periodic replay recomputes DROID/ORB metric scale using only first-frame height
and the inherited native ground plane; that plane may still come from the
whole sequence. Do not describe this as a fully online native-SLAM benchmark.

Direct/BEV use the recovered `legacy_end` snapshot through
`../runtime/history/run_history.py`. Its `prepare` action restores an isolated
work copy; `branch` selects `ly_only` or `bev_only` and explicitly requires
`runner-switches` (the historical seven branch flags) or `standalone-config`
(the full historical constants). These are different profiles, and the archived
source differs from the finalized native pipeline. See the linked history guide
for exact commands and limits; this baseline launcher does not silently select
one or claim that packaging reran those historical experiments. Planar-H has its
own [controlled-baseline entrypoint](../planar/README.md).

AnyVisLoc-RoMa and AnyVisLoc-MINIMA_RoMa use each frame's GT pose to select and
yaw-align a map crop. They are not main-table continuous-localization baselines.

## Sources, licenses and actual version evidence

`upstream_snapshots.json` records source locations by logical component name,
upstream project URLs, and SHA256 fingerprints of the selected native files.
**The local comparison checkouts had no Git metadata. Their upstream commits
are unknown.** A current upstream clone is not claimed to reproduce the local
snapshot merely because its project name matches.

`source_overlays/` contains the compact native files needed to retain local
adaptations (for example the VGGT no-loop backend and OrthoTrack crop handling),
not model weights or full training repositories. `prepare_sources.py` can
inspect/install these exact files into an externally prepared checkout:

```bash
python reproduction/baselines/prepare_sources.py --component VGGT-SLAM --destination external/VGGT-SLAM
# Review the dry-run file list, then explicitly apply it to your checkout:
python reproduction/baselines/prepare_sources.py --component VGGT-SLAM --destination external/VGGT-SLAM --apply
```

Existing changed files are backed up under the target checkout's
`.scalloc-originals/`. Dependencies not present in the overlays still come from
the external project. Hash-verified overlays plus the recorded environment are
the available version evidence; a clean-upstream rebuild has not been validated.

ORB overlays include the local `mono_euroc.cc`, `System.cc`, `System.h` and
`CMakeLists.txt` needed for full-frame trajectory and `SaveMapPoints` exports.
Rebuild ORB after installing them; a vanilla upstream binary without these
exports is insufficient for the height/ground-plane adapter. The local binary
inspected during packaging was Linux ELF and cannot execute directly in native
Windows Python. Run it in the corresponding Linux/container environment.

License copies are under `licenses/`: OrthoLoC CC BY-NC-SA 4.0; OrthoTrack CC
BY-NC 4.0; VGGT-SLAM BSD-2-Clause; DROID-SLAM BSD-3-Clause; ORB-SLAM3 GPLv3;
MINIMA Apache-2.0; AnyVisLoc's embedded RoMa helper retains RoMa's MIT notice.
The author's adaptations retain the root project's pending-license status.
No top-level license was present in the inspected AnyVisLoc and SCC-Loc local
snapshots; their redistribution scope is not inferred from neighboring projects.
This directory does not relicense upstream code, models, maps or data.

`provenance.json` records the original and released SHA256 values of copied
scripts without author-machine paths. Changes to adapter code are resource/
import locations; the original numerical routines remain in their snapshots.
`baseline_runtime.py` redirects a small set of checkpoint/source locations in
memory while importing external code. It never edits those source files, and
it explicitly supplies the local DINOv2 checkpoint instead of a first-use
download. All other source changes are visible in `source_overlays/`.

## Configure external paths

Copy `config.example.json` to `config.local.json` and set paths for your machine.
Relative paths are resolved beside the JSON file; absolute paths are also
accepted. Keep this private file out of version control. Configure:

- `sources`: the external method roots, MINIMA source root and VGGT source root.
- `resources`: thermal sequence root, satellite map, DSM, individual checkpoints,
  ORB executable/vocabulary and the optional periodic native cache.
- `output_root`: a separate result directory.

The baseline data readers require the original frame names and
`Thermal_info.csv`. The default layout is `data/Thermal-Oblique/test/changsha`.
DSM-based baselines require a DSM even though the main ScalLoc pipeline does
not. The periodic implementation uses a bilinear `WarpedVRT` onto the satellite
grid; other native adapters retain their own map-reading behavior.

Install the shared CPU imports with `pip install -r
reproduction/baselines/requirements.txt`, and install a compatible PyTorch/
torchvision pair separately. Native DROID/ORB and optional GTSAM need their own
build environments. `environments/` preserves original requirements and Docker
recipes as evidence, not a single mutually compatible installation command.
For example, historical VGGT and OrthoTrack Torch constraints conflict.
The DROID Docker recipe's CUDA architecture 8.9 and unpinned lietorch master
download are historical settings and must be reviewed for another machine.
`environments/local_observed.json` records the environment used for CPU checks.

## Check and run

All commands below run from the repository root. The launcher has no model
imports until actual adapter execution. `--preflight` only checks paths,
source fingerprints and installed import specs, and does not create output.
Exit code 2 means a required resource or dependency is missing.

```bash
python reproduction/baselines/run.py --list
python reproduction/baselines/run.py --method OrthoLoC --config reproduction/baselines/config.local.json --preflight
python reproduction/baselines/run.py --method OrthoLoC --config reproduction/baselines/config.local.json --adapter-help
python reproduction/baselines/run.py --method OrthoLoC --config reproduction/baselines/config.local.json -- --sequence Rural_Day_Curve_H150_P30_S01
python reproduction/baselines/run.py --method SCC-Loc --config reproduction/baselines/config.local.json -- --sequence Rural_Day_Curve_H150_P30_S01
python reproduction/baselines/run.py --method OrthoTrack --config reproduction/baselines/config.local.json -- --sequence Rural_Day_Curve_H150_P30_S01
python reproduction/baselines/run.py --method DROID-SLAM --config reproduction/baselines/config.local.json -- --sequence Rural_Day_Curve_H150_P30_S01
python reproduction/baselines/run.py --method ORB-SLAM3 --config reproduction/baselines/config.local.json -- --sequence Rural_Day_Curve_H150_P30_S01
python reproduction/baselines/run.py --method VGGT-SLAM --config reproduction/baselines/config.local.json -- --sequence Rural_Day_Curve_H150_P30_S01
```

Omit `--sequence` for the full available dataset, or repeat it/use the adapter's
JSON `--manifest` to freeze a common subset. Arguments following `--` go to the
original adapter. Existing result behavior is inherited; use fresh output
directories for scientific runs. `--skip-source-hashes` explicitly permits
different external code and must not be reported as exact-snapshot reproduction.

The original per-method `--validate-only` may create a validation report and
import numerical libraries. It is different from the launcher's read-only
`--preflight` and does not replace a full dependency/build/GPU test.

## Rebuild and replay the -C cache

`prepare_cache.py` consumes explicit native adapter result directories. It reads
raw trajectories and the recorded native ground-plane/scale metadata; it does
not generate trajectories or refit a missing scale. First inspect one sequence:

```bash
python reproduction/baselines/prepare_cache.py --method DROID-SLAM --native-root outputs/baselines/DROID-SLAM/DROID-SLAM-Mono --dataset-root data/Thermal-Oblique/test/changsha --sequence Urban_Day_Orbit_H200_P40_S02 --check-only
python reproduction/baselines/prepare_cache.py --method DROID-SLAM --native-root outputs/baselines/DROID-SLAM/DROID-SLAM-Mono --dataset-root data/Thermal-Oblique/test/changsha --cache-root outputs/native_cache
python reproduction/baselines/run.py --method DROID-SLAM-C --config reproduction/baselines/config.local.json --preflight
python reproduction/baselines/run.py --method DROID-SLAM-C --config reproduction/baselines/config.local.json -- --sequences Urban_Day_Orbit_H200_P40_S02
```

Use `--method VGGT-SLAM` or `--method ORB-SLAM3` with the corresponding native
result root to construct the other cache branches. The converter requires
`sequence_metrics.json`, full dataset frame accounting, and:

| Method | Required native artifact and provenance |
| --- | --- |
| DROID | `droid_traj_est.npy`; `metadata.height_scale.ground_plane.z_ax_by_c` |
| ORB | `f_thermal.txt` or `CameraTrajectory.txt`; `metadata.height_scale.ground_plane.z_ax_by_c` |
| VGGT | `native_poses.txt`; accepted `first_window_metric_scale.json` with first-camera ground height and `local_to_meter` |

Cache folders contain `info.json`, ordered original image stems, and a hashed
raw trajectory. Recorded native failures are retained as null-trajectory cache
entries and evaluated through hold/reset behavior. Missing artifacts without a
recorded failure, frame-count mismatches, invalid scale/planes or incompatible
timestamps fail closed. The native ground maps themselves are not copied.
Repeated VGGT submap-boundary frame IDs and ORB timestamps are valid: the converter records their
count, any differing repeated poses, and unique-frame coverage, while retaining
the raw trajectory bytes. Replay keeps the last row for each frame exactly as
the historical periodic implementation does; it does not average overlap poses.
The historical cache-builder script was unavailable; this converter is new and
has been checked against the supplied DROID cache schema and local native output.
No claim is made that regenerated upstream-native outputs match historical
paper outputs without comparing their hashes.

The converter's read-only `--check-only` was run against all 216 main-table
sequences for VGGT and ORB (28,112 frames each). VGGT had no recorded native
failures; ORB retained 94 recorded native failures rather than dropping them.
The DROID corpus also passed all 216 sequences. These checks validate conversion
of retained outputs, not a new execution of native SLAM or periodic matching.

Periodic corrections occur at the end of 12-frame windows with stride 11,
including a shortened final window. Accepted full-SE3 resets affect the current
endpoint and future relative propagation only. They do not alter past outputs,
update native SLAM factors or use later GT for georeferencing. Native caches may
already include offline optimization. Reported periodic runtime covers map
correction only; it excludes native SLAM. See `periodic/run_periodic.py` for the
frozen gates and per-event provenance.

## Metrics and checks

Both evaluator snapshots keep every GT frame, using first-GT/hold-last fallback
where a prediction is unavailable. Metrics are frame-weighted micro-averages;
native success/coverage must be reported separately from output CSV existence.
The periodic copy is retained separately to preserve the experiment version.

```bash
python reproduction/baselines/summarize_comparison.py outputs/baselines
python -B reproduction/baselines/tests/test_cpu.py
python -B -c "import sys,runpy; sys.path[:0]=['reproduction/baselines','reproduction/baselines/periodic']; runpy.run_path('reproduction/baselines/periodic/test_periodic.py',run_name='__main__')"
```

Validation covers syntax, actual adapter help, a read-only dependency path,
cache schema rejection, causal reset propagation and centered-coordinate PnP.
It does not prove that all external repositories build, all checkpoints load,
or that a new 216-trajectory GPU run reproduces the paper. See `validation.json`.
