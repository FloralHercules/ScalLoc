# Paper reproduction

This directory accompanies the revised ScalLoc manuscript. It provides the
plotting sources, archived numerical inputs, raw-result statistics, benchmark
adapters, controlled Planar-H comparison and the finalized 12-sequence ×
18-condition robustness protocol. The original inference package under
`src/scalloc` remains unchanged.

Use the `paper-repro-20261213` Git tag for this release. Record `git rev-parse HEAD`
in any new experiment. `release_manifest.json` records hashes of the reproduction
files; the subdirectories also document the original source hashes and adaptations.
The frozen source used for the revision experiments has SHA256
`480bb93acbd133c65a55a216ee3ace0d48ead1f162a3c2003fb9744147990ec9`.
The [configuration inventory](configuration_inventory.json) lists all 180
module-level configuration assignments with source lines and expressions;
conditional defaults must be interpreted with the chosen experiment protocol.

## Start with the CPU numerical checks

From the repository root, in an isolated Python environment:

```bash
python -m pip install -r reproduction/requirements-analysis.txt
python reproduction/verify_release.py
python reproduction/reproduce.py all
```

This validates the bundled compact records, regenerates the numerical table
exports and trajectory bootstrap intervals, and redraws the figures that do not
need the satellite image. It does **not** run localization or independently
rescore all raw frame predictions. Frame medians and percentiles are explicitly
retained as audited snapshots; they are not estimated from trajectory means.

To also redraw the satellite trajectory comparison, download the existing
[dataset/map/weights bundle](../docs/DATA_AND_WEIGHTS.md) and run:

```bash
python reproduction/reproduce.py all --reference-map data/maps/changsha/ref.tif
```

Outputs are written to `outputs/reproduction`, outside the source and bundled
inputs. See each entry's `--help` to choose another output directory.

## Reproduction map

| Paper evidence | Source and instructions | Required inputs |
| --- | --- | --- |
| Main accuracy, urban/rural and day/night groups, trajectory-balanced means and paired 95% CIs | [statistics](statistics/README.md) | Bundled records for compact validation; external per-frame predictions for independent rescoring |
| Five-configuration scatter, scene/lighting and height/pitch figures | [figures](figures/README.md) | Bundled numerical CSVs |
| Selected satellite trajectories | [figures](figures/README.md#satellite-trajectory-figure) | Bundled tracks plus public `ref.tif` |
| Candidate correctness, validation/rejection/rescue diagnostics | [statistics](statistics/README.md), [figures](figures/README.md) | Bundled event/candidate records or original window diagnostics |
| Native SLAM, geolocalization and periodic re-anchoring comparisons | [baselines](baselines/README.md) | Method-specific external source, weights, data/maps and native caches as documented |
| Same-matcher 2D Planar-H and Full reference | [planar](planar/README.md) | Frozen runtime, map/data and MINIMA weights |
| Initial-state errors, persistent pitch/height biases, anchor outages and recovery | [robustness](robustness/README.md) | Frozen 12 × 18 manifest; full prediction outputs for aggregation |
| Runtime construction, complete frozen thresholds and helper code | [runtime](runtime/README.md) | Public data/map/weights bundle |
| Dataset overview, point-cloud and qualitative/failure-case source plots | [historical plotting sources](figures/source/README.md) | External predictions, images, point clouds and diagnostics |

The main table's 12 rows are ScalLoc, Direct-only, BEV-only, SCC-Loc, OrthoLoC,
OrthoTrack, DROID-SLAM, ORB-SLAM3, VGGT-SLAM and their three `-C` variants.
Planar-H is an additional controlled baseline. `-C` is external periodic map
re-anchoring of a native cached trajectory, not feedback into the native SLAM
optimizer. Baseline input budgets differ: see the explicit per-method protocols.

## Dataset and evaluation protocol

- All 216 trajectories / 28,112 frames are used for evaluation. Parameters were
  fixed before the main evaluation. There is no separate tuning subset or
  27/189 split in this release.
- The 12-sequence robustness subset is a metadata-stratified subset frozen after
  the main evaluation and before the new robustness runs. It is not a geographic
  holdout, tuning set or preregistration of the original evaluation.
- The final robustness run contains 18 conditions × 12 sequences = 216 tasks,
  with 1,663 frames per condition (29,934 frame-condition observations).
- Retained/fallback outputs remain in the reference-frame denominator. A retained
  output is not automatically a native tracking success. Rescue execution and
  truth-verified recovery are separate quantities.
- Reported replay latency is derived from recorded computation times and input
  timestamps; it is not a measured onboard online deployment latency.

## What has and has not been established

The no-relief E2 experiment stopped after 38/216 trajectories. Its implementation
is available for inspection and explicit new runs; it is not presented as a
completed comparison. The obsolete 24-sequence robustness queue is not the
published 12-sequence experiment. DINO-TemLoc has no completed like-for-like
216-trajectory result in this package.

Some upstream baseline copies did not retain Git history. Their available source
files are hashed, with an explicit unknown upstream commit, rather than assigning
an unverified revision. See baseline source preparation and license notices.

The final manual layout of some qualitative illustrations was not retained as an
executable script. Current numerical plots preserve the archived numerical data;
fonts/PDF metadata may differ. The two robustness panels are portable redraws of
the audited values. Manual diagrams are identified separately.

The release adds CPU validation, real plot generation and source/preflight checks.
It does not claim that all GPU inference was rerun during this packaging task.
See `validation_report.json` and each subdirectory's verification record for the
checks actually executed. Physical RTK/synchronization/extrinsic-calibration and
independent site records are not created or implied by releasing these scripts.

## Environment and manuscript commands

The observed server environment is recorded under [environment](environment/README.md).
Use separate upstream environments for baselines with incompatible Torch/CUDA
requirements. The main package uses `python run.py --config configs/default.yaml`;
older manuscript commands such as `python ScalLoc1.py` and
`requirements_runtime.txt` refer to the research layout, not the public package.
For revision experiments use the explicit frozen-runtime commands in this directory.

The source-code license status remains as stated in [LICENSE_NOTICE.md](../LICENSE_NOTICE.md).
Third-party code retains its own terms; model weights, raw data, SSH utilities,
credentials and machine-specific monitoring logs are not included.
