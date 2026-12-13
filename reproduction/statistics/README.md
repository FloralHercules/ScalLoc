# Statistical reproduction

These commands reproduce and audit the numerical analysis used in the revised
ScalLoc manuscript. They run on CPU and never launch model inference.

## Compact result bundle

From the repository root:

```bash
python -m pip install -r reproduction/statistics/requirements-cpu.txt
python reproduction/statistics/reproduce_tables.py --output outputs/statistical_tables
python reproduction/statistics/test_compact_integrity.py
```

The first command verifies the SHA256 of every packaged numerical input and
produces CSV and readable Markdown tables. It checks all 12 original method
configurations, the final five-method scene/lighting comparison including
Planar-H, the VGGT Table 2/Table 3 distinction, the nine window/keyframe settings,
timing summaries, and anchor/failure diagnostics.

This small bundle contains **archived numerical records**, not original
per-frame predictions. It recomputes pooled means and population SD from
trajectory sufficient statistics, threshold counts, whole-trajectory bootstrap
intervals, candidate horizontal errors, decision counts, and window timing
summaries. **Frame medians and frame quantiles are retained audited snapshots;
they are never inferred by averaging trajectory medians or means.** The
generated `validation.json` lists the recomputed and snapshot-only quantities.
Formatting these tables is not a claim that inference was rerun.

`data/statistics/manifest.json` records the original file SHA256 and the packaged
SHA256. Machine-specific paths were replaced by symbolic roots without changing
numerical records. The two negative integration tests reject changed bytes and
a duplicate sequence even when its file hash has been updated.

## Independent raw-prediction rescoring

Copy `config.example.json` to your own configuration file and set the external
archive roots. These original result archives are **not included in the small
bundle or the thermal-image dataset download**. Supply the relevant archives or
generate corresponding predictions with the documented experiment runners.

```bash
python reproduction/statistics/run_raw.py recompute_statistics --config local-statistics.json --output outputs/raw_main
python reproduction/statistics/run_raw.py verify_five_methods --config local-statistics.json --output outputs/raw_five
python reproduction/statistics/run_raw.py export_trajectory_metrics --config local-statistics.json --output outputs/raw_trajectories
python reproduction/statistics/run_raw.py vggt_table2 --config local-statistics.json --output outputs/raw_vggt_table2
python reproduction/statistics/run_raw.py vggt_table3 --config local-statistics.json --output outputs/raw_vggt_table3
python reproduction/statistics/run_raw.py window_parameters --config local-statistics.json --output outputs/raw_parameters
python reproduction/statistics/run_raw.py yaw_stability --config local-statistics.json --output outputs/raw_yaw
python reproduction/statistics/run_raw.py orbit_diagnostics --config local-statistics.json --output outputs/orbit_diagnostics
python reproduction/statistics/run_raw.py branch_diagnostics --config local-statistics.json --output outputs/raw_branches
python reproduction/statistics/run_raw.py failure_rescue --config local-statistics.json --output outputs/raw_failure_rescue
```

Run through `run_raw.py`, not the internal `raw/*.py` files. Do not use
`python -O`, because the archived scientific integrity assertions must remain
enabled. A failed task leaves `run_status.json` with `status: failed`; its partial
outputs are not final results. Use a separate output directory per task.

| Task | Required external inputs |
| --- | --- |
| `recompute_statistics` | Original ScalLoc, Direct-only, BEV-only sequence outputs; six native baseline `batch_per_frame.csv` exports plus periodic C exports and their summary CSVs; all 216 `Thermal_info.csv`; ScalLoc anchor and runtime logs. Original paths within these roots are recorded in `data/statistics/core/source_manifest.json`. |
| `verify_five_methods`, `export_trajectory_metrics` | Original ScalLoc, OrthoTrack, DROID-SLAM, DROID-SLAM-C predictions plus Planar-H predictions and completion markers; metadata and the frozen source hash manifests. |
| `vggt_table2` | Full archived VGGT-SLAM adaptation directory, including per-sequence metadata, first-window alignment, height-scale files, native poses and logs. |
| `vggt_table3` | Ablation result directory with `batch_datasets.json`, summaries, per-sequence prediction JSONs and raw reference metadata. The transferred-correction diagnostic is explicitly labelled counterfactual replay. |
| `window_parameters` | All nine `Result/ws*_kf*_20260824_113209` directories with complete 216-trajectory predictions and per-sequence runtime summaries. Frame identities and coordinate/error agreement are checked. |
| `yaw_stability` | Main ScalLoc predictions, anchor records, DROID-SLAM output and raw metadata. |
| `orbit_diagnostics` | Packaged trajectory and anchor records only. This task summarizes archived diagnostics; it does not rescore raw predictions. |
| `branch_diagnostics` | All original window JSONs and per-frame predictions, to reconstruct retained branch candidates and compare them to reference centers. |
| `failure_rescue` | Original 216-trajectory outputs, complete frozen 12×18-condition robustness outputs, frozen `manifest_12.json`, and passing robustness status. |

The source manifests intentionally retain the historical result-file hashes.
Tasks checking them stop if an input has changed; they are exact archived-result
reproduction tools, not validators for arbitrarily different new inference runs.
The five-method checks compare against frozen full-precision CSVs instead of
parsing a mutable manuscript's LaTeX layout. The original and ported source
hashes and changes are recorded in `source_manifest.json`.

## Statistical definitions and limits

- All 216 trajectories and 28,112 reference frames are evaluated. Parameters
  were fixed before the main evaluation; no training/validation/tuning subset
  was used. The obsolete 27/189 split is not used. No geographic holdout or
  verified sequence-to-site mapping is asserted.
- Additional robustness uses 12 frozen metadata-stratified trajectories and
  18 conditions: 216 runs, not 216 independent trajectories. The earlier
  24-trajectory design is not the executed protocol.
- Horizontal error is Euclidean UTM error; heading error is the absolute wrapped
  angular difference. Accuracy counts use `error <= threshold` and all reference
  frames as denominator. Candidate-quality diagnostics use the separately
  specified strict `<20 m` condition. Fallback/initialization frames remain in
  the evaluation. Missing counts are explicit; no failed frame is silently dropped.
- SD uses `ddof=0`. Bootstrap resamples whole trajectories 2,000 times with
  NumPy `default_rng(20261209)` and shared indices for paired comparisons.
  Intervals are 2.5/97.5 percentile intervals within this benchmark, without
  site-level inference or multiplicity correction.
- Timing from recorded computation and frame arrival is offline serial replay,
  not a measured online/onboard end-to-end latency. Rescue flags are not
  ground-truth-confirmed successful recovery. Forced outages are excluded from
  the natural-rejection denominator and paired against the same R0 windows.
- The interrupted flat-anchor experiment completed only 38/216; it is not
  promoted to a complete controlled geometry ablation by these scripts.

All ten raw analysis entry points were exercised locally against their archived
inputs. The portable receipt and tested environment are in `verification.json`;
large local execution outputs are kept outside this release.
The raw scripts do not modify manuscript files, input predictions or Git state.
