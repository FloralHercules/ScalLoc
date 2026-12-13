# Frozen 12 × 18 robustness run

The paper's completed robustness experiment contains 12 fixed trajectories and 18 conditions, giving 216 runs and 29,934 frame evaluations. Each condition has 1,663 frames. The subset was fixed before these new robustness runs, after the main experiment; it is not a tuning subset or a geographically independent split.

The numerical runner, perturbation hooks and patch logic originate from the actual `code_v1` execution archive. `revision_hooks.py` is copied unchanged. The patch builder requires the exact frozen main-source SHA and fails on any unmatched patch anchor. Portable changes concern paths and orchestration only. The 104 patched function/class ASTs match the archived patched implementation.

The public `../data/robustness/manifest_12.json` preserves every sequence, telemetry hash, condition, bearing and yaw sign; only its obsolete machine dataset path was removed. The original and public manifest hashes are recorded in provenance. Since this intentionally changes the manifest byte hash, old completed-task identities cannot be resumed with the public manifest. Start new output directories; do not rewrite historical completion markers.

## CPU validation

```bash
python reproduction/robustness/run.py preflight
python reproduction/runtime/verify_cpu.py
```

These checks create patched code under `outputs/` and do not run inference. The old automatic 24-trajectory manifest-generation action is disabled; use the bundled frozen 12-trajectory manifest.

## Explicit GPU execution

Configure external assets using `../runtime/config.example.json`. A short R0 pilot:

```bash
python reproduction/robustness/run.py run --config /path/to/runtime.json --conditions R0 --max-tasks 1 --max-windows 2 --output outputs/reproduction/robustness_pilot/robustness_full
```

The full approved grid, in a fresh directory:

```bash
python reproduction/robustness/run.py run --config /path/to/runtime.json
```

Default output is `outputs/reproduction/robustness/robustness_full/<condition>/<sequence>`. Resume skips a task only when its source, implementation, manifest, partial-run settings and stored output hashes match. Use separate pilot/full directories. `--sequences` and `--conditions` accept comma-separated IDs; selected subsets do not satisfy the complete-publication gate. No queue starts merely by importing a script or running a preflight.

## Complete-run aggregation

First produce the same-environment Full reference with `../planar/run_flat_anchor.py --mode full`. Then:

```bash
python reproduction/robustness/aggregate_robust12.py --results-root outputs/reproduction/robustness --manifest reproduction/data/robustness/manifest_12.json --full-reference outputs/reproduction/planar/E2_reference_full --require-all
```

`--results-root` is the parent of `robustness_full`, not that directory itself. The gate checks all 216 tasks, per-frame coverage, ground truth, output checksums, consistent implementation identities, and equality of the 12 R0 results to the Full reference. It emits E3/E4/E5, recovery and latency tables under `outputs/reproduction/robustness/results`. Bootstrap defaults are 2,000 trajectory resamples and seed 20261209. The copied `aggregate_new_results.py` and `aggregate_diagnostics.py` provide shared numerical logic; the finalized 12-sequence gate is `aggregate_robust12.py`.

Latency/recovery timing uses offline serial replay driven by measured window compute durations; it is not measured onboard live latency. Recovery is confirmed using consecutive first-output frames, not retrospective corrected trajectories. A rescue/relocalization flag alone is not ground-truth success. No unfinished E2 or obsolete 24-sequence results are promoted to a completed table.
