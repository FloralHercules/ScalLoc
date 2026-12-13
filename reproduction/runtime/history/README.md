# Historical Direct/BEV and window/keyframe experiment sources

This archive is the recovered `legacy_end` tree. Its `ScalLoc1.py` differs from the native source used for the finalized E1/Full/12 × 18 experiments. Keeping its actual scripts and configurations preserves provenance; it does not prove that a new run reproduces every reported historical result.

All 17 original files are preserved byte-for-byte as inert `archive/<original-name>.source` files, with hashes in `manifest.json`. This prevents accidentally running an old driver that edits `ScalLoc1.py` in the published source tree. The archive includes Direct/BEV switching, both standalone configurations, all three window/keyframe drivers, shell launchers, analysis/planning scripts, the historical native implementation, its legacy helper, utilities, requirements and original entry point.

## Explicit work copy

Never run the archived drivers in `reproduction/`. Restore them to an empty generated directory using the portable resource configuration:

```bash
python reproduction/runtime/history/run_history.py prepare --config /path/to/runtime.json --work-copy outputs/reproduction/history_branch
```

This copies only code, creates the compatibility map/matcher layout and emits a resource-aware `run.py`; the original entry is retained as `run_original.py`. Existing nonempty directories are rejected. Data and model paths remain external. Preparing a work copy does not launch inference.

## Direct-only and BEV-only

Two different historical parameter sources exist, so the choice is deliberately explicit:

- `runner-switches`: the seven branch flags actually applied by `run_ablation_experiments.py`.
- `standalone-config`: all constants in `config_ly_only.py` or `config_bev_only.py`, including different VGGT window/grid/scale settings. This is not equivalent to applying only the seven runner flags.

```bash
python reproduction/runtime/history/run_history.py branch --work-copy outputs/reproduction/history_branch --mode ly_only --parameters runner-switches --prepare-only
python reproduction/runtime/history/run_history.py branch --work-copy outputs/reproduction/history_branch --mode ly_only --parameters runner-switches --sequences Rural_Day_Straight_H150_P30_S01 --max-windows 2
```

Use a separate work copy for `--mode bev_only` and for each different parameter policy. The driver modifies only module-level constants in a newly generated historical-source file and verifies that function/class ASTs remain unchanged. The recorded profile states which exact parameter source was used. `ly_only` is the historical name for the Direct-only branch. This entry does not fabricate equivalence with the current native implementation or certify historical numerical results.

## Original window/keyframe drivers

The archived candidate grid is windows `[8, 12, 16]` × keyframes `[1, 3, 5]`. Restore a fresh work copy for each driver, then explicitly invoke it:

```bash
python reproduction/runtime/history/run_history.py prepare --config /path/to/runtime.json --work-copy outputs/reproduction/history_grid
python reproduction/runtime/history/run_history.py execute --work-copy outputs/reproduction/history_grid --entry run_full_hyperparameter_no_timeout.py
```

Other preserved executable choices are `run_full_hyperparameter_sweep.py`, `run_hyperparameter_sweep.py`, and `run_ablation_experiments.py`. The original drivers retain their historical selection, timeout, logging and backup behavior inside the generated work copy only. The three generated sweep copies replace their fragile line-based `modify_config` with complete AST-based assignment replacement: otherwise a multiline `BATCH_DATASET_NAMES` expression in this recovered snapshot could be left syntactically invalid. This repairs orchestration, leaves numerical functions unchanged, and is recorded in the work-copy manifest; archived originals remain untouched. Inspect the original policies before choosing a driver; the old ablation launcher also contains its historical dataset-label list. The explicit `branch` command is clearer for selecting public sequence IDs.

No historical GPU experiment was launched during packaging. CPU checks cover snapshot hashes, working-copy isolation, parameter extraction and function-AST preservation. Old shell scripts remain archived evidence; they are not automatically executed and may contain platform-specific paths. These historical experiments are separate from the finalized robustness runner and the incomplete 38/216 flat ablation.
