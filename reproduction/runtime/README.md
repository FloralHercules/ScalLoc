# Frozen experiment runtime

The release application and the archived paper experiment are separate entry points. This directory preserves the exact experiment source with main SHA256 `480bb93acbd133c65a55a216ee3ace0d48ead1f162a3c2003fb9744147990ec9`. `frozen_manifest.json` authenticates all 11 original files. Do not edit `frozen/` to change paths.

`prepare_runtime.py` creates a compatibility layout under `outputs/reproduction/runtime` without copying data, maps or checkpoints. It copies the frozen modules, writes a map configuration, and adds an import shim from the historical MINIMA module name to `scalloc.matchers.minima`. Public MINIMA matching code was checked against the original function AST. Only its checkpoint locations are configured through `MINIMA_WEIGHTS_PATH` and `DINOV2_WEIGHTS_PATH`.

Copy `config.example.json` to a local JSON file and set dataset, map, region configuration and checkpoint paths. Relative paths resolve against the repository root, not the shell working directory. The public dataset/weights bundle uses the paths already shown in the example. The region YAML's geometric values must match the frozen Changsha benchmark; only file-path values are rewritten. The default pipeline does not load a DSM.

```bash
python reproduction/runtime/prepare_runtime.py --config /path/to/runtime.json --check-only
python reproduction/runtime/prepare_runtime.py --config /path/to/runtime.json
python reproduction/runtime/verify_cpu.py
```

`--check-only` reports missing resources without loading any models or using a GPU. `--allow-missing-assets` permits preparing only the small code layout for inspection; it does not make inference ready. E1 can add `--planar`, because it does not require a VGGT checkpoint. `--repo-root` supports a separate public checkout, and `--workspace` changes the generated compatibility directory.

Actual inference requires the public repository's dependencies and `third_party/minima`, `third_party/vggt`, plus PyTorch/torchvision, NumPy, OpenCV, pandas, PyYAML, SciPy, scikit-learn, plyfile, tifffile, safetensors, Pillow, Matplotlib and tqdm. The CPU verifier needs NumPy, OpenCV and PyYAML. No script installs packages or downloads weights automatically.

After importing the frozen program, `configure_native` overrides exactly three resource bindings: `ROOT`, `DATASET_ROOT`, and `find_vggt_safetensors`. Numerical inference functions and thresholds remain unchanged. Windows compatibility installs the existing Unicode image-file I/O adapter; it changes path handling, not pixels or algorithms.

The optional template-matching experimental branch is not the frozen paper setting and is not packaged here. The frozen MINIMA configuration remains unchanged. Do not alter experimental constants to enable unsupported branches and call that the same reproduction.

## Checks and limits

The CPU verifier checks the frozen hashes, rejection of changed source bytes, all 104 patched top-level function/class ASTs against the archived patched program, initial perturbations, timestamp fallback, complete map-anchor exclusion during outage, and synthetic calibrated homography/ray-flattening geometry. It also checks the 12 × 18 manifest and public MINIMA match-function AST when the public checkout is present.

During packaging, native, legacy, VGGT helper and MINIMA shim imports also succeeded with CUDA devices hidden, without creating a runtime context or loading weights. These checks are not GPU inference or accuracy validation. New GPU runs must validate R0 against the Full reference using the aggregation gate. Old completed-task directories must not be mixed with new portable-run identities.

Frozen source files can retain historical default/cache references as source evidence; the compatibility layer overrides active data/checkpoint locations. Generated local configuration and audit JSON may contain the current user's absolute paths and belong in `outputs/`, not in version control.
