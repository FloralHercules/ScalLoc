"""Prepare external paths for frozen inference without loading models or a GPU."""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
REPRO_ROOT = HERE.parent
REPO_ROOT = REPRO_ROOT.parent
DEFAULT_CONFIG = HERE / "config.example.json"
FROZEN = HERE / "frozen"
SOURCE_SHA256 = "480bb93acbd133c65a55a216ee3ace0d48ead1f162a3c2003fb9744147990ec9"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolve_config(config=DEFAULT_CONFIG, repo_root=None, workspace=None):
    root = Path(repo_root or REPO_ROOT).expanduser().resolve()
    values = json.loads(Path(config).read_text(encoding="utf-8-sig"))
    keys = ("dataset_root", "reference_map", "region_config", "vggt_weights",
            "minima_weights", "dinov2_weights", "workspace")
    if set(values) != set(keys):
        raise ValueError(f"Configuration must contain exactly {keys}")
    paths = {}
    for key in keys:
        path = Path(values[key]).expanduser()
        paths[key] = path.resolve() if path.is_absolute() else (root / path).resolve()
    if workspace is not None:
        paths["workspace"] = Path(workspace).expanduser().resolve()
    paths["repo_root"] = root
    return paths


def verify_frozen():
    manifest = json.loads((HERE / "frozen_manifest.json").read_text(encoding="utf-8"))
    checked = []
    for record in manifest["files"]:
        path = FROZEN / record["file"]
        if digest(path) != record["sha256"]:
            raise ValueError(f"Frozen source changed: {record['file']}")
        if path.suffix == ".py":
            ast.parse(path.read_text(encoding="utf-8-sig"))
        checked.append(record["file"])
    if digest(FROZEN / "ScalLoc1.py") != SOURCE_SHA256:
        raise ValueError("Unexpected main implementation version")
    return checked


def region_parameters(paths):
    import yaml
    source = yaml.safe_load(paths["region_config"].read_text(encoding="utf-8-sig"))
    frozen = yaml.safe_load((FROZEN / "changsha.yaml").read_text(encoding="utf-8-sig"))
    for key, value in frozen.items():
        if key.endswith("_PATH"):
            continue
        if key not in source or source[key] != value:
            raise ValueError(f"Region geometry differs from the frozen benchmark: {key}")
    result = dict(source)
    result["changsha_HIGH_REF_PATH"] = str(paths["reference_map"])
    # Compatibility placeholder only: this frozen utils loader does not load DSM.
    result["changsha_HIGH_DSM_PATH"] = ""
    return result


def preflight(paths, require_vggt=True):
    checked = verify_frozen()
    needed = ["dataset_root", "reference_map", "region_config", "minima_weights", "dinov2_weights"]
    if require_vggt:
        needed.append("vggt_weights")
    missing = [key for key in needed if not paths[key].exists()]
    for name in ("src/scalloc/matchers/minima.py", "third_party/minima/load_model.py"):
        if not (paths["repo_root"] / name).is_file():
            missing.append(name)
    if require_vggt and not (paths["repo_root"] / "third_party/vggt/vggt/models/vggt.py").is_file():
        missing.append("third_party/vggt/vggt/models/vggt.py")
    geometry_checked = False
    if paths["region_config"].is_file():
        region_parameters(paths)
        geometry_checked = True
    return {"ready": not missing, "checked_frozen_files": checked, "missing_resources": missing,
            "region_geometry_checked": geometry_checked, "models_loaded": False,
            "gpu_used": False, "weights_hashed": False,
            "note": "Presence and source checks; not a GPU or numerical inference validation."}


def prepare(config=DEFAULT_CONFIG, repo_root=None, workspace=None, require_assets=True, require_vggt=True):
    paths = resolve_config(config, repo_root, workspace)
    report = preflight(paths, require_vggt)
    if require_assets and not report["ready"]:
        raise FileNotFoundError("Missing reproduction resources: " + ", ".join(report["missing_resources"]))
    target = paths["workspace"]
    if target == HERE or HERE in target.parents or FROZEN == target or FROZEN in target.parents:
        raise ValueError("Runtime outputs must not be written inside reproduction/runtime")
    target.mkdir(parents=True, exist_ok=True)
    copies = {"ScalLoc1.py": "ScalLoc1.py", "utils.py": "utils.py",
              "legacy_minima_se2.py": "绝了卧槽_MINIMA_SE2.py",
              "vggt_reconstructor.py": "参考/vggt_reconstructor.py",
              "local_image_io.py": "local_image_io.py"}
    for source, destination in copies.items():
        dest = target / destination
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(FROZEN / source, dest)
    for relative in ("Matching_Models/__init__.py", "Matching_Models/MINIMA/__init__.py"):
        dest = target / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("", encoding="utf-8")
    (target / "Matching_Models/MINIMA/MINIMA_match1.py").write_text(
        '"""Compatibility import; configuration/weights remain in the public package."""\n'
        'from scalloc.matchers.minima import MINIMA_Init, MINIMA_match\n', encoding="utf-8")
    if paths["region_config"].is_file():
        import yaml
        dest = target / "data/Regions_params/changsha.yaml"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(yaml.safe_dump(region_parameters(paths), sort_keys=False), encoding="utf-8")
    (target / "runtime_paths.json").write_text(json.dumps({k: str(v) for k, v in paths.items()}, indent=2), encoding="utf-8")
    (target / "preflight.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return paths


def activate(paths):
    """Set only I/O/module locations. This does not instantiate a model."""
    os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = str(2**40)
    os.environ["SCALLOC_PROJECT_ROOT"] = str(paths["workspace"])
    os.environ["THERMAL_UAV_DATASET_ROOT"] = str(paths["dataset_root"])
    os.environ["MINIMA_WEIGHTS_PATH"] = str(paths["minima_weights"])
    os.environ["DINOV2_WEIGHTS_PATH"] = str(paths["dinov2_weights"])
    for key in ("ENABLE_FRAME_PITCH_HEIGHT_PERTURBATION", "USE_VGGT_PITCH_HEIGHT",
                "PITCH_NOISE_MAX_ABS_DEG", "HEIGHT_NOISE_MAX_ABS_FRACTION"):
        os.environ[key] = "0"
    for path in (paths["repo_root"] / "src", paths["repo_root"] / "third_party/vggt", paths["workspace"]):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    os.chdir(paths["workspace"])
    if os.name == "nt":
        from local_image_io import install_windows_unicode_io
        install_windows_unicode_io()


def configure_native(module, paths):
    """The only native overrides: project root, dataset root and checkpoint lookup."""
    module.ROOT = paths["workspace"]
    module.DATASET_ROOT = paths["dataset_root"]
    module.find_vggt_safetensors = lambda: paths["vggt_weights"]
    return module


def load_native(paths, source=None, module_name="scalloc_frozen_native"):
    source = Path(source or paths["workspace"] / "ScalLoc1.py").resolve()
    if digest(source) != SOURCE_SHA256:
        raise ValueError("Refusing an unrecognized frozen implementation")
    activate(paths)
    spec = importlib.util.spec_from_file_location(module_name, source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return configure_native(module, paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--repo-root", type=Path)
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--planar", action="store_true", help="E1 does not need the VGGT checkpoint")
    parser.add_argument("--allow-missing-assets", action="store_true", help="Prepare code layout only for CPU inspection")
    args = parser.parse_args()
    paths = resolve_config(args.config, args.repo_root, args.workspace)
    if args.check_only:
        report = preflight(paths, require_vggt=not args.planar)
    else:
        paths = prepare(args.config, args.repo_root, args.workspace, not args.allow_missing_assets, not args.planar)
        report = preflight(paths, require_vggt=not args.planar)
    print(json.dumps(report, indent=2))
    if not report["ready"] and not args.allow_missing_assets:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
