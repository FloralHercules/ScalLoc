"""Restore and explicitly execute historical experiments in a separate work copy."""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPRO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPRO_ROOT))
from runtime.prepare_runtime import DEFAULT_CONFIG, prepare, activate, configure_native, preflight

ARCHIVE = HERE / "archive"
MARKER = "historical_work_copy.json"
ENTRIES = ("run_ablation_experiments.py", "run_full_hyperparameter_no_timeout.py",
           "run_full_hyperparameter_sweep.py", "run_hyperparameter_sweep.py")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked_target(path):
    target = Path(path).expanduser().resolve()
    if target == REPRO_ROOT or REPRO_ROOT in target.parents or target in REPRO_ROOT.parents:
        raise ValueError("Choose a separate generated work copy, outside reproduction/ and its ancestors")
    return target


def read_paths(target):
    if not (target / MARKER).is_file():
        raise ValueError("Run the explicit prepare action for this work copy first")
    paths = {k: Path(v) for k, v in json.loads((target / "runtime_paths.json").read_text()).items()}
    if paths["workspace"].resolve() != target:
        raise ValueError("Work copy moved; prepare a fresh copy instead of reusing old paths")
    return paths


def prepare_copy(args):
    target = checked_target(args.work_copy)
    if target.exists() and any(target.iterdir()):
        raise ValueError("Use an empty work-copy directory; existing outputs are never replaced")
    manifest = json.loads((HERE / "manifest.json").read_text())
    for item in manifest["files"]:
        if digest(ARCHIVE / item["archive_file"]) != item["sha256"]:
            raise ValueError(f"Historical source changed: {item['name']}")
    paths = prepare(args.config, args.repo_root, target, require_assets=not args.allow_missing_assets)
    for item in manifest["files"]:
        shutil.copyfile(ARCHIVE / item["archive_file"], target / item["name"])
    # Old full-grid drivers replace only the first line of a potentially
    # multiline BATCH_DATASET_NAMES assignment. Repair that orchestration bug
    # in generated copies only; the archived scripts remain byte-identical.
    (target / "history_portable_constants.py").write_text(
        'import sys\nfrom pathlib import Path\n'
        f'sys.path.insert(0, {str(REPRO_ROOT)!r})\n'
        'from runtime.history.run_history import replace_constants\n'
        'def apply(path, values):\n'
        '    path = Path(path)\n'
        '    path.write_text(replace_constants(path.read_text(encoding="utf-8-sig"), values), encoding="utf-8")\n',
        encoding="utf-8")
    for entry in ENTRIES[1:]:
        path = target / entry
        text = path.read_text(encoding="utf-8-sig")
        tree = ast.parse(text)
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "HyperparameterExperiment")
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "modify_config")
        replacement = '''    def modify_config(self):
        from history_portable_constants import apply
        values = {"VGGT_WINDOW_SIZE": self.window_size, "MULTIFRAME_KEYFRAME_COUNT": self.keyframe_count}
        selected = getattr(self, "dataset_list", None)
        values["BATCH_DATASET_NAMES"] = list(selected) if selected else []
        values["BATCH_MAX_DATASETS"] = 0
        apply(ROOT / "ScalLoc1.py", values)
'''
        lines = text.splitlines(keepends=True)
        lines[method.lineno - 1:method.end_lineno] = [replacement]
        text = "".join(lines)
        ast.parse(text)
        path.write_text(text, encoding="utf-8")
    # The original entry imports the local program; resource adapters are added
    # only in this generated copy, and are not mixed into the archived source.
    (target / "run_original.py").write_bytes((target / "run.py").read_bytes())
    (target / "run.py").write_text(
        '"""Generated resource adapter for the historical program."""\n'
        'import json, sys\nfrom pathlib import Path\n'
        f'sys.path.insert(0, {str(REPRO_ROOT)!r})\n'
        'from runtime.prepare_runtime import activate, configure_native\n'
        'root = Path(__file__).resolve().parent\n'
        'paths = {k: Path(v) for k,v in json.loads((root / "runtime_paths.json").read_text()).items()}\n'
        'activate(paths)\nimport ScalLoc1\nconfigure_native(ScalLoc1, paths)\n'
        'if __name__ == "__main__": ScalLoc1.run_batch()\n', encoding="utf-8")
    record = {"source": "historical_legacy_end_snapshot", "main_sha256": digest(target / "ScalLoc1.py"),
              "same_as_native_paper_source": False, "inference_run": False,
              "adapter": "generated run.py changes resource bindings only",
              "driver_repair": "Three generated sweep modify_config methods use AST-safe complete assignments; archived originals are unchanged."}
    (target / MARKER).write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2))


def profile_parameters(mode, policy):
    if policy == "standalone-config":
        file = "config_ly_only.py" if mode == "ly_only" else "config_bev_only.py"
        tree = ast.parse((ARCHIVE / (file + ".source")).read_text(encoding="utf-8-sig"))
        return {node.targets[0].id: ast.literal_eval(node.value) for node in tree.body
                if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)}
    tree = ast.parse((ARCHIVE / "run_ablation_experiments.py.source").read_text(encoding="utf-8-sig"))
    experiments = next(n.value for n in tree.body if isinstance(n, ast.Assign)
                       and any(isinstance(t, ast.Name) and t.id == "EXPERIMENTS" for t in n.targets))
    selected = next(v for k, v in zip(experiments.keys, experiments.values) if ast.literal_eval(k) == mode)
    params = next(v for k, v in zip(selected.keys, selected.values) if ast.literal_eval(k) == "params")
    return ast.literal_eval(params)


def replace_constants(text, values):
    tree = ast.parse(text)
    assignments = {n.targets[0].id: n for n in tree.body if isinstance(n, ast.Assign)
                   and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)}
    unknown = set(values) - set(assignments)
    if unknown:
        raise ValueError(f"Parameters not found in historical source: {sorted(unknown)}")
    lines = text.splitlines(keepends=True)
    changes = [(assignments[key].lineno - 1, assignments[key].end_lineno, f"{key} = {value!r}\n")
               for key, value in values.items()]
    for start, stop, replacement in sorted(changes, reverse=True):
        lines[start:stop] = [replacement]
    result = "".join(lines)
    before = [ast.dump(n, include_attributes=False) for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    after = [ast.dump(n, include_attributes=False) for n in ast.parse(result).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    if before != after:
        raise AssertionError("Configuration replacement changed a numerical function/class")
    return result


def branch(args):
    target = checked_target(args.work_copy)
    paths = read_paths(target)
    params = profile_parameters(args.mode, args.parameters)
    source = (ARCHIVE / "ScalLoc1.py.source").read_text(encoding="utf-8-sig")
    configured = replace_constants(source, params)
    generated = target / f"ScalLoc_{args.mode}.py"
    generated.write_text(configured, encoding="utf-8")
    record = {"mode": args.mode, "parameter_policy": args.parameters, "parameters": params,
              "original_legacy_sha256": digest(ARCHIVE / "ScalLoc1.py.source"),
              "configured_source_sha256": digest(generated), "numerical_function_AST_unchanged": True,
              "same_as_current_native_source": False, "inference_run": False}
    (target / f"{args.mode}_profile.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    if args.prepare_only:
        print(json.dumps(record, indent=2))
        return
    status = preflight(paths)
    if not status["ready"]:
        raise FileNotFoundError("Missing assets: " + ", ".join(status["missing_resources"]))
    activate(paths)
    spec = importlib.util.spec_from_file_location("historical_branch", generated)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    configure_native(module, paths)
    if args.sequences:
        module.BATCH_DATASET_NAMES = args.sequences.split(",")
    module.VGGT_MAX_WINDOWS = args.max_windows
    module.run_batch()


def execute_entry(args):
    target = checked_target(args.work_copy)
    paths = read_paths(target)
    status = preflight(paths)
    if not status["ready"]:
        raise FileNotFoundError("Missing assets: " + ", ".join(status["missing_resources"]))
    env = dict(os.environ, THERMAL_UAV_DATASET_ROOT=str(paths["dataset_root"]),
               MINIMA_WEIGHTS_PATH=str(paths["minima_weights"]), DINOV2_WEIGHTS_PATH=str(paths["dinov2_weights"]))
    raise SystemExit(subprocess.call([sys.executable, str(target / args.entry)], cwd=target, env=env))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--work-copy", required=True)
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--repo-root")
    p.add_argument("--allow-missing-assets", action="store_true")
    p = sub.add_parser("branch")
    p.add_argument("--work-copy", required=True)
    p.add_argument("--mode", choices=("ly_only", "bev_only"), required=True)
    p.add_argument("--parameters", choices=("runner-switches", "standalone-config"), required=True)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--sequences")
    p.add_argument("--max-windows", type=int, default=0)
    p = sub.add_parser("execute")
    p.add_argument("--work-copy", required=True)
    p.add_argument("--entry", choices=ENTRIES, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare_copy(args)
    elif args.action == "branch":
        branch(args)
    else:
        execute_entry(args)


if __name__ == "__main__":
    main()
