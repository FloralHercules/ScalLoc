"""Check frozen identities, perturbation guards and planar geometry without inference."""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from prepare_runtime import FROZEN, HERE, REPO_ROOT, REPRO_ROOT, prepare, verify_frozen


def definitions(path):
    tree = ast.parse(Path(path).read_text(encoding="utf-8-sig"))
    return {node.name: ast.dump(node, include_attributes=False) for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}


def execute(script, *arguments):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")
    process = subprocess.run([sys.executable, "-X", "utf8", str(script), *map(str, arguments)],
                             check=True, capture_output=True, text=True, encoding="utf-8", env=env)
    return json.loads(process.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "outputs/reproduction/runtime_cpu_check.json")
    args = parser.parse_args()
    report = {"frozen_files": verify_frozen(), "models_loaded": False, "gpu_used": False}
    robustness = REPRO_ROOT / "robustness"
    with tempfile.TemporaryDirectory(prefix="scalloc_cpu_check_") as temporary:
        temporary = Path(temporary)
        patched = temporary / "ScalLoc_revision.py"
        report["patch_preflight"] = execute(robustness / "run.py", "preflight", "--patched", patched)
        original = definitions(FROZEN / "ScalLoc_revision_original.py")
        actual = definitions(patched)
        if original != actual:
            raise AssertionError("Ported patch changes an archived function/class AST")
        report["patched_function_class_AST"] = {"count": len(actual), "unchanged": True}
        spec = importlib.util.spec_from_file_location("verify_patch_builder", robustness / "build.py")
        builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builder)
        changed_source = temporary / "changed.py"
        changed_source.write_bytes((FROZEN / "ScalLoc1.py").read_bytes() + b"\n")
        try:
            builder.build(changed_source, temporary / "must_not_build.py")
        except ValueError:
            report["changed_source_rejected"] = True
        else:
            raise AssertionError("Builder accepted an unrecognized source")
        paths = prepare(repo_root=args.repo_root, workspace=temporary / "layout", require_assets=False)
        report["layout_preflight"] = json.loads((paths["workspace"] / "preflight.json").read_text())
        public_matcher = paths["repo_root"] / "src/scalloc/matchers/minima.py"
        if public_matcher.is_file():
            a, b = definitions(FROZEN / "original_minima_matcher.py"), definitions(public_matcher)
            if a["MINIMA_match"] != b["MINIMA_match"]:
                raise AssertionError("Public MINIMA matching numerical function differs")
            report["public_MINIMA_match_AST_unchanged"] = True
    report["planar_geometry"] = execute(REPRO_ROOT / "planar/verify_geometry.py")
    manifest = json.loads((REPRO_ROOT / "data/robustness/manifest_12.json").read_text())
    sequences, conditions = manifest["sequences"], manifest["conditions"]
    assert len(sequences) == len({s["sequence"] for s in sequences}) == 12
    assert len(conditions) == len({c["id"] for c in conditions}) == 18
    assert sum(s["frame_count"] for s in sequences) == 1663
    assert len({(s["scene"], s["lighting"], s["motion"]) for s in sequences}) == 12
    assert "dataset_root" not in manifest
    report["manifest"] = {"sequences": 12, "conditions": 18, "tasks": 216,
                          "frames_per_condition": 1663, "all_twelve_strata": True}
    report["passed"] = True
    report["limit"] = "CPU/source checks only; GPU inference and R0 numerical equivalence must be validated on actual resources."
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
