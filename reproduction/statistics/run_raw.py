"""Recompute statistics from externally supplied archived per-frame predictions."""
from __future__ import annotations
import argparse
import contextlib
import io
import json
from pathlib import Path
import runpy
import sys
import portable


def main():
    here = Path(__file__).resolve().parent
    tasks = sorted(p.stem for p in (here / "raw").glob("*.py"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=tasks)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Do not use python -O: scientific integrity assertions must remain enabled")
    ctx = portable.CTX = portable.Context(args.config, args.output)
    sys.argv = [str(here / "raw" / (args.task + ".py"))]
    if args.task == "failure_rescue":
        sys.argv += ["--original-root", str(ctx.root("full")),
                     "--robust-root", str(ctx.root("robust")),
                     "--manifest", str(ctx.root("robust_manifest")),
                     "--dataset-manifest", str(ctx.data / "core/dataset_manifest.csv"),
                     "--robust-status", str(ctx.root("robust_status")),
                     "--output", str(ctx.output)]
    elif args.task == "branch_diagnostics":
        sys.argv += ["--source-root", str(ctx.root("full")), "--output", str(ctx.output)]
    elif args.task == "window_parameters":
        sys.argv += ["--result-root", str(ctx.root("scalloc") / "Result"),
                     "--output-dir", str(ctx.output)]
    capture = io.StringIO()
    success = False
    try:
        with contextlib.redirect_stdout(capture):
            runpy.run_path(sys.argv[0], run_name="__main__")
        success = True
    finally:
        (ctx.output / "execution.log.txt").write_text(capture.getvalue(), encoding="utf-8")
        ctx.scrub_outputs()
        (ctx.output / "run_status.json").write_text(json.dumps({
            "task": args.task, "status": "passed" if success else "failed",
            "input_level": "external archived raw predictions / diagnostics",
            "inference_run": False,
            "source_script": "raw/" + args.task + ".py",
            "assertions_enabled": __debug__,
        }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"task": args.task, "status": "passed", "output": str(ctx.output)}))


if __name__ == "__main__":
    main()
