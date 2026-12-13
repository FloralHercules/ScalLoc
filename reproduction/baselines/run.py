"""Run a declared baseline with explicit external sources and assets.

--preflight uses only the standard library: it never loads a model or CUDA.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import runpy
import sys

from baseline_runtime import BASE_DIR, configure, install_resource_adapters, output_root, resource, source_path


def registry():
    return json.loads((BASE_DIR / "methods.json").read_text(encoding="utf-8"))


def preflight(method, check_hashes=True):
    entry = registry()[method]
    checks = {}
    gaps = list(entry.get("gaps", []))
    checks["entrypoint"] = bool(entry.get("entrypoint")) and (BASE_DIR / entry["entrypoint"]).is_file()
    snapshots = json.loads((BASE_DIR / "upstream_snapshots.json").read_text(encoding="utf-8"))
    for component in entry.get("sources", []):
        root = source_path(component)
        checks[f"source:{component}"] = root.is_dir()
        for item in snapshots.get(component, {}).get("files", []):
            path = root / item["path"]
            exists = path.is_file()
            checks[f"source_file:{component}/{item['path']}"] = exists and (
                not check_hashes or hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"])
    for key in entry.get("resources", []):
        path = resource(key)
        checks[f"resource:{key}"] = path.is_dir() if key in {"dataset_root", "native_cache"} else path.is_file()
    for component, relative_paths in entry.get("source_required_files", {}).items():
        for relative in relative_paths:
            checks[f"dependency_file:{component}/{relative}"] = (source_path(component) / relative).is_file()
    for module in entry.get("modules", []):
        try:
            checks[f"module:{module}"] = importlib.util.find_spec(module) is not None
        except (ImportError, ModuleNotFoundError, ValueError):
            checks[f"module:{module}"] = False
    if "orb_binary" in entry.get("resources", []) and resource("orb_binary").is_file():
        with resource("orb_binary").open("rb") as stream:
            magic = stream.read(4)
        if sys.platform == "win32":
            checks["orb_binary_host_format"] = magic[:2] == b"MZ"
        elif sys.platform.startswith("linux"):
            checks["orb_binary_host_format"] = magic == b"\x7fELF"
    if entry.get("periodic"):
        cache = resource("native_cache") / entry["native_method"]
        checks["native_cache_method"] = cache.is_dir() and any(cache.glob("*/info.json"))
        for info_file in sorted(cache.glob("*/info.json")):
            valid = False
            try:
                info = json.loads(info_file.read_text(encoding="utf-8-sig"))
                valid = (info["method"] == entry["native_method"] and info["frames"] > 0
                         and len(info["images"]) == info["frames"])
                if info["raw_file"]:
                    raw = (info_file.parent / info["raw_file"]).resolve()
                    valid = valid and raw.parent == info_file.parent.resolve() and raw.is_file()
                    valid = valid and hashlib.sha256(raw.read_bytes()).hexdigest() == info["raw_sha256"]
                else:
                    valid = valid and info["scale"] is None
            except (KeyError, ValueError, TypeError, OSError):
                valid = False
            checks[f"cache:{info_file.parent.name}"] = valid
    return {"method": method, "ready": all(checks.values()) and not gaps, "checks": checks,
            "gaps": gaps, "source_hashes_checked": check_hashes,
            "scope": "File, source fingerprint and import-spec checks only; no model or GPU execution.",
            "protocol": entry["protocol"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=list(registry()))
    parser.add_argument("--config", type=Path, help="Private JSON configuration; relative paths resolve beside this file.")
    parser.add_argument("--list", action="store_true", help="List paper and auxiliary method mappings.")
    parser.add_argument("--preflight", action="store_true", help="Read-only dependency check without importing numerical libraries.")
    parser.add_argument("--skip-source-hashes", action="store_true", help="Explicitly allow different external code; not exact-snapshot reproduction.")
    parser.add_argument("--adapter-help", action="store_true", help="Show the actual adapter CLI; imports its numerical dependencies but loads no model.")
    parser.add_argument("adapter_args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.list:
        print(json.dumps(registry(), indent=2))
        return 0
    if not args.method:
        parser.error("--method is required unless --list is used")
    if args.config:
        configure(args.config)
    entry = registry()[args.method]
    report = preflight(args.method, not args.skip_source_hashes)
    if args.preflight:
        print(json.dumps(report, indent=2))
        return 0 if report["ready"] else 2
    if not entry.get("entrypoint"):
        parser.error("This row is delegated to another reproduction entrypoint; see methods.json and README.md.")
    if not args.adapter_help and not report["ready"]:
        print(json.dumps(report, indent=2))
        return 2
    install_resource_adapters()
    extra = args.adapter_args
    if extra[:1] == ["--"]:
        extra = extra[1:]
    script = BASE_DIR / entry["entrypoint"]
    # The periodic experiment retains its own exact historical evaluator snapshot.
    # A fresh process is used for every method; do not reuse imported evaluators.
    if entry.get("periodic"):
        sys.path.insert(0, str(script.parent))
    if args.adapter_help:
        arguments = ["--help"]
    elif entry.get("periodic"):
        arguments = ["--methods", entry["native_method"], "--output", str(output_root() / args.method), *extra]
    else:
        arguments = ["--dataset-root", str(resource("dataset_root")), "--dop", str(resource("reference_map")),
                     "--dsm", str(resource("dsm_map")), "--output-dir", str(output_root() / args.method),
                     *entry.get("arguments", []), *extra]
    sys.argv = [str(script), *arguments]
    runpy.run_path(str(script), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
