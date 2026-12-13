"""Inspect or install the selected native-source overlays in an external checkout.

Default is a dry run. --apply backs up existing differing files before replacing
them. No repository is downloaded, deleted, built, or executed.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil

BASE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--component", required=True)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    snapshots = json.loads((BASE / "upstream_snapshots.json").read_text(encoding="utf-8"))
    if args.component not in snapshots:
        parser.error("Unknown component")
    destination = args.destination.resolve()
    if not destination.is_dir():
        parser.error("Destination must be an existing external source checkout")
    operations = []
    for item in snapshots[args.component]["files"]:
        rel = Path(item["path"])
        source = BASE / "source_overlays" / args.component / rel
        target = (destination / rel).resolve()
        if destination not in target.parents:
            parser.error("An overlay target escapes the selected checkout")
        if hashlib.sha256(source.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Overlay fingerprint mismatch: {rel}")
        existing = hashlib.sha256(target.read_bytes()).hexdigest() if target.is_file() else None
        action = "unchanged" if existing == item["sha256"] else ("replace_with_backup" if existing else "create")
        operations.append({"path": rel.as_posix(), "action": action, "before_sha256": existing,
                           "after_sha256": item["sha256"]})
        if args.apply and action != "unchanged":
            if existing:
                backup = destination / ".scalloc-originals" / existing / rel
                backup.parent.mkdir(parents=True, exist_ok=True)
                if not backup.exists():
                    shutil.copyfile(target, backup)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
    print(json.dumps({"component": args.component, "applied": args.apply, "operations": operations}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
