from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Iterable, Sequence

from .dataset import DEFAULT_DATASET_ROOT, DEFAULT_DOP_PATH, DEFAULT_DSM_PATH, discover_sequences


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument(
        "--sequence",
        action="append",
        default=[],
        help="Sequence name/glob; repeat or use comma-separated values. Omit for all.",
    )
    parser.add_argument("--manifest", type=Path, default=None, help="Optional JSON sequence-name list")
    parser.add_argument("--dop", type=Path, default=DEFAULT_DOP_PATH)
    parser.add_argument("--dsm", type=Path, default=DEFAULT_DSM_PATH)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Result root. Omit to use Other_methods/logs/<method>.",
    )
    parser.add_argument("--max-sequences", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--visualize", action="store_true")


def selected_sequence_paths(args: argparse.Namespace) -> list[Path]:
    return discover_sequences(
        args.dataset_root,
        args.sequence,
        manifest=args.manifest,
        max_sequences=args.max_sequences,
    )


def dependency_report(
    *,
    modules: Sequence[str] = (),
    files: Sequence[str | Path] = (),
) -> dict[str, object]:
    module_status = {name: importlib.util.find_spec(name) is not None for name in modules}
    file_status = {str(Path(path).resolve()): Path(path).is_file() for path in files}
    return {
        "modules": module_status,
        "files": file_status,
        "ok": all(module_status.values()) and all(file_status.values()),
    }


def write_validation_report(
    output_dir: str | Path,
    method: str,
    sequence_paths: Sequence[Path],
    dependencies: dict[str, object],
    *,
    extra: dict[str, object] | None = None,
) -> Path:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    payload = {
        "method": method,
        "sequence_count": len(sequence_paths),
        "sequences": [path.name for path in sequence_paths],
        "dependencies": dependencies,
        **(extra or {}),
    }
    path = output / "validation_report.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
