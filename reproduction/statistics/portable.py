"""Explicit path configuration shared by the archived CPU audits."""
from __future__ import annotations

import json
from pathlib import Path
import sys

CTX = None


class Context:
    def __init__(self, config: Path, output: Path):
        self.config = config.resolve()
        payload = json.loads(self.config.read_text(encoding="utf-8-sig"))
        self.roots = {}
        for key, value in payload.get("roots", {}).items():
            p = Path(value).expanduser()
            self.roots[key] = (p if p.is_absolute() else self.config.parent / p).resolve()
        self.data = Path(__file__).resolve().parent.parent / "data/statistics"
        self.output = output.resolve()
        if self.output == self.data or self.output.is_relative_to(self.data):
            raise ValueError("Output must not overwrite the packaged input data")
        for p in self.roots.values():
            if self.output == p:
                raise ValueError("Output must not be an external input root")
        self.output.mkdir(parents=True, exist_ok=True)

    def root(self, name):
        if name not in self.roots:
            raise ValueError(f"Missing external root {name!r}; see config.example.json")
        return self.roots[name]

    def path(self, value):
        if isinstance(value, Path):
            return value
        aliases = {
            "@scalloc/Result/ws12_kf3_20260824_113209": "full",
            "@scalloc/data/Thermal-UAV-v2/test/changsha": "dataset",
            "@scalloc/Result/结果分析": "ablation",
            "@revision/remote_results/E1_planar_full": "planar",
        }
        for prefix, root in aliases.items():
            if root in self.roots and (value == prefix or value.startswith(prefix + "/")):
                return self.root(root) / value[len(prefix):].lstrip("/")
        if value.startswith("@"):
            name, _, rest = value[1:].partition("/")
            return self.root(name) / rest
        return Path(value)

    def expand(self, value):
        if isinstance(value, dict):
            return {self.expand(k): self.expand(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.expand(v) for v in value]
        if isinstance(value, str) and value.startswith("@"):
            name = value[1:].split("/", 1)[0]
            if name in self.roots:
                return str(self.path(value))
        return value

    def load_json(self, path):
        return self.expand(json.loads(Path(path).read_text(encoding="utf-8-sig")))

    def scrub_outputs(self):
        """Keep output provenance portable without changing numerical values."""
        roots = sorted(self.roots.items(), key=lambda kv: len(str(kv[1])), reverse=True)
        roots += [("output", self.output), ("packaged_statistics", self.data),
                  ("statistics_code", Path(__file__).resolve().parent),
                  ("python_executable", Path(sys.executable)),
                  ("historical_remote", Path("/root/autodl-tmp")),
                  ("historical_storage", Path("/root/autodl-fs"))]
        for file in self.output.rglob("*"):
            if not file.is_file() or file.suffix not in (".json", ".csv", ".md", ".txt"):
                continue
            text = file.read_text(encoding="utf-8-sig")
            for name, path in roots:
                for variant in (str(path).replace("\\", "\\\\"), str(path), path.as_posix()):
                    text = text.replace(variant, "@" + name)
            file.write_text(text, encoding="utf-8")
