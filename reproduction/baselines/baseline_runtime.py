"""Resource configuration and read-only import adapters for frozen baseline sources.

This module uses the standard library only. It does not import a model, initialize
CUDA, download anything, or modify an external checkout.
"""
from __future__ import annotations

import importlib.abc
import importlib.machinery
import json
import os
from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent
_CONFIG = None


def repository_root():
    return BASE_DIR.parents[1]


def configure(path):
    global _CONFIG
    path = Path(path).resolve()
    _CONFIG = json.loads(path.read_text(encoding="utf-8-sig"))
    _CONFIG["_base"] = str(path.parent)
    return _CONFIG


def configuration():
    global _CONFIG
    if _CONFIG is None:
        path = os.environ.get("SCALLOC_BASELINES_CONFIG")
        if path:
            configure(path)
        else:
            _CONFIG = {"_base": str(repository_root()), "sources": {}, "resources": {}}
    return _CONFIG


def _path(value):
    path = Path(os.path.expandvars(str(value))).expanduser()
    return path.resolve() if path.is_absolute() else (Path(configuration()["_base"]) / path).resolve()


def source_path(name):
    value = configuration().get("sources", {}).get(name)
    return _path(value) if value else repository_root() / "external" / name


def resource(name):
    defaults = {
        "dataset_root": "data/Thermal-Oblique/test/changsha",
        "reference_map": "data/maps/changsha/ref.tif",
        "dsm_map": "data/maps/changsha/dsm.tif",
        "vggt_weights": "weights/vggt/model.safetensors",
        "minima_weights": "weights/minima/minima_roma.pth",
        "dinov2_weights": "weights/dinov2/dinov2_vitl14_pretrain.pth",
        "roma_weights": "weights/roma/roma_outdoor.pth",
        "droid_weights": "weights/droid/droid.pth",
        "orb_vocabulary": "external/ORB_SLAM3/Vocabulary/ORBvoc.txt",
        "orb_vocabulary_archive": "external/ORB_SLAM3/Vocabulary/ORBvoc.txt.tar.gz",
        "orb_binary": "external/ORB_SLAM3/Examples/Monocular/mono_euroc",
        "native_cache": "outputs/native_cache",
    }
    value = configuration().get("resources", {}).get(name)
    return _path(value) if value else repository_root() / defaults[name]


def output_root():
    value = configuration().get("output_root")
    return _path(value) if value else repository_root() / "outputs" / "baselines"


def _inject_import(source):
    statement = "from baseline_runtime import resource, source_path, repository_root\n"
    future = "from __future__ import annotations\n"
    return source.replace(future, future + statement, 1) if future in source else statement + source


def adapt_external_source(component, relative, source):
    """Only resource locations change; source snapshots preserve algorithm code."""
    replacements = []
    if relative.endswith("MINIMA_match1.py"):
        replacements += [
            ("weights_root = './Matching_Models/MINIMA/weights'", "weights_root = str(resource('minima_weights').parent)"),
            ("args.ckpt = os.path.join(weights_root, 'minima_roma.pth')", "args.ckpt = str(resource('minima_weights'))"),
        ]
    if relative.endswith("load_model.py") and component in {"MINIMA", "SCC-Loc"}:
        replacements += [("matcher = roma_outdoor(device=device, weights=state_dict)",
                          "matcher = roma_outdoor(device=device, weights=state_dict, dinov2_weights=torch.load(resource('dinov2_weights'), map_location='cpu', weights_only=True))")]
    if component == "Orthotrack" and relative == "orthotrack/matchers/minima_matcher.py":
        replacements += [("workspace = Path(__file__).resolve().parents[4]", "workspace = repository_root()"),
                         ('minima_root = workspace / "Matching_Models" / "MINIMA"', 'minima_root = source_path("MINIMA")')]
    if component == "VGGT-SLAM" and relative == "main.py":
        replacements += [('VGGT_SOURCE = WORKSPACE_ROOT / "参考" / "ly" / "vggt-main"', 'VGGT_SOURCE = source_path("VGGT")')]
    if component == "AnyVisLoc" and relative == "avl_utils.py":
        replacements += [('minima_root = workspace_root / "Matching_Models" / "MINIMA"', 'minima_root = source_path("MINIMA")'),
                         ('weights_path = minima_root / "weights" / "minima_roma.pth"', 'weights_path = resource("minima_weights")')]
    if component == "AnyVisLoc" and relative == "Matching_Models/RoMa/demo/Roma_match.py":
        start = '    root_path = Path(__file__).resolve().parent.parent / "ckpt"'
        end = '    roma_model = roma_outdoor('
        if start in source and end in source:
            left, right = source.index(start), source.index(end)
            source = source[:left] + "    model_path = resource('roma_weights')\n    dinov2_path = resource('dinov2_weights')\n" + source[right:]
            source = _inject_import(source)
    for old, new in replacements:
        if old in source:
            source = source.replace(old, new)
            if "from baseline_runtime import resource" not in source:
                source = _inject_import(source)
    return source


class _ResourceLoader(importlib.machinery.SourceFileLoader):
    def __init__(self, name, path, component, relative):
        super().__init__(name, path)
        self.component, self.relative = component, relative

    def get_code(self, fullname):
        source = self.get_data(self.path).decode("utf-8-sig")
        return compile(adapt_external_source(self.component, self.relative, source), self.path, "exec")


class _ResourceFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or not spec.origin or not str(spec.origin).endswith(".py"):
            return None
        origin = Path(spec.origin).resolve()
        # Most specific checkout first, e.g. SCC-Loc's embedded MINIMA.
        sources = sorted(configuration().get("sources", {}), key=lambda key: len(str(source_path(key))), reverse=True)
        for component in sources:
            try:
                relative = origin.relative_to(source_path(component)).as_posix()
            except ValueError:
                continue
            spec.loader = _ResourceLoader(fullname, str(origin), component, relative)
            return spec
        return None


def install_resource_adapters():
    sys.dont_write_bytecode = True
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    if not any(isinstance(finder, _ResourceFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _ResourceFinder())

