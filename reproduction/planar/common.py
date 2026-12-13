import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import numpy as np

SOURCE_SHA256 = "480bb93acbd133c65a55a216ee3ace0d48ead1f162a3c2003fb9744147990ec9"


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(temp, path)


REPRO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPRO_ROOT))
from runtime.prepare_runtime import DEFAULT_CONFIG, FROZEN, REPO_ROOT, prepare, load_native


def load_base(root=None, source=None, config=DEFAULT_CONFIG, repo_root=None, require_vggt=True):
    paths = prepare(config, repo_root=repo_root, workspace=root, require_vggt=require_vggt)
    return load_native(paths, source=source)


def selected_sequences(base, args):
    names = sorted(p.name for p in base.DATASET_ROOT.iterdir()
                   if p.is_dir() and (p/"Thermal_info.csv").is_file())
    if args.sequences:
        wanted = args.sequences.split(",")
        if not set(wanted).issubset(names):
            raise ValueError("Unknown sequence")
        names = wanted
    if args.max_sequences:
        names = names[:args.max_sequences]
    return names


def errors_summary(errors, yaw_errors):
    e, y = np.asarray(errors), np.asarray(yaw_errors)
    return {"frames":len(e), "ME_m":float(np.mean(e)), "SD_m":float(np.std(e)),
            "MedE_m":float(np.median(e)), "P95_m":float(np.percentile(e,95)),
            "max_m":float(np.max(e)), "over100_pct":float(np.mean(e>100)*100),
            **{f"pos_acc_{t}_pct":float(np.mean(e<=t)*100) for t in [5,10,20]},
            **{f"yaw_acc_{t}_pct":float(np.mean(y<=t)*100) for t in [3,5,10]}}
