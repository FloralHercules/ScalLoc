"""Integration checks that modified and incomplete numerical bundles fail closed."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def run():
    here=Path(__file__).resolve().parent
    original=here.parent/"data/statistics"
    tests=[]
    with tempfile.TemporaryDirectory(prefix="scalloc-statistics-integrity-") as temporary:
        base=Path(temporary)
        for case in ("changed_bytes","duplicate_sequence_with_updated_hash"):
            data=base/case/"data";shutil.copytree(original,data)
            target=data/"core/dataset_manifest.csv"
            if case=="changed_bytes":
                target.write_bytes(target.read_bytes()+b"\n")
                expected="Changed data:"
            else:
                with target.open(encoding="utf-8",newline="") as file:rows=list(csv.DictReader(file))
                rows[1]=rows[0].copy()
                with target.open("w",encoding="utf-8",newline="") as file:
                    writer=csv.DictWriter(file,list(rows[0]));writer.writeheader();writer.writerows(rows)
                mp=data/"manifest.json";manifest=json.loads(mp.read_text(encoding="utf-8"))
                for record in manifest["files"]:
                    if record["path"]=="core/dataset_manifest.csv":
                        record["bytes"]=target.stat().st_size
                        record["packaged_sha256"]=hashlib.sha256(target.read_bytes()).hexdigest()
                mp.write_text(json.dumps(manifest),encoding="utf-8")
                expected="Duplicate ['sequence']"
            result=subprocess.run([sys.executable,"-X","utf8",str(here/"reproduce_tables.py"),"--data",str(data),"--output",str(base/case/"output")],capture_output=True,text=True,encoding="utf-8")
            if result.returncode==0 or expected not in result.stderr:
                raise RuntimeError(f"Integrity gate failed for {case}: {result.stderr}")
            tests.append({"test":case,"status":"passed","observed":"invalid input rejected"})
    print(json.dumps({"status":"passed","tests":tests},indent=2))


if __name__=="__main__":
    run()
