import subprocess,json,time
from pathlib import Path
r=Path(__file__).parent
x=json.loads((r/"job_config.json").read_text());(r/"state.json").write_text(json.dumps({"status":"running","started_unix":time.time()}))
with (r/"run.log").open("w") as f:
 p=subprocess.Popen(x["cmd"],cwd=x["cwd"],stdout=f,stderr=subprocess.STDOUT);(r/"worker_pid.json").write_text(json.dumps({"pid":p.pid}));code=p.wait()
(r/"state.json").write_text(json.dumps({"status":"complete" if code==0 else "failed","exit_code":code,"finished_unix":time.time()}))
