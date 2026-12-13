"""Validate compact archived records and regenerate numerical tables on CPU.

This is NOT inference or raw per-frame rescoring. Means, pooled SD, trajectory
bootstrap CIs, window counts and candidate-position errors can be recomputed
from the bundled sufficient statistics/diagnostics. Frame medians and quantiles
are retained as audited snapshots and are never estimated from trajectory means.
Use run_raw.py for independent rescoring of externally supplied predictions.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import numpy as np

METHODS = {"ScalLoc", "Direct-only", "BEV-only", "SCC-Loc", "OrthoLoC",
           "OrthoTrack", "DROID-SLAM", "ORB-SLAM3", "VGGT-SLAM",
           "DROID-SLAM-C", "VGGT-SLAM-C", "ORB-SLAM3-C"}
GROUPS = {"Urban-Day": 6910, "Urban-Night": 6799, "Rural-Day": 7121, "Rural-Night": 7282}


def require(condition, description):
    if not condition:
        raise ValueError(description)


def close(actual, expected, label, tolerance=1e-8):
    a, b = float(actual), float(expected)
    require(math.isfinite(a) and math.isfinite(b) and abs(a-b) <= tolerance,
            f"{label}: {a!r} != {b!r}, tolerance={tolerance}")


def boolean(value):
    require(str(value).lower() in {"true", "false", "0", "1"}, f"Invalid boolean {value}")
    return str(value).lower() in {"true", "1"}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def unique(rows, fields):
    keys = [tuple(row[f] for f in fields) for row in rows]
    require(len(keys) == len(set(keys)), f"Duplicate {fields}")


def pooled(rows, expected, label):
    n = sum(int(r["expected_frames"]) for r in rows)
    close(n, expected["expected_frames"], label + " frames", 0)
    mean = math.fsum(float(r["ME_m"])*int(r["expected_frames"]) for r in rows)/n
    second = math.fsum((float(r["SD_m"])**2+float(r["ME_m"])**2)*int(r["expected_frames"]) for r in rows)/n
    close(mean, expected["ME_m"], label + " pooled ME")
    close(math.sqrt(max(0, second-mean*mean)), expected["SD_m"], label + " pooled population SD")
    for field in ("pos_acc5_pct", "pos_acc10_pct", "pos_acc20_pct", "yaw_acc3_pct", "yaw_acc5_pct", "yaw_acc10_pct"):
        counts = [float(r[field])*int(r["expected_frames"])/100 for r in rows]
        for count in counts:
            close(count, round(count), label + " integer threshold count", 1e-7)
        close(100*sum(round(count) for count in counts)/n, expected[field], label + " " + field)


def render(rows, title, mode):
    fields = list(rows[0])
    lines = ["# " + title, "", mode, "",
             "| " + " | ".join(fields) + " |", "| " + " | ".join("---" for _ in fields) + " |"]
    def fmt(value):
        try:
            num = float(value)
            if math.isfinite(num) and not num.is_integer():
                return f"{num:.6f}"
        except (TypeError, ValueError):
            pass
        return str(value).replace("|", "/").replace("\n", " ")
    lines += ["| " + " | ".join(fmt(row[f]) for f in fields) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent.parent/"data/statistics")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data, output = args.data.resolve(), args.output.resolve()
    require(not output.is_relative_to(data), "Output cannot overwrite packaged input data")
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((data/"manifest.json").read_text(encoding="utf-8"))
    require(len({r["path"] for r in manifest["files"]}) == len(manifest["files"]), "Duplicate manifest paths")
    for record in manifest["files"]:
        file = (data / record["path"]).resolve()
        require(file.is_relative_to(data), "Manifest path escapes data directory")
        require(hashlib.sha256(file.read_bytes()).hexdigest() == record["packaged_sha256"], f"Changed data: {record['path']}")
        require(file.stat().st_size == record["bytes"], f"Wrong byte count: {record['path']}")
    read = lambda name: read_csv(data/name)
    dataset = read("core/dataset_manifest.csv")
    unique(dataset, ["sequence"])
    require(len(dataset) == 216 and sum(int(r["frames"]) for r in dataset) == 28112, "Dataset coverage")
    frame_counts = {r["sequence"]: int(r["frames"]) for r in dataset}
    require(Counter(r["motion"] for r in dataset) == {"Straight":72,"Curve":72,"Orbit":72}, "Motion balance")
    for group,n in GROUPS.items():
        subset = [r for r in dataset if r["scene"]+"-"+r["lighting"] == group]
        require(len(subset) == 54 and sum(int(r["frames"]) for r in subset)==n, "Scene/lighting coverage")
    overall = read("core/all_methods_summary.csv")
    trajectories = read("core/per_trajectory_metrics.csv")
    scenes = read("core/scene_lighting_metrics.csv")
    motions = read("core/motion_metrics.csv")
    unique(overall,["method"]); unique(trajectories,["method","sequence"])
    unique(scenes,["method","group"]); unique(motions,["method","group"])
    require({r["method"] for r in overall} == METHODS and len(trajectories) == 12*216, "Method/trajectory coverage")
    require(len(scenes)==48 and len(motions)==36, "Grouped table coverage")
    sequences = sorted(frame_counts)
    draws = np.random.default_rng(20261209).integers(0,216,size=(2000,216))
    macros = {}; regenerated_ci = []
    for summary in overall:
        method = summary["method"]
        subset = [r for r in trajectories if r["method"] == method]
        mapped = {r["sequence"]:r for r in subset}
        require(set(mapped)==set(sequences), method+" sequence coverage")
        for sequence,row in mapped.items():
            for field in ("expected_frames","position_frames","yaw_frames"):
                close(row[field],frame_counts[sequence],method+" "+field,0)
            close(row["missing_position"],0,method+" missing positions",0)
            close(row["missing_yaw"],0,method+" missing headings",0)
        pooled(subset, summary, method)
        macro = macros[method] = np.array([float(mapped[s]["ME_m"]) for s in sequences])
        boots = macro[draws].mean(axis=1)
        low,high = np.quantile(boots,[.025,.975])
        close(macro.mean(),summary["trajectory_equal_ME_m"],method+" equal ME")
        close(low,summary["trajectory_ME_CI95_low_m"],method+" CI low")
        close(high,summary["trajectory_ME_CI95_high_m"],method+" CI high")
        regenerated_ci.append({"method":method,"trajectories":216,"equal_ME_m":macro.mean(),"CI95_low_m":low,"CI95_high_m":high})
        for grouped in [r for r in scenes+motions if r["method"]==method]:
            selected=[r for r in subset if r["motion"]==grouped["group"] or r["scene"]+"-"+r["lighting"]==grouped["group"]]
            pooled(selected,grouped,method+"/"+grouped["group"])
    pairs=read("core/paired_bootstrap_95ci.csv"); unique(pairs,["comparator"])
    require({r["comparator"] for r in pairs}==METHODS-{"ScalLoc"}, "Paired method coverage")
    for row in pairs:
        delta=macros["ScalLoc"]-macros[row["comparator"]]
        low,high=np.quantile(delta[draws].mean(axis=1),[.025,.975])
        close(delta.mean(),row["difference_ScalLoc_minus_comparator_m"],"Paired mean")
        close(low,row["CI95_low_m"],"Paired CI low");close(high,row["CI95_high_m"],"Paired CI high")

    five=read("five/overall_metrics.csv");five_groups=read("five/group_metrics.csv")
    unique(five,["method"]);unique(five_groups,["method","group"])
    require({r["method"] for r in five}=={"ScalLoc","Planar-H","OrthoTrack","DROID-SLAM","DROID-SLAM-C"} and len(five_groups)==20,"Five-method coverage")
    for row in five:
        pooled([r for r in five_groups if r["method"]==row["method"]],row,"Five "+row["method"])
    exported=read("trajectories/trajectory_metrics.csv"); unique(exported,["method","sequence"])
    require(len(exported)==1080,"Five-method trajectory export")
    for row in five:
        subset=[r for r in exported if r["method"]==row["method"]]
        require({r["sequence"] for r in subset}==set(sequences),"Five-method names")
        close(math.fsum(float(r["mean_position_error_m"])*int(r["frame_count"]) for r in subset)/28112,row["ME_m"],"Five-method export ME")

    windows=read("core/runtime_per_window.csv");sequence_runtime=read("core/runtime_per_sequence.csv")
    unique(windows,["sequence","window_idx"]);unique(sequence_runtime,["sequence"])
    require(len(windows)==2618 and len(sequence_runtime)==216,"Timing coverage")
    for row in read("core/runtime_summary.csv"):
        group=row["group"]
        ws=[r for r in windows if group=="All" or r["motion"]==group]
        ss=[r for r in sequence_runtime if group=="All" or r["motion"]==group]
        p=np.array([float(r["processing_s"]) for r in ws])
        close(len(ws),row["windows"],"Timing windows",0)
        close(p.mean(),row["processing_mean_s"],"Timing mean")
        close(np.quantile(p,.95),row["processing_P95_s"],"Timing P95")
        close(np.mean([float(r["first_window_collection_s"]) for r in ss]),row["first_collection_mean_s"],"Collection mean")
        close(np.mean([float(r["hypothetical_first_window_publish_s"]) for r in ss]),row["hypothetical_first_publish_mean_s"],"Replay publish mean")
        close(p.sum()/sum(int(r["frames"]) for r in ss),row["window_processing_s_per_frame"],"Window throughput")

    candidates=read("branches/candidate_data.csv");unique(candidates,["sequence","window_idx","branch"])
    require(len(candidates)==2682,"Candidate count")
    for r in candidates:
        error=math.hypot(float(r["candidate_e"])-float(r["gt_e"]),float(r["candidate_n"])-float(r["gt_n"]))
        close(error,r["candidate_error_m"],"Candidate position",1e-7)
        good=error<float(r["threshold_m"])
        require(good==boolean(r["position_good"]),"Strict candidate threshold")
        expected=("accepted" if boolean(r["branch_accepted"]) else "rejected")+("_good" if good else "_bad")
        require(r["category"]==expected,"Candidate category")
    for row in read("branches/counts.csv"):
        rs=[r for r in candidates if r["branch"]==row["branch"]]
        close(len(rs),row["n_candidates"],"Branch candidate count",0)
        for cat in ("accepted_good","accepted_bad","rejected_good","rejected_bad"):
            close(sum(r["category"]==cat for r in rs),row[cat],cat,0)

    events=read("failure/window_events.csv");unique(events,["corpus","condition","sequence","window_idx"])
    original=[r for r in events if r["corpus"]=="original216"]
    robust=[r for r in events if r["corpus"]!="original216"]
    require(len(original)==2618 and len(robust)==2790,"Window event coverage")
    require(len({r["sequence"] for r in original})==216,"Original event sequences")
    require(len({r["sequence"] for r in robust})==12 and len({r["condition"] for r in robust})==18,"Robust subset coverage")
    for r in events:
        require(boolean(r["eligible"]) != boolean(r["forced_outage"]),"Outage denominator")
        require(int(boolean(r["accepted"]))+int(boolean(r["natural_rejected"]))==int(boolean(r["eligible"])),"Decision partition")
    for row in read("failure/robust_condition_summary.csv"):
        rs=[r for r in robust if r["condition"]==row["group"]]
        close(len(rs),row["windows"],"Robust event window count",0)
        for key in ("accepted","forced_outage","eligible","natural_rejected","rescue_triggered","relocalization_flag","relocalization_final_accepted","guided_executed","guided_candidate_accepted"):
            close(sum(boolean(r[key]) for r in rs),row[key],"Robust "+key,0)
    parameters=read("parameters/ws_kf_overall_metrics.csv");pm=read("parameters/ws_kf_motion_metrics.csv")
    unique(parameters,["window_size","keyframes"]);unique(pm,["window_size","keyframes","motion"])
    require({(int(r["window_size"]),int(r["keyframes"])) for r in parameters}=={(w,k) for w in (8,12,16) for k in (1,3,5)},"Parameter matrix")
    for row in parameters:
        rs=[r for r in pm if r["window_size"]==row["window_size"] and r["keyframes"]==row["keyframes"]]
        require(len(rs)==3 and sum(int(r["frames"]) for r in rs)==28112,"Parameter motion denominators")
        close(math.fsum(float(r["position_me"])*int(r["frames"]) for r in rs)/28112,row["position_me"],"Parameter pooled ME")
        close(float(row["runtime_sec"])/28112,row["time_per_frame"],"Parameter timing")

    tables={
        "main_12_methods":"core/all_methods_summary.csv",
        "scene_lighting_12_methods":"core/scene_lighting_metrics.csv",
        "motion_12_methods":"core/motion_metrics.csv",
        "paired_trajectory_bootstrap":"core/paired_bootstrap_95ci.csv",
        "five_methods_overall":"five/overall_metrics.csv",
        "five_methods_scene_lighting":"five/group_metrics.csv",
        "latency_replay":"core/runtime_summary.csv",
        "anchor_branch_counts":"branches/counts.csv",
        "failure_original":"failure/original_group_summary.csv",
        "failure_robust_conditions":"failure/robust_condition_summary.csv",
        "failure_paired_conditions":"failure/paired_condition_summary.csv",
        "window_keyframe_parameters":"parameters/ws_kf_overall_metrics.csv",
        "yaw_stability":"yaw/yaw_stability_metrics.csv",
    }
    snapshot="Archived full-precision values with compact-record consistency checks. Frame medians/quantiles remain audited snapshots; no raw per-frame rescoring is claimed."
    for name,source in tables.items():
        rows=read(source)
        shutil.copyfile(data/source,output/(name+".csv"))
        (output/(name+".md")).write_text(render(rows,name,snapshot),encoding="utf-8")
    table2=json.loads((data/"vggt/table2_recomputed_audit.json").read_text(encoding="utf-8"))
    table3=json.loads((data/"vggt/table3_recomputed.json").read_text(encoding="utf-8"))
    require(table2["coverage"]["expected_frames"]==28112 and table3["counts"]["sequences"]==216,"VGGT audit coverage")
    pure=read("vggt/table3_sequence_audit.csv");unique(pure,["dataset"])
    require({r["dataset"] for r in pure}==set(sequences),"VGGT-only sequence coverage")
    close(sum(int(r["frame_count"]) for r in pure),28112,"VGGT-only frames",0)
    close(math.fsum(float(r["ME_m"])*int(r["frame_count"]) for r in pure)/28112,table3["aggregate"]["pure_vggt"]["ME_m"],"VGGT-only mean")
    base=table2["recomputed_from_coordinates"]
    vggt_rows=[{"configuration":"VGGT-SLAM (Table 2)","frames":base["count"],"ME_m":base["ME_m"],"SD_m":base["SD_ddof0_m"],"MedE_m":base["MedE_m"],"Pos20_pct":base["position_percent_le"]["20"],"Yaw5_pct":base["yaw_percent_abs_le"]["5"]}]
    for label,metric in table3["aggregate"].items():
        vggt_rows.append({"configuration":label+" (Table 3)","frames":metric["frame_count"],"ME_m":metric["ME_m"],"SD_m":metric["SD_population_ddof0_m"],"MedE_m":metric["MedE_m"],"Pos20_pct":metric["PosAcc_20m_percent"],"Yaw5_pct":metric["YawAcc_5deg_percent"]})
    with (output/"vggt_table2_table3.csv").open("w",encoding="utf-8",newline="") as file:
        writer=csv.DictWriter(file,list(vggt_rows[0]));writer.writeheader();writer.writerows(vggt_rows)
    (output/"vggt_table2_table3.md").write_text(render(vggt_rows,"VGGT configurations",snapshot+" The counterfactual replay entry transfers saved corrections and is not a rerun single-factor ablation."),encoding="utf-8")
    tables["vggt_table2_table3"]="vggt/table2_recomputed_audit.json + vggt/table3_recomputed.json"
    (output/"trajectory_ci_recomputed.md").write_text(render(regenerated_ci,"Trajectory bootstrap recomputed","Recomputed from 216 trajectory ME records per method; 2,000 shared draws, seed 20261209."),encoding="utf-8")
    receipt={"status":"passed","input_level":"compact archived numerical records, not raw per-frame predictions",
             "data_files_sha256_verified":len(manifest["files"]),"methods":12,"trajectories_per_method":216,"frames_per_method":28112,
             "bootstrap_repetitions":2000,"seed":20261209,"window_events":len(events),"branch_candidates":len(candidates),
             "recomputed":["pooled means/SD and threshold counts","trajectory equal ME and paired bootstrap CIs","window timing summaries","candidate horizontal errors and branch counts","event counts and outage denominators","parameter-group weighted means"],
             "snapshot_only":["frame medians and frame P90/P95","yaw stability snapshot","raw coordinate-reference agreement; use run_raw.py"],
             "inference_run":False,"original_prediction_files_read":False,"tables":tables,
             "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             "data_manifest_sha256":hashlib.sha256((data/"manifest.json").read_bytes()).hexdigest()}
    (output/"validation.json").write_text(json.dumps(receipt,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps({"status":"passed","tables":len(tables),"verified_files":len(manifest["files"])}))


if __name__=="__main__":
    main()
