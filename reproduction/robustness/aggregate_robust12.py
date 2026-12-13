"""Standalone publication gate for the approved 12 x 18 robustness run.

Never changes E1/E2 results or inference code. Existing Full outputs are read
only to validate the complete reference and align selected frame IDs/GT.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
WORK = HERE
sys.path.insert(0, str(WORK))
import aggregate_new_results as core
import aggregate_diagnostics as diagnostics

GROUPS = ('E3', 'E4', 'E5', 'E3_recovery', 'S4_replay_latency')
TABLES = {key:key+'_results.md' for key in GROUPS}


def write_text_atomic(path, text):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(text, encoding='utf-8')
    temporary.replace(path)


def r0_equivalence(inputs, root, full_path, manifest, tolerance=1e-6):
    keys = ('corrected_easting','corrected_northing','corrected_yaw_deg',
            'corrected_position_error_m','corrected_yaw_error_deg')
    rows = []
    def decision(value):
        normalized = str(value).strip().lower()
        core.check(normalized in ('true','false','1','0'), 'Unrecognized anchor acceptance value')
        return normalized in ('true','1')
    for sequence in manifest['sequences']:
        name = sequence['sequence']
        reference = inputs.csv(full_path/name/core.CSV_NAME)
        current = inputs.csv(root/'robustness_full'/'R0'/name/core.CSV_NAME)
        core.check([row['frame'] for row in reference] == [row['frame'] for row in current], f'R0 frame identity mismatch: {name}')
        differences = {key:max(abs(core.finite(a[key],key)-core.finite(b[key],key))
                               for a,b in zip(reference,current)) for key in keys}
        reference_anchors = inputs.csv(full_path/name/'anchor_diagnostics.csv')
        current_anchors = inputs.csv(root/'robustness_full'/'R0'/name/'anchor_diagnostics.csv')
        a = [(int(row['window_idx']),row['center_frame'],decision(row['anchor_accepted'])) for row in reference_anchors]
        b = [(int(row['window_idx']),row['center_frame'],decision(row['anchor_accepted'])) for row in current_anchors]
        same = a == b and bool(a)
        rows.append({'sequence':name,'frames':len(current),'max_abs_differences':differences,
                     'reference_anchor_windows':len(a),'R0_anchor_windows':len(b),
                     'anchor_decisions_equal':same,
                     'ready':max(differences.values()) <= tolerance and same})
    return {'ready':all(row['ready'] for row in rows),'tolerance':tolerance,
            'sequences':rows,'maximum_difference':max(max(row['max_abs_differences'].values()) for row in rows)}


def aggregate(args):
    root, output = Path(args.results_root).resolve(), Path(args.output).resolve()
    manifest_path, full_path = Path(args.manifest).resolve(), Path(args.full_reference).resolve()
    output.mkdir(parents=True, exist_ok=True)
    inputs = core.Inputs()
    status = {'ready':False, 'results_root':str(root), 'manifest_path':str(manifest_path),
              'manifest_sha256':None, 'sample_size':None, 'approved_sample_size':12,
              'expected_tasks':216, 'validated_tasks':0, 'full_reference_path':str(full_path),
              'full_reference_gate':{'ready':False}, 'robustness_gate':{'ready':False},
              'R0_equivalence':{'ready':False,'tolerance':1e-6},
              'groups':{key:{'ready':False} for key in GROUPS}, 'csv_index':[], 'errors':[]}
    prepared, bundle = {}, {}
    try:
        manifest = inputs.json(manifest_path)
        status['manifest_sha256'] = inputs.digest(manifest_path)
        size = core.validate_robustness_manifest(manifest)
        status['sample_size'] = size
        core.check(size == 12, 'This standalone destination accepts only the approved 12-trajectory run')
        protocol = inputs.json(full_path/'protocol.json')
        core.check(protocol.get('method') == 'Full', 'Reference must be the original Full configuration, not a modified method')
        full, full_status = core.full_group(inputs, full_path.parent, full_path.name)
        status['full_reference_gate'] = full_status
        data, recoveries, robust_status = core.robustness_group(inputs, root, manifest_path, full)
        status['robustness_gate'] = robust_status
        status['validated_tasks'] = robust_status.get('tasks', 0) if robust_status['ready'] else 0
        core.check(full_status['ready'], 'Full reference must pass the original 216-trajectory / 28112-frame gate')
        core.check(robust_status['ready'], 'The approved 12 x 18 task set is incomplete or failed integrity checks')
        equivalence = r0_equivalence(inputs,root,full_path,manifest)
        status['R0_equivalence'] = equivalence
        core.save_json(output/'robust12_r0_equivalence.json',equivalence)
        core.check(equivalence['ready'], 'R0 differs from native Full beyond 1e-6 or anchor decisions differ; no tolerance relaxation is applied')
        # robustness_group already aligned each condition to R0 and the selected
        # reference frame IDs and GT values. No prediction values are substituted.
        published = {}
        for key, title in [('E3','E3：12 条轨迹的初始化误差测试'),
                           ('E4','E4：12 条轨迹的持续先验偏差测试'),
                           ('E5','E5：12 条轨迹的连续断锚与恢复')]:
            ids = ['R0']+[cid for cid in core.EXPECTED_CONDITIONS if cid.startswith(key+'_')]
            text, rows = core.result_table(title, [(cid,core.condition_label(cid),data[cid]) for cid in ids],
                                          data['R0'],args.bootstrap,args.seed,recoveries if key=='E5' else None)
            text += ('\n本结果来自作者批准的独立运行目录中的 12 条新增鲁棒性轨迹：城乡 × 昼夜 × 三种运动共 12 层，每层 1 条。'
                     '参数在原 216 条轨迹评估前已固定；这 12 条不是调参子集，也不声称地点隔离。\n')
            prepared[TABLES[key]] = text; published[key] = rows
        recovery_text,recovery_rows = diagnostics.e3_recovery(inputs,root,manifest)
        latency_text,latency_rows = diagnostics.replay_latency(inputs,root,manifest)
        prepared[TABLES['E3_recovery']] = recovery_text
        prepared[TABLES['S4_replay_latency']] = latency_text
        index = []
        for cid in core.EXPECTED_CONDITIONS:
            for sequence in manifest['sequences']:
                path = (root/'robustness_full'/cid/sequence['sequence']/core.CSV_NAME).resolve()
                index.append({'condition':cid,'sequence':sequence['sequence'],'path':str(path),
                              'sha256':inputs.digest(path),'n_frames':sequence['frame_count'],
                              'scene':sequence['scene'],'lighting':sequence['lighting'],'motion':sequence['motion']})
        bundle = {'sample_size':12,'expected_tasks':216,'bootstrap_repeats':args.bootstrap,'seed':args.seed,
                  'aggregation':'pooled original per-frame arrays; absolute wrapped yaw residual',
                  'published_groups':published,'robustness_recovery_audits':recoveries,
                  'diagnostics':{'E3_recovery':recovery_rows,'S4_replay_latency':latency_rows}}
        # Publish only after all five artifacts and provenance passed preparation.
        for filename,text in prepared.items():write_text_atomic(output/filename,text)
        core.save_json(output/'robust12_results_bundle.json',bundle)
        status.update(ready=True,csv_index=index)
        for key in GROUPS:status['groups'][key]={'ready':True,'table':TABLES[key]}
    except (OSError,ValueError,KeyError,TypeError,IndexError) as exc:
        status['errors'].append(str(exc))
        for filename in list(TABLES.values())+['robust12_results_bundle.json']:
            retired = core.retire_stale(output,filename)
            if retired:status.setdefault('retired_previous_artifacts',[]).append(retired)
    proof = {'results_root':str(root),'manifest_path':str(manifest_path),'manifest_sha256':status['manifest_sha256'],
             'full_reference_path':str(full_path),
             'files':sorted(inputs.files.values(),key=lambda row:row['path']),
             'code_sha256':{str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in
                            (Path(__file__).resolve(),WORK/'aggregate_new_results.py',WORK/'aggregate_diagnostics.py')}}
    core.save_json(output/'robust12_input_manifest.json',proof)
    core.save_json(output/'robust12_r0_equivalence.json',status['R0_equivalence'])
    core.save_json(output/'robust12_status.json',status)
    lines=['# 12 条鲁棒性实验汇总状态','',
           f'整体状态：{"校验通过，216 项完整任务" if status["ready"] else "尚未完成或完整性校验未通过；不发布正式表"}。','',
           '| 项目 | 状态 | 正式表 |','|---|---|---|']
    for key,row in status['groups'].items():lines.append(f'| {key} | {"通过" if row["ready"] else "不发布"} | {row.get("table","—")} |')
    lines += ['','原 E1/E2 结果未修改。错误与门槛证据见 robust12_status.json；逐文件 SHA256 见 robust12_input_manifest.json。']
    write_text_atomic(output/'robust12_status.md','\n'.join(lines)+'\n')
    print(json.dumps({'ready':status['ready'],'status_file':str(output/'robust12_status.json'),
                      'validated_tasks':status['validated_tasks']},ensure_ascii=False))
    return status


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-root',required=True)
    parser.add_argument('--manifest',required=True)
    parser.add_argument('--full-reference',required=True,help='Existing downloaded E2_reference_full directory')
    parser.add_argument('--output',default=str(HERE.parents[1]/'outputs/reproduction/robustness/results'))
    parser.add_argument('--bootstrap',type=int,default=2000)
    parser.add_argument('--seed',type=int,default=20261209)
    parser.add_argument('--require-all',action='store_true')
    args=parser.parse_args()
    if args.bootstrap<0:parser.error('--bootstrap must be nonnegative')
    status=aggregate(args)
    if args.require_all and not status['ready']:raise SystemExit(2)


if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
    if hasattr(sys.stderr,'reconfigure'):sys.stderr.reconfigure(encoding='utf-8')
    main()
