"""Revision E3/E4/E5: manifests, resumable runs, and numerical reports."""
import argparse
import ast
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import sys
import time
import traceback

from build import build, SOURCE_SHA256

HERE = Path(__file__).resolve().parent
REPRO_ROOT = HERE.parent
sys.path.insert(0, str(REPRO_ROOT))
from runtime.prepare_runtime import (DEFAULT_CONFIG, FROZEN, REPO_ROOT, prepare, activate, configure_native)
DEFAULT_OUTPUT = REPO_ROOT / "outputs/reproduction/robustness"
DEFAULT_MANIFEST = REPRO_ROOT / "data/robustness/manifest_12.json"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def conditions():
    result = [{'id': 'R0'}]
    result += [{'id': f'E3_position_{v}m', 'initial_position_m': v} for v in (25, 50, 100)]
    result += [{'id': f'E3_yaw_{v}deg', 'initial_yaw_magnitude_deg': v} for v in (5, 10, 20)]
    result += [{'id': f'E3_height_{s}10pct', 'initial_height_fraction': v} for s, v in [('minus', -.1), ('plus', .1)]]
    result += [{'id': f'E4_pitch_{s}5deg', 'pitch_bias_deg': v} for s, v in [('minus', -5), ('plus', 5)]]
    result += [{'id': f'E4_height_{s}10pct', 'height_bias_fraction': v} for s, v in [('minus', -.1), ('plus', .1)]]
    result += [{'id': f'E4_joint_{s}', 'pitch_bias_deg': 5 * v, 'height_bias_fraction': .1 * v} for s, v in [('minus', -1), ('plus', 1)]]
    result += [{'id': f'E5_outage_{v}windows', 'outage_start_window': 2, 'outage_windows': v} for v in (1, 2, 4)]
    assert len(result) == 18 and len({r['id'] for r in result}) == 18
    return result


def make_manifest(args):
    rng = random.Random(args.seed)
    sites = {}
    if args.site_map:
        sites = {r['sequence']: r['site'] for r in read_csv(args.site_map)}
    groups = {}
    benchmark_sequences = []
    pattern = re.compile(r'^(Urban|Rural)_(Day|Night)_(Straight|Curve|Orbit)_H(\d+)_P(\d+)_S\d+$')
    for path in sorted(Path(args.dataset_root).iterdir()):
        match = pattern.match(path.name)
        if not path.is_dir() or not match:
            continue
        benchmark_sequences.append(path.name)
        images = sorted({p for pattern in ('*.JPG', '*.jpg', '*.png') for p in (path/'Thermal').glob(pattern)})
        count = len(images)
        windows = max(0, (count - 2) // 11 + 1)
        if windows < 9: continue
        rows = read_csv(path/'Thermal_info.csv')
        stems = {Path(r['filename']).stem for r in rows}
        if not all(p.stem in stems for p in images):
            raise ValueError(f'Image/telemetry mismatch: {path.name}')
        scene, light, motion, height, pitch = match.groups()
        item = {'sequence': path.name, 'scene': scene, 'lighting': light, 'motion': motion,
                'nominal_height': int(height), 'nominal_pitch': int(pitch),
                'site': sites.get(path.name, 'unknown'), 'frame_count': count, 'window_count': windows,
                'telemetry_sha256': sha(path/'Thermal_info.csv')}
        groups.setdefault((scene, light, motion), []).append(item)
    if len(benchmark_sequences) != 216:
        raise ValueError(f'Expected the complete 216-sequence benchmark, found {len(benchmark_sequences)}')
    selected = []
    for scene in ('Urban', 'Rural'):
        for light in ('Day', 'Night'):
            for motion in ('Straight', 'Curve', 'Orbit'):
                candidates = groups.get((scene, light, motion), [])
                if len(candidates) < 2:
                    raise ValueError(f'Insufficient metadata-eligible sequences: {scene}/{light}/{motion}')
                rng.shuffle(candidates)
                first = candidates[0]
                # Metadata-only preference for two different heights/pitches/sites.
                second = max(candidates[1:], key=lambda r: (int(r['nominal_height'] != first['nominal_height']) +
                    int(r['nominal_pitch'] != first['nominal_pitch']), int(r['site'] != first['site'])))
                selected.extend([first, second])
    bearings = [0, 90, 180, 270] * 6
    signs = [-1, 1] * 12
    rng.shuffle(bearings); rng.shuffle(signs)
    for row, angle, sign in zip(selected, bearings, signs):
        row.update(position_bearing_deg=angle, yaw_sign=sign)
    result = {'schema_version': 1, 'seed': args.seed, 'dataset_root': str(Path(args.dataset_root)),
              'selection': '2 per scene/lighting/motion, >=9 windows; metadata-only, fixed seed',
              'evaluation_protocol': 'author_confirmed_fixed_before_full_evaluation',
              'parameter_tuning_subset': 'none_author_confirmed',
              'selection_pool': 'full_216_trajectory_benchmark',
              'benchmark_sequence_count': len(benchmark_sequences),
              'geographical_independence': 'not_claimed',
              'subset_purpose': 'new_robustness_evaluation_only_not_parameter_tuning',
              'site_metadata_available': bool(sites),
              'sequences': selected, 'conditions': conditions(), 'task_count': len(selected)*18}
    save(args.output, result)
    print(json.dumps({'manifest': args.output, 'sequences': len(selected), 'tasks': result['task_count'],
                      'sites': sorted({r['site'] for r in selected})}, ensure_ascii=False))


def quantile(values, fraction):
    values = sorted(values)
    index = (len(values) - 1) * fraction
    lo, hi = math.floor(index), math.ceil(index)
    return values[lo] + (values[hi] - values[lo]) * (index - lo)


def summarize_task(directory, expected_frames):
    directory = Path(directory)
    rows = read_csv(directory/'trajectory_per_frame_comparison.csv')
    errors = [float(r['corrected_position_error_m']) for r in rows]
    yaw = [abs(float(r['corrected_yaw_error_deg'])) for r in rows]
    if len(rows) != expected_frames or not all(math.isfinite(v) for v in errors + yaw):
        raise ValueError(f'Output coverage/finite check failed: {len(rows)} vs {expected_frames}')
    windows = [json.loads(s) for s in (directory/'revision_windows.jsonl').read_text().splitlines()]
    online = [json.loads(s) for s in (directory/'revision_online.jsonl').read_text().splitlines()]
    first = sorted([r for r in online if r['first_output']], key=lambda r:r['frame_idx'])
    if len(first) != expected_frames: raise ValueError('Online first-output coverage mismatch')
    outage_windows = [r for r in windows if r['outage']]
    for row in outage_windows:
        if row['anchor_accepted'] or row['scale_before'] != row['scale_after']:
            raise ValueError('Outage failed to block map correction')
    restore_window = outage_windows[-1]['window_idx']+1 if outage_windows else 0
    recovery_rows = [r for r in first if r['window_idx'] >= restore_window]
    recovery = None
    for i in range(len(recovery_rows)-2):
        group = recovery_rows[i:i+3]
        if group[-1]['frame_idx']-group[0]['frame_idx'] == 2 and all(r['position_error_m'] < 20 for r in group):
            recovery = {'first_frame_idx': group[0]['frame_idx'],
                        'confirmed_frame_idx': group[-1]['frame_idx'],
                        'confirmed_available_sec': group[-1]['causal_replay_available_sec']}
            break
    restored = [r for r in windows if r['window_idx'] >= restore_window]
    correct_anchor = next((r for r in restored if r['anchor_accepted'] and r['center_error_m'] < 20), None)
    result = {'frames': len(rows), 'ME': statistics.mean(errors), 'SD': statistics.pstdev(errors),
              'MedE': statistics.median(errors), 'P95': quantile(errors, .95),
              'over100m_pct': 100*sum(v>100 for v in errors)/len(errors),
              'windows': len(windows), 'accepted_anchors': sum(r['anchor_accepted'] for r in windows),
              'online_first_output_ME': statistics.mean(r['position_error_m'] for r in first),
              'recovery': recovery, 'recovery_status': 'recovered' if recovery else 'not_recovered' if len(recovery_rows)>=3 else 'insufficient_observation',
              'first_correct_accepted_anchor_window': None if correct_anchor is None else correct_anchor['window_idx'],
              'outage_window_count': len(outage_windows)}
    if outage_windows:
        outage_rows = [r for r in first if r['outage']]
        result.update(outage_end_error_m=outage_rows[-1]['position_error_m'],
                      outage_peak_error_m=max(r['position_error_m'] for r in outage_rows),
                      outage_capture_duration_sec=outage_windows[-1]['capture_end_sec']-outage_windows[0]['capture_start_sec'])
    restoration_time = restored[0]['capture_start_sec'] if restored else None
    result['recovery_origin_capture_sec'] = restoration_time
    result['recovery_confirmed_delay_sec'] = (recovery['confirmed_available_sec']-restoration_time
                                             if recovery is not None and restoration_time is not None else None)
    result['correct_anchor_delay_sec'] = (correct_anchor['causal_replay_available_sec']-restoration_time
                                          if correct_anchor is not None and restoration_time is not None else None)
    for threshold in (5,10,20): result[f'PosAcc{threshold}'] = 100*sum(v<=threshold for v in errors)/len(errors)
    for threshold in (3,5,10): result[f'YawAcc{threshold}'] = 100*sum(v<=threshold for v in yaw)/len(yaw)
    save(directory/'revision_metrics.json', result)
    return result


def preflight(args):
    from revision_hooks import apply_initial_prior, apply_frame_bias, sequence_clock
    report = build(args.source, args.patched)
    prior = {'yaw': 170, 'rel_height': 100, 'abs_height': 150, 'pitch': -30}
    e,n,out = apply_initial_prior(10,20,prior,{'initial_position_m':50,'position_bearing_deg':90,
                                             'initial_yaw_deg':20,'initial_height_fraction':.1})
    assert abs(e-10)<1e-10 and n==70 and out['yaw']==-170 and abs(out['rel_height']-110)<1e-10
    assert prior['rel_height']==100
    assert apply_frame_bias(-30,100,150,{'pitch_bias_deg':5,'height_bias_fraction':.1}) == (-25,110.00000000000001,160.0)
    bad_clock = sequence_clock([{'filename':'f0','time':'23:43:50.910'}, {'filename':'f1','time':'23:43:50.905'}])
    good_clock = sequence_clock([{'filename':'f0','time':'23:43:50.910'}, {'filename':'f1','time':'23:43:51.905'}])
    assert bad_clock['source']=='sampled_1Hz_frame_index' and good_clock['source']=='time:time_of_day'
    mixed_clock = sequence_clock([{'filename':'f0','timestamp':1796780000}, {'filename':'f1','timestamp':1796780001000}])
    assert mixed_clock['source']=='sampled_1Hz_frame_index'
    text = Path(args.patched).read_text(encoding='utf-8')
    tree = ast.parse(text)
    pipeline = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run_pipeline')
    guard = next(n for n in ast.walk(pipeline) if isinstance(n,ast.If) and ast.unparse(n.test)=='not outage_active')
    match_names = {'estimate_multiframe_3d_utm_anchor','match_bev_anchor','match_bev_anchor_template'}
    guarded_calls = {id(n) for statement in guard.body for n in ast.walk(statement) if isinstance(n,ast.Call)}
    for call in ast.walk(pipeline):
        if isinstance(call,ast.Call) and isinstance(call.func,ast.Name) and call.func.id in match_names:
            assert id(call) in guarded_calls, call.func.id
    assert not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in match_names for statement in guard.orelse for n in ast.walk(statement))
    assert 'first_gt[' not in text[text.index('    record_start('):]
    assert len(conditions())==18
    print(json.dumps({'status':'passed_cpu_patch_preflight','source_sha256':report['source_sha256'],
                      'patched_sha256':report['patched_sha256'],'condition_count':18,
                      'gpu_pipeline_validation':'still required'}, indent=2))


def run(args):
    # Resolve paths before the compatibility runtime changes the working directory.
    for name in ('manifest', 'source', 'patched', 'output', 'config'):
        setattr(args, name, str(Path(getattr(args, name)).resolve()))
    runtime_paths = prepare(args.config, args.repo_root, args.runtime_dir)
    manifest = json.loads(Path(args.manifest).read_text(encoding='utf-8'))
    if len(manifest['sequences']) != 12 or len(manifest['conditions']) != 18:
        raise ValueError('Use the frozen 12-sequence / 18-condition publication manifest')
    report = build(args.source, args.patched)
    activate(runtime_paths)
    sys.path.insert(0, str(HERE))
    spec = importlib.util.spec_from_file_location('scalloc_revision', args.patched)
    module = importlib.util.module_from_spec(spec); sys.modules[spec.name]=module; spec.loader.exec_module(module)
    configure_native(module, runtime_paths)
    module.VGGT_MAX_WINDOWS = args.max_windows
    if module.USE_FINAL_GLOBAL_POSE_GRAPH:
        raise RuntimeError('Online recovery protocol requires the frozen baseline pose-graph setting to remain off')
    output = Path(args.output); output.mkdir(parents=True,exist_ok=True)
    selected_conditions = set(args.conditions.split(',')) if args.conditions else None
    selected_sequences = set(args.sequences.split(',')) if args.sequences else None
    if selected_conditions and selected_conditions - {r['id'] for r in manifest['conditions']}:
        raise ValueError('Unknown requested condition')
    if selected_sequences and selected_sequences - {r['sequence'] for r in manifest['sequences']}:
        raise ValueError('Unknown requested sequence')
    runtime = None; executed=0; failed=0; completed=0
    implementation = {p.name: sha(p) for p in (HERE/'build.py',HERE/'run.py',HERE/'revision_hooks.py')}
    for row in manifest['sequences']:
        name = row['sequence']
        if selected_sequences and name not in selected_sequences: continue
        telemetry = Path(os.environ['THERMAL_UAV_DATASET_ROOT'])/name/'Thermal_info.csv'
        if sha(telemetry) != row['telemetry_sha256']: raise ValueError(f'Telemetry changed: {name}')
        for condition in manifest['conditions']:
            if selected_conditions and condition['id'] not in selected_conditions: continue
            config = dict(condition, position_bearing_deg=row['position_bearing_deg'])
            config['initial_yaw_deg'] = condition.get('initial_yaw_magnitude_deg',0)*row['yaw_sign']
            identity = {'sequence':name,'config':config,'source_sha256':SOURCE_SHA256,
                        'patched_sha256':report['patched_sha256'],'implementation':implementation,
                        'manifest_sha256':sha(args.manifest),'max_windows':args.max_windows}
            task = output/condition['id']/name
            marker = task/'completed.json'
            if marker.exists():
                saved = json.loads(marker.read_text(encoding='utf-8'))
                if saved['identity'] != identity: raise RuntimeError(f'Resume identity mismatch: {task}')
                if any(sha(task/path)!=digest for path,digest in saved['output_sha256'].items()):
                    raise RuntimeError(f'Resume output checksum mismatch: {task}')
                completed += 1; continue
            if args.max_tasks and executed >= args.max_tasks: break
            task.mkdir(parents=True,exist_ok=True)
            save(task/'task_config.json',identity)
            started=time.time()
            try:
                if runtime is None: runtime=module.create_runtime_context(output)
                module.REVISION_CONFIG=config
                result=module.run_pipeline(name,runtime,task.parent)
                expected=row['frame_count']
                if args.max_windows:
                    expected=min(expected,(args.max_windows-1)*module.VGGT_WINDOW_STRIDE+module.VGGT_WINDOW_SIZE)
                metrics=summarize_task(task,expected)
                files=['trajectory_per_frame_comparison.csv','revision_metrics.json','revision_injection.json','revision_windows.jsonl','revision_online.jsonl','revision_clock.json']
                save(marker,{'identity':identity,'output_sha256':{f:sha(task/f) for f in files},
                             'elapsed_sec':time.time()-started,'partial_preflight':bool(args.max_windows),
                             'metrics':metrics})
                completed+=1
                print(json.dumps({'event':'completed','sequence':name,'condition':condition['id'],'ME':metrics['ME'],'PosAcc20':metrics['PosAcc20']},ensure_ascii=False),flush=True)
            except Exception as exc:
                failed+=1
                save(task/'failure.json',{'identity':identity,'error':str(exc),'traceback':traceback.format_exc()})
                print(traceback.format_exc(),flush=True)
                if not args.continue_on_error: raise
            finally:
                executed+=1
                save(output/'progress.json',{'completed_or_resumed':completed,'failed_this_run':failed,
                                             'executed_this_run':executed,'last_sequence':name,'last_condition':condition['id']})
        if args.max_tasks and executed>=args.max_tasks: break
    summarize_output(output)
    if failed: raise SystemExit(1)


def summarize_output(output):
    output=Path(output)
    rows=[]
    for path in sorted(output.glob('*/*/completed.json')):
        item=json.loads(path.read_text(encoding='utf-8'))
        rows.append({'sequence':item['identity']['sequence'],'condition':item['identity']['config']['id'],
                     'partial_preflight':item.get('partial_preflight',False),**item['metrics']})
    save(output/'revision_task_metrics.json',rows)
    if rows:
        flat=[{k:v for k,v in row.items() if not isinstance(v,(dict,list))} for row in rows]
        keys=sorted(set().union(*(r.keys() for r in flat)))
        with (output/'revision_task_metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=keys); writer.writeheader();writer.writerows(flat)
    print(json.dumps({'completed_tasks':len(rows),'summary':str(output/'revision_task_metrics.csv')}))


def main():
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest='action',required=True)
    def paths(p):
        p.add_argument('--source',default=str(FROZEN/'ScalLoc1.py'))
        p.add_argument('--patched',default=str(REPO_ROOT/'outputs/reproduction/runtime/ScalLoc_revision.py'))
    p=sub.add_parser('build');paths(p)
    p=sub.add_parser('preflight');paths(p)
    p=sub.add_parser('manifest')
    p.add_argument('--dataset-root',required=True);p.add_argument('--output',required=True)
    p.add_argument('--site-map');p.add_argument('--seed',type=int,default=20261209)
    p=sub.add_parser('run');paths(p)
    p.add_argument('--manifest',default=str(DEFAULT_MANIFEST));p.add_argument('--output',default=str(DEFAULT_OUTPUT/'robustness_full'))
    p.add_argument('--config',default=str(DEFAULT_CONFIG));p.add_argument('--repo-root');p.add_argument('--runtime-dir')
    p.add_argument('--conditions');p.add_argument('--sequences');p.add_argument('--max-tasks',type=int,default=0)
    p.add_argument('--max-windows',type=int,default=0);p.add_argument('--continue-on-error',action='store_true')
    p=sub.add_parser('summarize');p.add_argument('--output',required=True)
    args=parser.parse_args()
    if args.action=='build': print(json.dumps(build(args.source,args.patched),indent=2))
    elif args.action=='preflight':preflight(args)
    elif args.action=='manifest':raise SystemExit('The paper uses the bundled frozen manifest_12.json; automatic historical 24-sequence selection is disabled.')
    elif args.action=='run':run(args)
    else:summarize_output(args.output)


if __name__=='__main__': main()
