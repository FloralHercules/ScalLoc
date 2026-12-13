"""Publish complete E1--E5 result tables; never promote partial GPU output.

Pure standard library. Every accuracy/quantile is recomputed from per-frame
arrays. A completed marker alone is insufficient to pass an integrity gate.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time

EXPECTED_SEQUENCES = 216
EXPECTED_FRAMES = 28112
SOURCE_SHA = '480bb93acbd133c65a55a216ee3ace0d48ead1f162a3c2003fb9744147990ec9'
CSV_NAME = 'trajectory_per_frame_comparison.csv'
EXPECTED_CONDITIONS = (
    ['R0'] + [f'E3_position_{v}m' for v in (25, 50, 100)]
    + [f'E3_yaw_{v}deg' for v in (5, 10, 20)]
    + [f'E3_height_{s}10pct' for s in ('minus', 'plus')]
    + [f'E4_pitch_{s}5deg' for s in ('minus', 'plus')]
    + [f'E4_height_{s}10pct' for s in ('minus', 'plus')]
    + [f'E4_joint_{s}' for s in ('minus', 'plus')]
    + [f'E5_outage_{v}windows' for v in (1, 2, 4)]
)


class Inputs:
    def __init__(self):
        self.files = {}

    def read(self, path):
        path = Path(path).resolve()
        raw = path.read_bytes()
        info = {'path': str(path), 'size_bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}
        previous = self.files.get(str(path))
        if previous is not None and previous != info:
            raise ValueError(f'Input changed during aggregation: {path}')
        self.files[str(path)] = info
        return raw

    def json(self, path):
        return json.loads(self.read(path).decode('utf-8-sig'))

    def jsonl(self, path):
        return [json.loads(line) for line in self.read(path).decode('utf-8-sig').splitlines() if line.strip()]

    def csv(self, path):
        return list(csv.DictReader(io.StringIO(self.read(path).decode('utf-8-sig'))))

    def digest(self, path):
        return hashlib.sha256(self.read(path)).hexdigest()


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value, label):
    number = float(value)
    check(math.isfinite(number), f'Non-finite {label}')
    return number


def quantile(values, fraction):
    ordered = sorted(values)
    offset = (len(ordered) - 1) * fraction
    low, high = math.floor(offset), math.ceil(offset)
    return ordered[low] + (ordered[high] - ordered[low]) * (offset - low)


def read_sequence(inputs, folder, expected_frames=None):
    rows = inputs.csv(Path(folder) / CSV_NAME)
    check(bool(rows), f'Empty trajectory CSV: {folder}')
    names = [str(row['frame']) for row in rows]
    check(len(set(names)) == len(names), f'Duplicate frame identifiers: {folder}')
    if expected_frames is not None:
        check(len(rows) == int(expected_frames), f'Frame count {len(rows)} != {expected_frames}: {folder}')
    positions, yaws, reference = [], [], []
    for row in rows:
        error = finite(row['corrected_position_error_m'], 'position error')
        # Native ScalLoc stores signed wrapped residuals; Planar-H stores
        # absolute residuals. All accuracy metrics use circular absolute error.
        yaw_error = abs(finite(row['corrected_yaw_error_deg'], 'yaw error'))
        check(error >= 0 and 0 <= yaw_error <= 180 + 1e-6, f'Invalid error range: {folder}')
        x, y = finite(row['corrected_easting'], 'estimated easting'), finite(row['corrected_northing'], 'estimated northing')
        gt_x, gt_y = finite(row['gt_easting'], 'reference easting'), finite(row['gt_northing'], 'reference northing')
        gt_yaw = finite(row['gt_yaw_deg'], 'reference yaw')
        est_yaw = finite(row['corrected_yaw_deg'], 'estimated yaw')
        check(abs(math.hypot(x-gt_x, y-gt_y) - error) < 1e-5, f'Stored position error inconsistent: {folder}/{row["frame"]}')
        check(abs(abs((est_yaw-gt_yaw+180) % 360-180) - yaw_error) < 1e-5,
              f'Stored yaw error inconsistent: {folder}/{row["frame"]}')
        positions.append(error); yaws.append(yaw_error)
        reference.append((gt_x, gt_y, gt_yaw))
    return {'frames': names, 'position': positions, 'yaw': yaws, 'reference': reference}


def aligned(left, right):
    check(set(left) == set(right), 'Compared methods do not contain identical sequences')
    for name in left:
        a, b = left[name], right[name]
        check(a['frames'] == b['frames'], f'Compared frame identity/order mismatch: {name}')
        check(all(abs(x-y) < 1e-6 for aa, bb in zip(a['reference'], b['reference']) for x, y in zip(aa, bb)),
              f'Compared reference values differ: {name}')


def full_group(inputs, root, name):
    folder = root / name
    status = {'directory': str(folder), 'ready': False, 'expected_sequences': EXPECTED_SEQUENCES,
              'expected_frames': EXPECTED_FRAMES, 'completed_sequence_markers': len(list(folder.glob('*/revision_completed.json'))),
              'failure_files': [str(p.relative_to(root)) for p in sorted(folder.glob('*/revision_failed.json'))],
              'errors': [], 'warnings': []}
    data = {}
    try:
        protocol = inputs.json(folder/'protocol.json')
        check(protocol.get('source_sha256') == SOURCE_SHA, 'Unexpected frozen source SHA')
        names = protocol['sequences']
        check(len(names) == EXPECTED_SEQUENCES and len(set(names)) == EXPECTED_SEQUENCES, 'Protocol does not list 216 unique sequences')
        check(not protocol.get('max_frames', 0), 'Truncated pilot protocol')
        terminal = inputs.json(folder/'completed.json')
        check(terminal.get('expected') == EXPECTED_SEQUENCES and terminal.get('completed') == EXPECTED_SEQUENCES,
              'Batch terminal marker is not 216/216')
        check(not terminal.get('failures'), 'Batch terminal marker contains unresolved failures')
        actual = {p.parent.name for p in folder.glob('*/revision_completed.json')}
        check(actual == set(names), 'Sequence completion markers do not match the protocol')
        for sequence in names:
            marker = inputs.json(folder/sequence/'revision_completed.json')
            check(not marker.get('pilot_truncated', False), f'Truncated sequence: {sequence}')
            check(not marker.get('inference_exceptions', 0), f'Inference exception: {sequence}')
            expected = marker.get('expected_images', marker.get('frame_count'))
            check(expected is not None, f'No expected frame count in marker: {sequence}')
            data[sequence] = read_sequence(inputs, folder/sequence, expected)
            if marker.get('frames') is not None:
                check(marker['frames'] == len(data[sequence]['frames']), f'Marker/CSV count mismatch: {sequence}')
        total = sum(len(row['frames']) for row in data.values())
        check(total == EXPECTED_FRAMES, f'Total frame count {total} != {EXPECTED_FRAMES}')
        status.update(ready=True, sequences=len(data), frames=total)
        if status['failure_files']:
            status['warnings'].append('Historical failure files remain, but terminal marker is clean and all completed outputs passed validation')
    except (OSError, ValueError, KeyError, TypeError) as exc:
        status['errors'].append(str(exc))
        status['validated_sequences_before_failure'] = len(data)
        data = {}
    return data, status


def recovery(inputs, folder, expected_frames):
    windows = inputs.jsonl(folder/'revision_windows.jsonl')
    online = inputs.jsonl(folder/'revision_online.jsonl')
    check(bool(windows), 'Empty window audit')
    check([r['window_idx'] for r in windows] == list(range(len(windows))), 'Noncontiguous window audit')
    first = sorted((r for r in online if r['first_output']), key=lambda r: r['frame_idx'])
    check([r['frame_idx'] for r in first] == list(range(expected_frames)), 'Online first-output frames incomplete or duplicated')
    for row in first:
        finite(row['position_error_m'], 'online error')
        finite(row['causal_replay_available_sec'], 'online output time')
    outage = [r for r in windows if r['outage']]
    for row in outage:
        check(not row['anchor_accepted'], 'An anchor was accepted during a controlled outage')
        check(row['scale_before'] == row['scale_after'], 'Map scale changed during outage')
    clock = inputs.json(folder/'revision_clock.json')
    if not outage:
        return {'outage_windows': 0, 'outage_window_indices': [], 'clock_source': clock['source']}
    restore_idx = outage[-1]['window_idx'] + 1
    restored_windows = [r for r in windows if r['window_idx'] >= restore_idx]
    restored_frames = [r for r in first if r['window_idx'] >= restore_idx]
    recovered = None
    for i in range(len(restored_frames)-2):
        batch = restored_frames[i:i+3]
        if batch[-1]['frame_idx']-batch[0]['frame_idx'] == 2 and all(r['position_error_m'] < 20 for r in batch):
            recovered = batch[-1]
            break
    origin = restored_windows[0]['capture_start_sec'] if restored_windows else None
    correct_anchor = next((r for r in restored_windows if r['anchor_accepted'] and r['center_error_m'] < 20), None)
    outage_frames = [r for r in first if r['outage']]
    check(bool(outage_frames), 'Outage has no corresponding online frames')
    return {'outage_windows': len(outage), 'outage_window_indices': [r['window_idx'] for r in outage], 'clock_source': clock['source'],
            'status': 'recovered' if recovered else 'not_recovered' if len(restored_frames) >= 3 else 'insufficient_observation',
            'confirmed_delay_sec': recovered['causal_replay_available_sec']-origin if recovered and origin is not None else None,
            'correct_anchor_delay_sec': correct_anchor['causal_replay_available_sec']-origin if correct_anchor and origin is not None else None,
            'end_error_m': outage_frames[-1]['position_error_m'],
            'peak_error_m': max(row['position_error_m'] for row in outage_frames),
            'duration_sec': outage[-1]['capture_end_sec']-outage[0]['capture_start_sec']}


def validate_robustness_manifest(manifest):
    """Only the author-approved 12/24 stratified designs are admissible."""
    seqs, conds = manifest['sequences'], manifest['conditions']
    size = len(seqs)
    check(size in (12, 24), 'Only approved 12- or 24-trajectory robustness designs are supported')
    declared = manifest.get('approved_robustness_sample_size')
    if declared is None:
        check(size == 24, 'The 12-trajectory design requires approved_robustness_sample_size=12')
    else:
        check(type(declared) is int and declared == size, 'Approved sample-size field disagrees with the sequence manifest')
    check(len({row['sequence'] for row in seqs}) == size, 'Duplicate robustness sequence identifiers')
    strata = {(scene, light, motion): 0
              for scene in ('Urban', 'Rural') for light in ('Day', 'Night')
              for motion in ('Straight', 'Curve', 'Orbit')}
    for row in seqs:
        stratum = (row['scene'], row['lighting'], row['motion'])
        check(stratum in strata, f'Invalid robustness stratum: {stratum}')
        check(row['sequence'].startswith('_'.join(stratum)+'_'), 'Sequence name and stratum metadata disagree')
        check(type(row['frame_count']) is int and row['frame_count'] > 0, 'Invalid manifest frame count')
        expected_windows = max(0, (row['frame_count']-2)//11+1)
        check(row['window_count'] == expected_windows and expected_windows >= 9, 'Sequence violates the predeclared window-length rule')
        check(row['yaw_sign'] in (-1, 1) and row['position_bearing_deg'] in (0, 90, 180, 270), 'Invalid perturbation direction metadata')
        strata[stratum] += 1
    check(all(count == size//12 for count in strata.values()),
          f'Each of the 12 scene/lighting/motion strata must contain exactly {size//12} sequence(s)')
    check(len(conds) == 18 and {row['id'] for row in conds} == set(EXPECTED_CONDITIONS), 'Manifest does not have the exact 18 approved conditions')
    check(manifest.get('task_count') == size*18, 'Manifest task_count disagrees with the approved design')
    check(manifest.get('evaluation_protocol') == 'author_confirmed_fixed_before_full_evaluation', 'Manifest does not reflect the author-confirmed evaluation protocol')
    return size


def robustness_group(inputs, root, manifest_path, full_reference):
    folder = root/'robustness_full'
    status = {'directory': str(folder), 'ready': False, 'expected_tasks': None,
              'completed_task_markers': len(list(folder.glob('*/*/completed.json'))),
              'failure_files': [str(p.relative_to(root)) for p in sorted(folder.glob('*/*/failure.json'))],
              'errors': [], 'warnings': []}
    data, recoveries = {}, {}
    try:
        manifest = inputs.json(manifest_path)
        manifest_sha = inputs.digest(manifest_path)
        size = validate_robustness_manifest(manifest)
        seqs = manifest['sequences']
        by_id = {row['id']:row for row in manifest['conditions']}
        conds = [by_id[cid] for cid in EXPECTED_CONDITIONS]
        status.update(expected_tasks=18*size, expected_sequences=size)
        expected_pairs = {(c['id'], r['sequence']) for c in conds for r in seqs}
        actual_pairs = {(p.parent.parent.name, p.parent.name) for p in folder.glob('*/*/completed.json')}
        check(actual_pairs == expected_pairs, f'Task completion set is not exactly {18*size}; missing={len(expected_pairs-actual_pairs)}, extra={len(actual_pairs-expected_pairs)}')
        identity_template = None
        for condition in conds:
            cid = condition['id']; data[cid] = {}; recoveries[cid] = {}
            for sequence in seqs:
                name = sequence['sequence']; task = folder/cid/name
                marker = inputs.json(task/'completed.json')
                check(not marker.get('partial_preflight', False), f'Partial preflight task: {cid}/{name}')
                identity = marker['identity']
                expected_config = dict(condition, position_bearing_deg=sequence['position_bearing_deg'])
                expected_config['initial_yaw_deg'] = condition.get('initial_yaw_magnitude_deg', 0)*sequence['yaw_sign']
                check(identity['sequence'] == name and identity['config'] == expected_config, f'Configuration mismatch: {cid}/{name}')
                check(identity.get('max_windows') == 0, f'Window-truncated task: {cid}/{name}')
                check(identity['source_sha256'] == SOURCE_SHA and identity['manifest_sha256'] == manifest_sha, f'Source/manifest hash mismatch: {cid}/{name}')
                shared_identity = {k:identity[k] for k in ('source_sha256', 'patched_sha256', 'implementation', 'manifest_sha256')}
                if identity_template is None: identity_template = shared_identity
                check(shared_identity == identity_template, f'Mixed implementation identities: {cid}/{name}')
                hashes = marker['output_sha256']
                required = {CSV_NAME, 'revision_metrics.json', 'revision_injection.json', 'revision_windows.jsonl', 'revision_online.jsonl', 'revision_clock.json'}
                check(required.issubset(hashes), f'Incomplete output checksums: {cid}/{name}')
                for relative, digest in hashes.items():
                    path = (task/relative).resolve()
                    check(path.is_relative_to(task.resolve()), 'Unsafe path in output checksum manifest')
                    check(inputs.digest(path) == digest, f'Output SHA mismatch: {cid}/{name}/{relative}')
                data[cid][name] = read_sequence(inputs, task, sequence['frame_count'])
                recoveries[cid][name] = recovery(inputs, task, sequence['frame_count'])
                check(recoveries[cid][name]['outage_windows'] == condition.get('outage_windows', 0), f'Actual outage duration differs: {cid}/{name}')
                outage_start = condition.get('outage_start_window', 2)
                check(recoveries[cid][name]['outage_window_indices'] == list(range(outage_start, outage_start+condition.get('outage_windows', 0))),
                      f'Actual outage onset differs: {cid}/{name}')
            aligned(data['R0'], data[cid])
        if full_reference:
            reference_subset = {row['sequence']: full_reference[row['sequence']] for row in seqs}
            aligned(reference_subset, data['R0'])
        status.update(ready=True, tasks=18*size, sequences=size,
                      frames_per_condition=sum(r['frame_count'] for r in seqs), implementation=identity_template)
        if status['failure_files']:
            status['warnings'].append('Historical failure files remain; every final completed task and output checksum passed validation')
    except (OSError, ValueError, KeyError, TypeError) as exc:
        status['errors'].append(str(exc)); data = {}; recoveries = {}
    return data, recoveries, status


def pooled(data):
    positions = [value for name in sorted(data) for value in data[name]['position']]
    yaws = [value for name in sorted(data) for value in data[name]['yaw']]
    check(bool(positions), 'No arrays to aggregate')
    return {'n_trajectories': len(data), 'n_frames': len(positions),
            'ME': statistics.mean(positions), 'MedE': statistics.median(positions), 'P95': quantile(positions, .95),
            'Acc20': 100*sum(v <= 20 for v in positions)/len(positions),
            'Yaw5': 100*sum(v <= 5 for v in yaws)/len(yaws)}


def paired_ci(reference, other, count, seed):
    if not count:
        return None
    aligned(reference, other)
    names = sorted(reference)
    deltas = [sum(other[n]['position'])-sum(reference[n]['position']) for n in names]
    sizes = [len(reference[n]['position']) for n in names]
    rng = random.Random(seed)
    draws = []
    for _ in range(count):
        picked = [rng.randrange(len(names)) for _ in names]
        draws.append(sum(deltas[i] for i in picked)/sum(sizes[i] for i in picked))
    return [quantile(draws, .025), quantile(draws, .975)]


def condition_label(cid):
    labels = {'R0': 'R0（零扰动）',
              'E3_height_minus10pct': '初始高度 −10%', 'E3_height_plus10pct': '初始高度 +10%',
              'E4_pitch_minus5deg': '持续 pitch −5°', 'E4_pitch_plus5deg': '持续 pitch +5°',
              'E4_height_minus10pct': '持续 height −10%', 'E4_height_plus10pct': '持续 height +10%',
              'E4_joint_minus': '持续联合 −5°／−10%', 'E4_joint_plus': '持续联合 +5°／+10%'}
    if cid in labels: return labels[cid]
    if cid.startswith('E3_position_'): return '初始位置偏移 '+cid.split('_')[-1].replace('m', ' m')
    if cid.startswith('E3_yaw_'): return '初始航向偏差 '+cid.split('_')[-1].replace('deg', '°')
    if cid.startswith('E5_outage_'): return '连续断锚 '+cid.split('_')[-1].replace('windows', ' 窗口')
    return cid


def number(value):
    return '—' if value is None else f'{value:.2f}'


def result_table(title, entries, reference, bootstrap, seed, recoveries=None):
    baseline = pooled(reference)
    headers = ['条件／方法', '轨迹数', '帧数', 'ME (m)', 'MedE (m)', 'P95 (m)', 'Acc20 (%)', 'Yaw5 (%)', 'ΔME (m)', 'ΔAcc20 (百分点)']
    if bootstrap: headers.append('ΔME 95% CI (m)')
    if recoveries is not None:
        headers += ['恢复率 (%)', '未恢复／观察不足', '恢复耗时中位数 (s)']
    body, rows = [], []
    for key, label, data in entries:
        stats = pooled(data)
        stats['delta_ME'] = stats['ME']-baseline['ME']
        stats['delta_Acc20'] = stats['Acc20']-baseline['Acc20']
        stats['delta_ME_CI95'] = paired_ci(reference, data, bootstrap, seed)
        cells = [label, str(stats['n_trajectories']), str(stats['n_frames'])] + [number(stats[k]) for k in ('ME','MedE','P95','Acc20','Yaw5','delta_ME','delta_Acc20')]
        if bootstrap: cells.append('['+', '.join(number(v) for v in stats['delta_ME_CI95'])+']')
        if recoveries is not None:
            audits = list(recoveries[key].values())
            if key == 'R0':
                cells += ['—', '—', '—']
            else:
                successful = [r for r in audits if r['status']=='recovered']
                unrec = sum(r['status']=='not_recovered' for r in audits)
                insufficient = sum(r['status']=='insufficient_observation' for r in audits)
                delays = [r['confirmed_delay_sec'] for r in successful]
                stats['recovery'] = {'recovered':len(successful), 'total':len(audits), 'rate_pct':100*len(successful)/len(audits),
                                     'not_recovered':unrec,'insufficient_observation':insufficient,
                                     'median_confirmed_delay_sec':statistics.median(delays) if delays else None,
                                     'clock_sources':sorted({r['clock_source'] for r in audits})}
                cells += [number(stats['recovery']['rate_pct']), f'{unrec}／{insufficient}', number(stats['recovery']['median_confirmed_delay_sec'])]
        body.append('| '+' | '.join(cells)+' |')
        rows.append({'id':key,'label':label,**stats})
    lines = [f'# {title}', '', '**状态：完整性与输入校验通过，可用于正式结果。**', '',
             '| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |', *body, '',
             'ME、MedE、P95、Acc20 和 Yaw5 均从该行全部逐帧误差合并计算，未使用轨迹宏均值替代。差值为该行减参考行；误差下降为负，准确率提高为正。']
    if bootstrap:
        lines += ['', f'ΔME 区间使用 {bootstrap:,} 次整轨迹配对 bootstrap（种子 {seed}），每次仍按抽到的全部帧计算池化差值。这是给定现有采集地点的轨迹层面不确定性，不是地理独立泛化区间。']
    if recoveries is not None:
        lines += ['', f'恢复率分母包含全部 {len(reference)} 条轨迹，包括参考条件下已有失败的轨迹。恢复定义为地图校正重新启用后首次连续 3 个首次输出帧的位置误差小于 20 m；耗时截止于第三帧结果可用，仅对已恢复样本计算中位数。未恢复与观察不足分别保留。',
                  '', '恢复时间来自带实测窗口计算耗时的串行输出重放模拟，不代表实测机载实时延迟。整条序列时间戳不合格时统一使用明确标注的标称 1 Hz 时间轴；不使用后验修改的旧帧提前确认恢复。']
    return '\n'.join(lines)+'\n', rows


def retire_stale(output, filename):
    path = output/filename
    if not path.exists(): return None
    archived = output/'stale'/f'{time.time_ns()}_{filename}'
    archived.parent.mkdir(parents=True, exist_ok=True)
    path.replace(archived)
    return str(archived)


def aggregate(args):
    root, output = Path(args.results_root).resolve(), Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    inputs = Inputs()
    all_data, status = {}, {}
    for name in ('E1_planar_full','E2_reference_full','E2_flat_full'):
        all_data[name], status[name] = full_group(inputs, root, name)
    robust, recoveries, status['robustness_full'] = robustness_group(inputs, root, Path(args.manifest).resolve(), all_data['E2_reference_full'])
    published, group_status = {}, {}
    for group, other_name, title, label in [
        ('E1','E1_planar_full','E1：无 VGGT 的纯二维基线','Planar-H'),
        ('E2','E2_flat_full','E2：锚定几何配对消融','Full-flat-anchor')]:
        ready = status[other_name]['ready'] and status['E2_reference_full']['ready']
        reason = []
        if ready:
            try: aligned(all_data['E2_reference_full'],all_data[other_name])
            except ValueError as exc: ready=False;reason.append(str(exc))
        filename = f'{group}_results.md'
        group_status[group] = {'ready':ready,'requires':[other_name,'E2_reference_full'],'errors':reason}
        if ready:
            text, rows = result_table(title,[('Full','Full（参考）',all_data['E2_reference_full']),
                                             (label,label,all_data[other_name])],all_data['E2_reference_full'],args.bootstrap,args.seed)
            (output/filename).write_text(text,encoding='utf-8');published[group]=rows
        else: group_status[group]['retired_previous_table']=retire_stale(output,filename)
    for group, title in [('E3','E3：初始化位置、航向与高度误差'),('E4','E4：持续先验偏差'),('E5','E5：连续断锚与恢复')]:
        ready=status['robustness_full']['ready']
        group_status[group]={'ready':ready,'requires':[f'robustness_full:{status["robustness_full"].get("expected_tasks") or "approved_manifest"}_complete_tasks']}
        filename=f'{group}_results.md'
        if ready:
            ids=['R0']+[key for key in EXPECTED_CONDITIONS if key.startswith(group+'_')]
            text, rows=result_table(title,[(key,condition_label(key),robust[key]) for key in ids],robust['R0'],args.bootstrap,args.seed,
                                    recoveries if group=='E5' else None)
            text+=f'\n作者确认算法参数在全部 216 条轨迹评估前固定，没有调参子集；本表的 {len(robust["R0"])} 条只是新增鲁棒性测试子集，不声称地点隔离。\n'
            (output/filename).write_text(text,encoding='utf-8');published[group]=rows
        else: group_status[group]['retired_previous_table']=retire_stale(output,filename)
    save_json(output/'new_results_status.json',{'results_root':str(root),'groups':group_status,'sources':status})
    save_json(output/'new_results_bundle.json',{'published_groups':published,'robustness_recovery_audits':recoveries if status['robustness_full']['ready'] else {},
                                             'aggregation':'pooled raw per-frame errors','bootstrap_repeats':args.bootstrap,'seed':args.seed})
    save_json(output/'new_results_input_manifest.json',{'files':sorted(inputs.files.values(),key=lambda r:r['path']),
                                                     'script':str(Path(__file__).resolve()),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    lines=['# 新增实验汇总状态','','未满足完整性门槛的组不发布正式结果表；历史正式表若不再有效，会移入 `stale/`。','',
           '| 结果组 | 状态 | 正式表 |','|---|---|---|']
    for group, item in group_status.items():
        lines.append(f'| {group} | {"校验通过" if item["ready"] else "未完成或校验未通过"} | {group+"_results.md" if item["ready"] else "不发布"} |')
    lines += ['','详细缺项、失败文件及错误见 `new_results_status.json`；全部已读取输入的 SHA256 见 `new_results_input_manifest.json`。']
    (output/'new_results_status.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'published_groups':list(published),'status_file':str(output/'new_results_status.json')},ensure_ascii=False))
    return group_status


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-root',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--manifest',required=True)
    parser.add_argument('--bootstrap',type=int,default=0,help='Optional paired trajectory bootstrap count, e.g. 2000')
    parser.add_argument('--seed',type=int,default=20261209)
    parser.add_argument('--require-all',action='store_true',help='Return exit status 2 until all five formal tables are ready')
    args=parser.parse_args()
    if args.bootstrap < 0:parser.error('--bootstrap must be nonnegative')
    statuses=aggregate(args)
    if args.require_all and not all(item['ready'] for item in statuses.values()):raise SystemExit(2)


if __name__=='__main__':
    # The local receiver consumes UTF-8 JSON even under a Windows legacy locale.
    if hasattr(sys.stdout, 'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    if hasattr(sys.stderr, 'reconfigure'): sys.stderr.reconfigure(encoding='utf-8')
    main()
