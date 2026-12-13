"""Audit natural rejection, forced outage, rescue and guided-retry events.

Standard library only. Reads original archived outputs and the validated 12 x 18
robustness run. Writes only this independent analysis directory.
"""
from __future__ import annotations
from portable import CTX
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import sys
import traceback
WORK = CTX.root('revision')
SOURCE_SHA = '480bb93acbd133c65a55a216ee3ace0d48ead1f162a3c2003fb9744147990ec9'
CONDITIONS = ['R0'] + [f'E3_position_{v}m' for v in (25, 50, 100)] + [f'E3_yaw_{v}deg' for v in (5, 10, 20)] + [f'E3_height_{s}10pct' for s in ('minus', 'plus')] + [f'E4_pitch_{s}5deg' for s in ('minus', 'plus')] + [f'E4_height_{s}10pct' for s in ('minus', 'plus')] + [f'E4_joint_{s}' for s in ('minus', 'plus')] + [f'E5_outage_{v}windows' for v in (1, 2, 4)]
BOOL_COLUMNS = {'accepted': 'anchor_accepted', 'rescue_triggered': 'bev_rescue_triggered', 'relocalization_flag': 'bev_rescue_relocalized', 'guided_requested': 'bev_guided_ly_retry_requested', 'guided_executed': 'bev_guided_ly_retry_executed', 'guided_candidate_accepted': 'bev_guided_ly_retry_accepted', 'scale_observation_only': 'scale_observation_only'}
EVENTS = ['accepted', 'forced_outage', 'eligible', 'natural_rejected', 'rescue_triggered', 'relocalization_flag', 'relocalization_final_accepted', 'relocalization_final_rejected', 'guided_requested', 'guided_executed', 'guided_candidate_accepted', 'guided_final_accepted', 'guided_candidate_final_rejected', 'rescue_and_guided_executed', 'relocalization_and_guided_candidate', 'rescue_triggered_final_accepted', 'rescue_triggered_natural_rejected', 'accepted_final_center_over20', 'relocalization_final_center_over20', 'scale_observation_only', 'scale_only_updated']
SIX = {'trajectory_per_frame_comparison.csv', 'revision_metrics.json', 'revision_injection.json', 'revision_windows.jsonl', 'revision_online.jsonl', 'revision_clock.json'}
LABELS = {'R0': 'R0：无扰动', **{f'E3_position_{v}m': f'初始位置 {v} m' for v in (25, 50, 100)}, **{f'E3_yaw_{v}deg': f'初始航向幅度 {v}°' for v in (5, 10, 20)}, 'E3_height_minus10pct': '初始高度 −10%', 'E3_height_plus10pct': '初始高度 +10%', 'E4_pitch_minus5deg': '持续 pitch −5°', 'E4_pitch_plus5deg': '持续 pitch +5°', 'E4_height_minus10pct': '持续高度 −10%', 'E4_height_plus10pct': '持续高度 +10%', 'E4_joint_minus': '联合：pitch −5°、高度 −10%', 'E4_joint_plus': '联合：pitch +5°、高度 +10%', **{f'E5_outage_{v}windows': f'强制断锚 {v} 窗' for v in (1, 2, 4)}}

def check(condition, message):
    if not condition:
        raise ValueError(message)

def boolean(value, label):
    if type(value) is bool:
        return value
    if type(value) is str and value in ('True', 'False', 'true', 'false'):
        return value.lower() == 'true'
    raise ValueError(f'Invalid Boolean {label}: {value!r}')

def integer(value, label):
    if type(value) is int:
        return value
    if type(value) is str and value and value.isdigit():
        return int(value)
    raise ValueError(f'Invalid integer {label}: {value!r}')

def finite(value, label):
    number = float(value)
    check(math.isfinite(number), f'Nonfinite {label}')
    return number

def quantile(values, q):
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    low, high = (math.floor(pos), math.ceil(pos))
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)

class Inputs:

    def __init__(self):
        self.files = {}

    def raw(self, path):
        path = Path(path).resolve()
        raw = path.read_bytes()
        record = {'path': str(path), 'size_bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}
        check(str(path) not in self.files or self.files[str(path)] == record, f'Input changed: {path}')
        self.files[str(path)] = record
        return raw

    def json(self, path):
        return json.loads(self.raw(path).decode('utf-8-sig'))

    def jsonl(self, path):
        return [json.loads(line) for line in self.raw(path).decode('utf-8-sig').splitlines() if line.strip()]

    def csv(self, path):
        return list(csv.DictReader(io.StringIO(self.raw(path).decode('utf-8-sig'))))

    def digest(self, path):
        return hashlib.sha256(self.raw(path)).hexdigest()

    def stable(self):
        for name in list(self.files):
            self.raw(name)

def save_json(path, obj):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)

def save_csv(path, rows):
    check(bool(rows), f'Empty output table: {path}')
    temporary = path.with_name(path.name + '.tmp')
    fields = list(dict.fromkeys((k for row in rows for k in row)))
    with temporary.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)

def save_text(path, text):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(text, encoding='utf-8')
    temporary.replace(path)

def read_frames(inputs, folder, expected):
    rows = inputs.csv(folder / 'trajectory_per_frame_comparison.csv')
    check(len(rows) == expected, f'Frame count mismatch: {folder}')
    check(len({r['frame'] for r in rows}) == expected, f'Duplicate frames: {folder}')
    indexes = [integer(r['frame_index'], 'frame_index') for r in rows]
    check(indexes in (list(range(expected)), list(range(1, expected + 1))), f'Invalid frame-index convention: {folder}')
    errors = []
    yaw = []
    reference = []
    for row in rows:
        error = finite(row['corrected_position_error_m'], 'position error')
        ye = abs(finite(row['corrected_yaw_error_deg'], 'yaw error'))
        x, y = [finite(row[k], k) for k in ('corrected_easting', 'corrected_northing')]
        gx, gy, gyaw = [finite(row[k], k) for k in ('gt_easting', 'gt_northing', 'gt_yaw_deg')]
        eyaw = finite(row['corrected_yaw_deg'], 'estimated yaw')
        check(error >= 0 and ye <= 180 + 1e-06, f"Invalid errors: {folder}/{row['frame']}")
        check(abs(math.hypot(x - gx, y - gy) - error) < 1e-05, f"Position error inconsistency: {folder}/{row['frame']}")
        check(abs(abs((eyaw - gyaw + 180) % 360 - 180) - ye) < 1e-05, f"Yaw error inconsistency: {folder}/{row['frame']}")
        errors.append(error)
        yaw.append(ye)
        reference.append((gx, gy, gyaw))
    return {'names': [r['frame'] for r in rows], 'errors': errors, 'yaw': yaw, 'reference': reference, 'index_base': indexes[0]}

def aligned(left, right, label):
    check(left['names'] == right['names'], f'Frame identity/order mismatch: {label}')
    check(all((abs(a - b) < 1e-06 for x, y in zip(left['reference'], right['reference']) for a, b in zip(x, y))), f'GT mismatch: {label}')

def frame_metrics(frames):
    errors = [v for f in frames for v in f['errors']]
    yaw = [v for f in frames for v in f['yaw']]
    return {'frames': len(errors), 'ME_m': statistics.mean(errors), 'MedE_m': statistics.median(errors), 'P95_m': quantile(errors, 0.95), 'Yaw5_pct': 100 * sum((v <= 5 for v in yaw)) / len(yaw)}

def read_task(inputs, folder, metadata, corpus, condition, config=None):
    name = metadata['sequence']
    expected = integer(metadata.get('frames', metadata.get('frame_count')), 'frame_count')
    frames = read_frames(inputs, folder, expected)
    diagnostics = inputs.csv(folder / 'anchor_diagnostics.csv')
    summary = inputs.json(folder / 'window_anchor_summary.json')
    windows = summary['window_summaries']
    schedule = list(range(0, expected - 1, 11))
    check(summary['window_size'] == 12 and summary['window_stride'] == 11, 'Unexpected original window geometry')
    check(len(diagnostics) == len(windows) == len(schedule) == summary['window_count'], f'Window coverage mismatch: {folder}')
    check([integer(r['window_idx'], 'window_idx') for r in diagnostics] == list(range(len(schedule))), f'Invalid diagnostic window indices: {folder}')
    check([integer(w['window_idx'], 'window_idx') for w in windows] == list(range(len(schedule))), f'Invalid summary window indices: {folder}')
    revision = None
    if corpus == 'robust12':
        revision = inputs.jsonl(folder / 'revision_windows.jsonl')
        check([integer(w['window_idx'], 'revision window_idx') for w in revision] == list(range(len(schedule))), f'Invalid revision window indices: {folder}')
        check(len(revision) == len(diagnostics), f'Revision-window count mismatch: {folder}')
    records = []
    for i, (row, window, start) in enumerate(zip(diagnostics, windows, schedule)):
        end = min(start + 12, expected)
        center = integer(row['center_local_idx'], 'center_local_idx')
        check(integer(row['start_idx'], 'start_idx') == window['start_idx'] == start and integer(row['end_idx'], 'end_idx') == window['end_idx'] == end, f'Window bounds mismatch: {folder}/{i}')
        check(center == (end - start) // 2 and row['center_frame'] == frames['names'][start + center], f'Center frame mismatch: {folder}/{i}')
        check(window['frame_names'] == frames['names'][start:end], f'Window frame list mismatch: {folder}/{i}')
        flags = {key: boolean(row[column], column) for key, column in BOOL_COLUMNS.items()}
        check(flags['accepted'] == boolean(window['anchor_accepted'], 'summary anchor_accepted'), f'Final decision differs between logs: {folder}/{i}')
        rescue = window['anchor']['bev_rescue']
        if 'bev_guided_ly_retry' in window['anchor']:
            retry = window['anchor']['bev_guided_ly_retry']
        else:
            check(revision is not None and boolean(revision[i]['outage'], 'outage') and (window['anchor'].get('controlled_outage') is True), f'Missing retry block outside explicit controlled outage: {folder}/{i}')
            retry = dict(rescue['guided_ly_retry'], requested=False)
        for key, nested in [('rescue_triggered', rescue['triggered']), ('relocalization_flag', rescue['relocalized']), ('guided_requested', retry['requested']), ('guided_executed', retry['executed']), ('guided_candidate_accepted', retry['accepted'])]:
            check(flags[key] == boolean(nested, key), f'Event flag differs between logs: {folder}/{i}/{key}')
        check(flags['scale_observation_only'] == boolean(window['anchor']['scale_observation_only'], 'summary scale-only'), f'Scale-only flag differs between logs: {folder}/{i}')
        check(not flags['scale_observation_only'] or not flags['accepted'], f'Scale-only window accepted pose: {folder}/{i}')
        scale_before = finite(row['sequential_scale_multiplier_before'], 'scale multiplier before')
        scale_after = finite(row['sequential_scale_multiplier_after'], 'scale multiplier after')
        forced = False
        if revision is not None:
            rev = revision[i]
            check(rev['start_idx'] == start and rev['end_idx'] == end and (rev['center_frame_idx'] == start + center), f'Revision bounds/center mismatch: {folder}/{i}')
            check(flags['accepted'] == boolean(rev['anchor_accepted'], 'revision accepted'), f'Revision final decision mismatch: {folder}/{i}')
            forced = boolean(rev['outage'], 'outage')
            wanted = config.get('outage_start_window', 2) <= i < config.get('outage_start_window', 2) + config.get('outage_windows', 0)
            check(forced == wanted, f'Forced outage placement mismatch: {folder}/{i}')
            if forced:
                check(not any(flags.values()), f'Forced outage contains a map/rescue/retry action: {folder}/{i}')
                check(finite(rev['scale_before'], 'scale_before') == finite(rev['scale_after'], 'scale_after'), f'Forced outage modified scale: {folder}/{i}')
        check(not flags['relocalization_flag'] or flags['rescue_triggered'], f'Relocalization without trigger: {folder}/{i}')
        check(not flags['guided_executed'] or flags['guided_requested'], f'Retry executed without request: {folder}/{i}')
        check(not flags['guided_candidate_accepted'] or flags['guided_executed'], f'Accepted retry candidate without execution: {folder}/{i}')
        final_error = frames['errors'][start + center]
        record = {'corpus': corpus, 'condition': condition, 'sequence': name, 'scene': metadata['scene'], 'lighting': metadata['lighting'], 'motion': metadata['motion'], 'window_idx': i, 'start_idx': start, 'end_idx_exclusive': end, 'center_frame': row['center_frame'], 'center_frame_ordinal_zero_based': start + center, **flags, 'forced_outage': forced, 'eligible': not forced, 'natural_rejected': not forced and (not flags['accepted']), 'relocalization_final_accepted': flags['relocalization_flag'] and flags['accepted'], 'relocalization_final_rejected': flags['relocalization_flag'] and (not flags['accepted']), 'guided_final_accepted': flags['guided_candidate_accepted'] and flags['accepted'], 'guided_candidate_final_rejected': flags['guided_candidate_accepted'] and (not flags['accepted']), 'rescue_and_guided_executed': flags['rescue_triggered'] and flags['guided_executed'], 'relocalization_and_guided_candidate': flags['relocalization_flag'] and flags['guided_candidate_accepted'], 'rescue_triggered_final_accepted': flags['rescue_triggered'] and flags['accepted'], 'rescue_triggered_natural_rejected': flags['rescue_triggered'] and (not forced) and (not flags['accepted']), 'final_center_position_error_m': final_error, 'accepted_final_center_over20': flags['accepted'] and final_error > 20, 'relocalization_final_center_over20': flags['relocalization_flag'] and flags['accepted'] and (final_error > 20), 'scale_only_updated': flags['scale_observation_only'] and scale_before != scale_after, 'scale_multiplier_before': scale_before, 'scale_multiplier_after': scale_after, 'pipeline_branch': window['pipeline_branch'], 'reason': row.get('reason', ''), 'dual_anchor_decision': row.get('dual_anchor_decision', ''), 'guided_retry_reason': row.get('bev_guided_ly_retry_reason', '')}
        records.append(record)
    check(sum((r['accepted'] for r in records)) == summary['accepted_anchor_count'], f'Summary accepted-count mismatch: {folder}')
    return {'corpus': corpus, 'condition': condition, 'sequence': name, 'scene': metadata['scene'], 'lighting': metadata['lighting'], 'motion': metadata['motion'], 'windows': records, 'frames': frames}

def summarize(tasks, group):
    windows = [w for task in tasks for w in task['windows']]
    counts = {key: sum((bool(w[key]) for w in windows)) for key in EVENTS}
    check(counts['accepted'] + counts['natural_rejected'] == counts['eligible'], f'Acceptance denominator identity failed: {group}')
    check(counts['eligible'] + counts['forced_outage'] == len(windows), f'Forced denominator identity failed: {group}')
    pct = lambda a, b: 100 * a / b if b else None
    return {'group': group, 'task_runs': len(tasks), 'unique_sequences': len({t['sequence'] for t in tasks}), 'windows': len(windows), **counts, 'accepted_pct_eligible': pct(counts['accepted'], counts['eligible']), 'natural_rejected_pct_eligible': pct(counts['natural_rejected'], counts['eligible']), 'rescue_trigger_pct_eligible': pct(counts['rescue_triggered'], counts['eligible']), 'relocalization_flag_pct_triggered': pct(counts['relocalization_flag'], counts['rescue_triggered']), 'relocalization_final_pct_triggered': pct(counts['relocalization_final_accepted'], counts['rescue_triggered']), 'guided_executed_pct_eligible': pct(counts['guided_executed'], counts['eligible']), 'guided_candidate_pct_executed': pct(counts['guided_candidate_accepted'], counts['guided_executed']), 'guided_final_pct_executed': pct(counts['guided_final_accepted'], counts['guided_executed']), 'accepted_final_center_over20_pct_accepted': pct(counts['accepted_final_center_over20'], counts['accepted']), **frame_metrics([t['frames'] for t in tasks])}

def pair_tasks(condition_tasks, reference_tasks, label):
    reference = {t['sequence']: t for t in reference_tasks}
    pairs = []
    ref_matched = []
    changed = []
    a_to_r = r_to_a = 0
    for task in condition_tasks:
        ref = reference[task['sequence']]
        aligned(task['frames'], ref['frames'], label + '/' + task['sequence'])
        check(len(task['windows']) == len(ref['windows']), 'Paired window counts differ')
        for left, right in zip(task['windows'], ref['windows']):
            check(left['window_idx'] == right['window_idx'] and left['center_frame'] == right['center_frame'], 'Paired windows differ')
            if left['eligible']:
                changed.append(left)
                ref_matched.append(right)
                a_to_r += right['accepted'] and (not left['accepted'])
                r_to_a += not right['accepted'] and left['accepted']
    n = len(changed)
    cond_a = sum((w['accepted'] for w in changed))
    ref_a = sum((w['accepted'] for w in ref_matched))
    check(cond_a - ref_a == r_to_a - a_to_r, 'Paired transition identity failed')
    result = {'condition': label, 'task_runs': len(condition_tasks), 'paired_eligible_windows': n, 'excluded_forced_windows': sum((len(t['windows']) for t in condition_tasks)) - n, 'R0_accepted_matched': ref_a, 'condition_accepted': cond_a, 'R0_natural_rejected_matched': n - ref_a, 'condition_natural_rejected': n - cond_a, 'R0_accepted_pct_matched': 100 * ref_a / n, 'condition_accepted_pct': 100 * cond_a / n, 'delta_accepted_pp': 100 * (cond_a - ref_a) / n, 'delta_natural_rejected_pp': 100 * (ref_a - cond_a) / n, 'accepted_to_rejected': a_to_r, 'rejected_to_accepted': r_to_a}
    for event in ('rescue_triggered', 'relocalization_flag', 'relocalization_final_accepted', 'guided_executed', 'guided_candidate_accepted', 'guided_final_accepted'):
        result['R0_' + event + '_matched'] = sum((w[event] for w in ref_matched))
        result['condition_' + event] = sum((w[event] for w in changed))
        result['delta_' + event] = result['condition_' + event] - result['R0_' + event + '_matched']
    actual = frame_metrics([t['frames'] for t in condition_tasks])
    baseline = frame_metrics([reference[t['sequence']]['frames'] for t in condition_tasks])
    result.update({key: actual[key] for key in ('frames', 'ME_m', 'P95_m', 'Yaw5_pct')})
    for key in ('ME_m', 'P95_m', 'Yaw5_pct'):
        result['R0_' + key] = baseline[key]
        result['delta_' + key] = actual[key] - baseline[key]
    return result

def fmt(value):
    if value is None:
        return '—'
    if isinstance(value, float):
        return f'{value:.3f}'
    return str(value)

def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |'] + ['| ' + ' | '.join((fmt(v).replace('|', '／') for v in row)) + ' |' for row in rows])

def count_table(rows, labels):
    return table(['分组／条件', '轨迹运行数', '总窗', '强制断锚', '可锚定窗', '最终接受', '自然拒绝', '自然拒绝率/%', '救援触发', '重定位候选标志', '候选且最终接受', 'guided执行', 'guided候选接受', 'guided且最终接受', '接受窗最终中心>20m'], [[labels.get(r['group'], r['group']), r['task_runs'], r['windows'], r['forced_outage'], r['eligible'], r['accepted'], r['natural_rejected'], r['natural_rejected_pct_eligible'], r['rescue_triggered'], r['relocalization_flag'], r['relocalization_final_accepted'], r['guided_executed'], r['guided_candidate_accepted'], r['guided_final_accepted'], r['accepted_final_center_over20']] for r in rows])

def analyze(args):
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    inputs = Inputs()
    dataset = inputs.csv(Path(args.dataset_manifest))
    check(len(dataset) == 216 and len({r['sequence'] for r in dataset}) == 216, 'Original manifest must list 216 unique trajectories')
    original_root = Path(args.original_root).resolve()
    robust_root = Path(args.robust_root).resolve()
    manifest_path = Path(args.manifest).resolve()
    manifest = inputs.json(manifest_path)
    status = inputs.json(Path(args.robust_status))
    check(status.get('ready') is True and status.get('validated_tasks') == 216 and (status.get('sample_size') == 12), 'Robustness aggregate is not complete')
    check(status['manifest_sha256'] == inputs.digest(manifest_path), 'Aggregate/manifest SHA mismatch')
    for key in ('full_reference_gate', 'robustness_gate', 'R0_equivalence'):
        check(status[key]['ready'] is True, f'Existing aggregate gate not ready: {key}')
    for key in ('E3', 'E4', 'E5', 'E3_recovery', 'S4_replay_latency'):
        check(status['groups'][key]['ready'] is True, f'Existing aggregate group not ready: {key}')
    sequences = manifest['sequences']
    conditions = {c['id']: c for c in manifest['conditions']}
    check(len(sequences) == 12 and len({s['sequence'] for s in sequences}) == 12 and (manifest['task_count'] == 216), 'Invalid 12-trajectory manifest')
    check(set(conditions) == set(CONDITIONS) and len(manifest['conditions']) == 18, 'Invalid condition matrix')
    expected_pairs = {(cid, s['sequence']) for cid in CONDITIONS for s in sequences}
    markers = {(p.parent.parent.name, p.parent.name): p for p in robust_root.glob('*/*/completed.json')}
    check(set(markers) == expected_pairs, 'Robustness completed set is not exactly 216 tasks')
    index = {(r['condition'], r['sequence']): r for r in status['csv_index']}
    check(len(status['csv_index']) == 216 and set(index) == expected_pairs, 'Validated CSV index differs')
    original = []
    for metadata in dataset:
        original.append(read_task(inputs, original_root / metadata['sequence'], metadata, 'original216', 'Full'))
    baseline = summarize(original, 'All')
    expected_counts = {'windows': 2618, 'accepted': 2370, 'natural_rejected': 248, 'rescue_triggered': 64, 'relocalization_flag': 16, 'guided_executed': 16, 'guided_candidate_accepted': 13, 'relocalization_final_center_over20': 9, 'scale_observation_only': 40, 'scale_only_updated': 10}
    check(all((baseline[k] == v for k, v in expected_counts.items())), f'Original expected-count cross-check failed: {baseline}')
    check(baseline['frames'] == 28112, 'Original frame coverage differs from 28112')
    robust = []
    identity_template = None
    for cid in CONDITIONS:
        condition = conditions[cid]
        for metadata in sequences:
            name = metadata['sequence']
            folder = robust_root / cid / name
            marker = inputs.json(markers[cid, name])
            expected_config = dict(condition, position_bearing_deg=metadata['position_bearing_deg'])
            expected_config['initial_yaw_deg'] = condition.get('initial_yaw_magnitude_deg', 0) * metadata['yaw_sign']
            identity = marker['identity']
            check(marker.get('partial_preflight') is False and identity['max_windows'] == 0, 'Partial robustness task')
            check(identity['sequence'] == name and identity['config'] == expected_config, 'Task identity/config mismatch')
            check(identity['source_sha256'] == SOURCE_SHA and identity['manifest_sha256'] == inputs.digest(manifest_path), 'Task source/manifest SHA mismatch')
            shared = {k: identity[k] for k in ('source_sha256', 'patched_sha256', 'implementation', 'manifest_sha256')}
            if identity_template is None:
                identity_template = shared
            check(shared == identity_template, 'Mixed runner identities')
            hashes = marker['output_sha256']
            check(set(hashes) == SIX, 'Task does not have exactly six recorded output hashes')
            for relative, digest in hashes.items():
                check(inputs.digest(folder / relative) == digest, f'Output SHA mismatch: {cid}/{name}/{relative}')
            check(inputs.digest(folder / 'trajectory_per_frame_comparison.csv') == index[cid, name]['sha256'], 'Aggregate CSV SHA mismatch')
            task = read_task(inputs, folder, metadata, 'robust12', cid, condition)
            check(len(task['windows']) == metadata['window_count'], 'Manifest window count mismatch')
            robust.append(task)
    original_by_name = {t['sequence']: t for t in original}
    by_condition = {cid: [t for t in robust if t['condition'] == cid] for cid in CONDITIONS}
    condition_rows = [summarize(by_condition[cid], cid) for cid in CONDITIONS]
    check(all((r['windows'] == 155 and r['frames'] == 1663 for r in condition_rows)), 'Each condition must have 155 windows / 1663 frames')
    robust_all = summarize(robust, 'All18')
    check(robust_all['windows'] == 2790 and robust_all['forced_outage'] == 84, 'Robust window/forced-outage count mismatch')
    robust_expected = {'accepted': 2350, 'natural_rejected': 356, 'rescue_triggered': 146, 'relocalization_flag': 54, 'guided_requested': 146, 'guided_executed': 53, 'guided_candidate_accepted': 53, 'relocalization_final_center_over20': 34, 'scale_observation_only': 35, 'scale_only_updated': 11}
    check(all((robust_all[k] == v for k, v in robust_expected.items())), 'Robust independent-count cross-check failed')
    robust_nonzero = summarize([t for t in robust if t['condition'] != 'R0'], 'Nonzero17')
    check(robust_nonzero['task_runs'] == 204, 'Nonzero perturbation count mismatch')
    group_specs = [('All', lambda t: True)]
    for motion in ('Straight', 'Curve', 'Orbit'):
        group_specs.append(('Motion:' + motion, lambda t, v=motion: t['motion'] == v))
    for scene in ('Urban', 'Rural'):
        group_specs.append(('Scene:' + scene, lambda t, v=scene: t['scene'] == v))
    for lighting in ('Day', 'Night'):
        group_specs.append(('Lighting:' + lighting, lambda t, v=lighting: t['lighting'] == v))
    for scene in ('Urban', 'Rural'):
        for lighting in ('Day', 'Night'):
            group_specs.append((scene + '/' + lighting, lambda t, s=scene, l=lighting: t['scene'] == s and t['lighting'] == l))
    original_rows = [summarize([t for t in original if predicate(t)], name) for name, predicate in group_specs]
    pair_rows = [pair_tasks(by_condition[cid], by_condition['R0'], cid) for cid in CONDITIONS]
    pair_trajectories = []
    for cid in CONDITIONS:
        for task in by_condition[cid]:
            row = pair_tasks([task], by_condition['R0'], cid)
            row['sequence'] = task['sequence']
            pair_trajectories.append(row)
    comparison = []
    decision_differences = []
    warnings = []
    fields = list(BOOL_COLUMNS)
    for current in by_condition['R0']:
        old = original_by_name[current['sequence']]
        local_mismatches = []
        try:
            aligned(old['frames'], current['frames'], 'original12_vs_R0/' + current['sequence'])
        except ValueError as exc:
            warnings.append(str(exc))
        check(len(old['windows']) == len(current['windows']), 'Original/R0 window coverage differs')
        for previous, new in zip(old['windows'], current['windows']):
            for field in fields + ['center_frame', 'start_idx', 'end_idx_exclusive']:
                if previous[field] != new[field]:
                    mismatch = {'sequence': current['sequence'], 'window_idx': new['window_idx'], 'field': field, 'original_value': previous[field], 'R0_value': new[field]}
                    decision_differences.append(mismatch)
                    local_mismatches.append(mismatch)
        a = summarize([old], 'original12')
        b = summarize([current], 'R0')
        row = {'sequence': current['sequence'], 'windows': a['windows'], 'decision_field_mismatches': len(local_mismatches)}
        for field in EVENTS:
            row['original_' + field] = a[field]
            row['R0_' + field] = b[field]
            row['delta_' + field] = b[field] - a[field]
        row['original_ME_m'] = a['ME_m']
        row['R0_ME_m'] = b['ME_m']
        row['delta_ME_m'] = b['ME_m'] - a['ME_m']
        comparison.append(row)
    if decision_differences:
        warnings.append(f'Original selected12/R0 decision mismatch entries: {len(decision_differences)}; neither source overwritten')
    all_tasks = original + robust
    window_rows = [w for t in all_tasks for w in t['windows']]
    trajectory_rows = []
    for task in all_tasks:
        summary = summarize([task], task['sequence'])
        trajectory_rows.append({k: task[k] for k in ('corpus', 'condition', 'sequence', 'scene', 'lighting', 'motion')} | summary)
    files = {'window_events.csv': window_rows, 'trajectory_events.csv': trajectory_rows, 'original_group_summary.csv': original_rows, 'robust_condition_summary.csv': condition_rows, 'robust_overall_summary.csv': [robust_all, robust_nonzero], 'paired_condition_summary.csv': pair_rows, 'paired_trajectory_differences.csv': pair_trajectories, 'original12_R0_comparison.csv': comparison}
    for filename, rows in files.items():
        save_csv(output / filename, rows)
    save_json(output / 'original12_R0_decision_differences.json', decision_differences)
    error_rows = [w for w in window_rows if w['accepted_final_center_over20']]
    save_csv(output / 'accepted_windows_final_center_over20.csv', error_rows)
    labels = {'All': '全部216条', 'Motion:Straight': '直线', 'Motion:Curve': '曲线', 'Motion:Orbit': '环绕', 'Scene:Urban': '城市', 'Scene:Rural': '乡村', 'Lighting:Day': '白天', 'Lighting:Night': '夜间', 'Urban/Day': '城市／白天', 'Urban/Night': '城市／夜间', 'Rural/Day': '乡村／白天', 'Rural/Night': '乡村／夜间'}
    original_md = '# 原主216条：拒绝、救援和重试\n\n' + count_table(original_rows, labels) + '\n'
    condition_md = '# 新12×18条件：拒绝、救援和重试\n\n' + count_table(condition_rows, LABELS) + '\n'
    pair_md = '# 与R0在同一可锚定窗口上的配对变化\n\n' + table(['条件', '同窗分母', '排除强制窗', 'R0接受', '条件接受', 'R0自然拒绝', '条件自然拒绝', '接受率差/百分点', '接受→拒绝', '拒绝→接受', '救援触发差', '最终接受救援差'], [[LABELS[r['condition']], r['paired_eligible_windows'], r['excluded_forced_windows'], r['R0_accepted_matched'], r['condition_accepted'], r['R0_natural_rejected_matched'], r['condition_natural_rejected'], r['delta_accepted_pp'], r['accepted_to_rejected'], r['rejected_to_accepted'], r['delta_rescue_triggered'], r['delta_relocalization_final_accepted']] for r in pair_rows]) + '\n'
    metric_md = '# 全帧误差与事件的关联\n\n' + table(['条件', '全帧ME/m', '全帧P95/m', 'Yaw@5/%', 'ΔME/m', 'ΔP95/m', 'ΔYaw@5/百分点', '接受窗最终中心>20m', '占接受窗/%'], [[LABELS[r['condition']], r['ME_m'], r['P95_m'], r['Yaw5_pct'], r['delta_ME_m'], r['delta_P95_m'], r['delta_Yaw5_pct'], condition_rows[i]['accepted_final_center_over20'], condition_rows[i]['accepted_final_center_over20_pct_accepted']] for i, r in enumerate(pair_rows)]) + '\n'
    overlap_md = '# 重叠事件与标志阶段\n\n' + table(['范围', '救援触发', 'guided请求', 'guided执行', '救援∩guided执行', '重定位候选∩guided候选接受', '重定位候选后最终拒绝', 'guided候选接受后最终拒绝', '最终接受救援中心>20m', '仅尺度观察窗', '其中尺度改变'], [[label, r['rescue_triggered'], r['guided_requested'], r['guided_executed'], r['rescue_and_guided_executed'], r['relocalization_and_guided_candidate'], r['relocalization_final_rejected'], r['guided_candidate_final_rejected'], r['relocalization_final_center_over20'], r['scale_observation_only'], r['scale_only_updated']] for label, r in [('原主216条', baseline), ('新18条件（含R0）', robust_all), ('新17个非零条件', robust_nonzero)]]) + '\n'
    for filename, text in [('original_results.md', original_md), ('robust_conditions.md', condition_md), ('paired_results.md', pair_md), ('error_association.md', metric_md), ('overlap_events.md', overlap_md)]:
        save_text(output / filename, text)
    selected_original = summarize([original_by_name[t['sequence']] for t in by_condition['R0']], 'original12')
    r0 = condition_rows[0]
    compare_md = table(['来源', '轨迹数', '总窗', '接受', '自然拒绝', '救援触发', '重定位候选', '最终接受救援', 'guided执行', 'guided候选接受'], [[label, r['task_runs'], r['windows'], r['accepted'], r['natural_rejected'], r['rescue_triggered'], r['relocalization_flag'], r['relocalization_final_accepted'], r['guided_executed'], r['guided_candidate_accepted']] for label, r in [('原主中相同12条', selected_original), ('新增R0', r0)]])
    link = lambda name: f'[{name}]({(output / name).as_posix()})'
    semantics = '统计单位为一个窗口的最终锚定决策。**可锚定窗 = 总窗 − 强制断锚窗；最终接受 + 自然拒绝 = 可锚定窗**。自然拒绝率以可锚定窗为分母。强制断锚来自逐窗口 revision_windows.jsonl 的 outage 标志，并与条件声明逐窗核对。\n\n这里的自然拒绝指位姿锚未接受，不保证完全没有地图信息：scale_observation_only 窗口仍可能提供尺度观察。“其中尺度改变”检查其尺度乘子前后记录是否不同；强制断锚则同时禁止位姿锚和尺度更新。\n\n“救援触发”是程序启动 BEV 救援的标志；“重定位候选”指 bev_rescue_relocalized，该标志在后续验证门限前计算；“候选且最终接受”是该标志与最终 anchor_accepted 的交集。guided候选接受同样不是最终锚定接受。它们均不是由真值验证的恢复成功率。救援和guided重试可能同窗发生，禁止相加当作独立窗口数。\n\n“接受窗最终中心>20m”用各窗口 center_frame 查找整条轨迹最终逐帧CSV的相机中心位置误差，不是候选匹配误差，不是当时首次在线输出误差，也不等于在线恢复成败。全帧ME/P95/Yaw@5均独立复算并包含首帧；轨迹最终输出可能受后续处理影响。\n\n新结果是12条轨迹×18条件=216次运行，其中R0为12次，17个非零扰动条件共204次；不能称作216条独立轨迹。各条件155窗、1663帧；18条件共2790窗。'
    combined = '# 原主实验与鲁棒性实验：拒绝、救援及重试统计\n\n**状态：全部输入、布尔字段、窗口索引、事件分母和已记录哈希核验通过。**\n\n' + semantics + '\n\n## 原主216条轨迹\n\n' + original_md.split('\n\n', 1)[1] + '\n原主各分组行存在包含关系，不能把全部行再次相加。\n\n## 新18条件\n\n' + condition_md.split('\n\n', 1)[1] + '\n## 同一可锚定机会下的R0配对变化\n\n每个条件先排除其强制断锚窗口，再从R0取相同 sequence + window_idx 的窗口。因此断锚1/2/4窗的配对分母分别是143/131/107，避免用155窗R0率与较少机会的条件率作伪配对。差值均为条件减去同机会R0；接受→拒绝和拒绝→接受为逐窗口决策转移。\n\n' + pair_md.split('\n\n', 1)[1] + '\n## 原主中相同12条与R0的一致性\n\n' + compare_md + f'\n\n逐窗决策／事件／索引字段差异：**{len(decision_differences)} 项**；覆盖155个窗口。若出现差异，仅如实记录，不覆盖任何来源或否定原正式结果。\n\n## 重叠事件与候选／最终阶段\n\n' + overlap_md.split('\n\n', 1)[1] + '\n## 全帧误差与事件关联\n\n这些统计描述共同变化，不证明救援触发导致误差变化。所有误差列使用完整条件帧集，未按成功窗口筛选。\n\n' + metric_md.split('\n\n', 1)[1] + '\n## 明细与复现\n\n' + '\n'.join(('- ' + link(name) for name in ['window_events.csv', 'trajectory_events.csv', 'original_group_summary.csv', 'robust_condition_summary.csv', 'paired_condition_summary.csv', 'paired_trajectory_differences.csv', 'original12_R0_comparison.csv', 'original12_R0_decision_differences.json', 'accepted_windows_final_center_over20.csv', 'input_manifest.json', 'validation.json', 'analyze_failure_rescue.py'])) + '\n'
    if warnings:
        combined += '\n核查提示：\n\n' + '\n'.join(('- ' + w for w in warnings)) + '\n'
    inputs.stable()
    save_json(output / 'input_manifest.json', {'created_utc': datetime.now(timezone.utc).isoformat(), 'script': str(Path(__file__).resolve()), 'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'command': [sys.executable, str(Path(__file__).resolve())], 'original_root': str(original_root), 'robust_root': str(robust_root), 'manifest_sha256': inputs.digest(manifest_path), 'robustness_identity': identity_template, 'files': sorted(inputs.files.values(), key=lambda r: r['path'])})
    save_text(output / 'combined_results.md', combined)
    validation = {'ready': True, 'original_sequences': 216, 'robust_tasks': 216, 'robust_unique_sequences': 12, 'robust_conditions': 18, 'nonzero_perturbation_tasks': 204, 'original_windows': 2618, 'robust_windows': 2790, 'original_frames': 28112, 'robust_frames_per_condition': 1663, 'original_totals': baseline, 'robust_totals': robust_all, 'robust_nonzero_totals': robust_nonzero, 'original12_R0_window_pairs': 155, 'original12_R0_decision_differences': len(decision_differences), 'original12_R0_counts_equal': all((all((r['delta_' + event] == 0 for event in EVENTS)) for r in comparison)), 'checks': {'strict_booleans': True, 'contiguous_indices_and_bounds': True, 'all_final_frame_errors_recomputed': True, 'diagnostic_vs_summary_flags': True, 'revision_window_outage_mapping': True, 'six_output_sha_per_robust_task': True, 'aggregate_csv_sha': True, 'accepted_plus_natural_rejected_equals_eligible': True, 'paired_eligible_denominators': True, 'inputs_unchanged_during_analysis': True}, 'warnings': warnings, 'input_files': len(inputs.files), 'outputs': {p.name: {'sha256': hashlib.sha256(p.read_bytes()).hexdigest(), 'size_bytes': p.stat().st_size} for p in output.iterdir() if p.is_file() and p.suffix in ('.csv', '.md', '.json') and (p.name != 'validation.json')}}
    save_json(output / 'validation.json', validation)
    print(json.dumps({k: validation[k] for k in ('ready', 'original_sequences', 'robust_tasks', 'original_windows', 'robust_windows', 'original12_R0_decision_differences', 'input_files')}, ensure_ascii=False))
    return validation

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original-root', default=CTX.path('@scalloc/Result/ws12_kf3_20260824_113209'))
    parser.add_argument('--robust-root', default=str(WORK / 'robust12/remote_results/robustness_full'))
    parser.add_argument('--manifest', default=str(WORK / 'robust12/remote_results/manifest_12.json'))
    parser.add_argument('--dataset-manifest', default=str(WORK / 'statistics/dataset_manifest.csv'))
    parser.add_argument('--robust-status', default=str(WORK / 'robust12/results/robust12_status.json'))
    parser.add_argument('--output', default=str(Path(__file__).resolve().parent))
    args = parser.parse_args()
    try:
        analyze(args)
    except Exception as exc:
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        save_json(output / 'validation.json', {'ready': False, 'error': str(exc), 'traceback': traceback.format_exc()})
        raise
if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    if hasattr(sys.stderr, 'reconfigure'):
        sys.stderr.reconfigure(encoding='utf-8')
    main()
