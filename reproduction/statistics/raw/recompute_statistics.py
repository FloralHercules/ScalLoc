"""Read-only source audit and reproducible ScalLoc revision statistics.

Run with the bundled Python. No inference, source edits, or network access.
Optional remote_sources.json is a list of {method, path} for compatible
batch_per_frame.csv exports. Results are written only beside this script.
"""
from __future__ import annotations
from portable import CTX
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
OUT = CTX.output
ROOT = CTX.root('scalloc')
FULL = CTX.root('full')
DATA = CTX.root('dataset')
LOGS = ROOT / 'Other_methods/logs'
SEED, REPS = (20261209, 2000)
SOURCES, CHECKS = ({}, [])
PAT = re.compile('^(Urban|Rural)_(Day|Night)_(Straight|Curve|Orbit)_H(\\d+)_P(\\d+)_S(\\d+)$')

def register(path, role):
    path = Path(path).resolve()
    key = str(path)
    if key not in SOURCES:
        raw = path.read_bytes()
        SOURCES[key] = {'path': key, 'role': role, 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}

def read_csv(path, role='source'):
    register(path, role)
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

def write_csv(name, rows):
    if not rows:
        return
    columns = list(dict.fromkeys((k for r in rows for k in r)))
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(rows)

def clean(v):
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v) if math.isfinite(v) else None
    return v

def write_json(name, payload):
    (OUT / name).write_text(json.dumps(clean(payload), ensure_ascii=False, indent=2), encoding='utf-8')

def table(rows, columns):

    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return f'{v:.3f}' if math.isfinite(v) else 'NA'
        return str(v).replace('|', '/').replace('\n', ' ')
    lines = ['| ' + ' | '.join((title for _, title in columns)) + ' |', '| ' + ' | '.join(('---' for _ in columns)) + ' |']
    lines += ['| ' + ' | '.join((fmt(row.get(k, 'NA')) for k, _ in columns)) + ' |' for row in rows]
    return '\n'.join(lines)

def report(name, title, text, rows, columns, foot=''):
    (OUT / name).write_text(f'# {title}\n\n{text}\n\n{table(rows, columns)}\n\n{foot}\n', encoding='utf-8')

def val(row, key):
    try:
        return float(row[key])
    except (KeyError, ValueError, TypeError):
        return float('nan')

def truth(value):
    return str(value).strip().lower() in ('true', '1', 'yes')

def framekey(value):
    return Path(str(value).replace('\\', '/')).stem

def summary(pos, yaw, expected):
    p = np.asarray(pos, dtype=float)
    y = np.asarray(yaw, dtype=float)
    p = p[np.isfinite(p)]
    y = np.abs(y[np.isfinite(y)])
    return {'expected_frames': expected, 'position_frames': len(p), 'yaw_frames': len(y), 'missing_position': expected - len(p), 'missing_yaw': expected - len(y), 'coverage_pct': 100 * len(p) / expected, 'ME_m': float(p.mean()) if len(p) else float('nan'), 'SD_m': float(p.std(ddof=0)) if len(p) else float('nan'), 'MedE_m': float(np.median(p)) if len(p) else float('nan'), 'P90_m': float(np.quantile(p, 0.9)) if len(p) else float('nan'), 'P95_m': float(np.quantile(p, 0.95)) if len(p) else float('nan'), 'max_m': float(p.max()) if len(p) else float('nan'), 'over100_pct_finite': 100 * float(np.mean(p > 100)) if len(p) else float('nan'), **{f'pos_acc{t}_pct': 100 * int(np.sum(p <= t)) / expected for t in (5, 10, 20)}, **{f'yaw_acc{t}_pct': 100 * int(np.sum(y <= t)) / expected for t in (3, 5, 10)}}

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sequences = sorted((p.name for p in FULL.iterdir() if p.is_dir() and PAT.fullmatch(p.name)))
    assert len(sequences) == 216
    ground, reference, meta, times = ({}, {}, [], {})
    timestamp_anomalies, raw_intervals = ([], [])
    field_sets = Counter()
    for seq in sequences:
        rows = read_csv(DATA / seq / 'Thermal_info.csv', 'reference metadata')
        ids = [framekey(r['filename']) for r in rows]
        assert len(ids) == len(set(ids))
        ground[seq] = ids
        first_date = datetime.fromisoformat(rows[0]['date'])
        times[seq] = np.array([(datetime.fromisoformat(r['date']) - first_date).total_seconds() for r in rows])
        delta_t = np.diff(times[seq])
        raw_intervals.extend(delta_t.tolist())
        time_valid = bool(np.all(delta_t > 0))
        for i in np.flatnonzero(delta_t <= 0):
            timestamp_anomalies.append({'sequence': seq, 'previous_frame': ids[i], 'frame': ids[i + 1], 'previous_date': rows[i]['date'], 'date': rows[i + 1]['date'], 'delta_s': float(delta_t[i])})
        field_sets[tuple(rows[0])] += 1
        scene, lighting, motion, height, pitch, repeat = PAT.fullmatch(seq).groups()
        meta.append({'sequence': seq, 'scene': scene, 'lighting': lighting, 'motion': motion, 'nominal_height_m': int(height), 'nominal_pitch_deg': int(pitch), 'repeat_code': repeat, 'site_id': 'UNVERIFIED', 'original_tuning_membership': 'NOT_APPLICABLE_NO_TUNING_SUBSET_AUTHOR_CONFIRMED', 'frames': len(rows), 'duration_s': times[seq][-1], 'first_lat': float(rows[0]['lat']), 'first_lon': float(rows[0]['lon']), 'median_frame_interval_s': float(np.median(delta_t)), 'timestamps_strictly_increasing': time_valid, 'latency_estimate_time_basis': 'recorded_timestamp' if time_valid else 'nominal_1Hz_due_to_nonmonotonic_timestamp'})
        if not time_valid:
            times[seq] = np.arange(len(rows), dtype=float)
    metadata = {r['sequence']: r for r in meta}
    expected_total = sum(map(len, ground.values()))
    assert expected_total == 28112
    write_csv('dataset_manifest.csv', meta)
    write_csv('reference_timestamp_anomalies.csv', timestamp_anomalies)
    internal = {'ScalLoc': FULL, 'Direct-only': ROOT / 'Result/LY-only_20260822_222418', 'BEV-only': ROOT / 'Result/BEV-only_20260823_024214'}
    external = {'SCC-Loc': LOGS / 'SCC-Loc/experiments/scc_loc_sequential_full_height_pitch_20260910/SCC-Loc-Sequential/batch_per_frame.csv', 'OrthoLoC': LOGS / 'OrthoLoC/experiments/ortholoc_sequential_full_height_pitch_20260908/OrthoLoC-Sequential/batch_per_frame.csv', 'OrthoTrack': LOGS / 'Orthotrack/experiments/full_gate_fix_20260822/OrthoTrack/batch_per_frame.csv', 'DROID-SLAM': LOGS / 'DROID-SLAM/DROID-SLAM-Mono/batch_per_frame.csv', 'ORB-SLAM3': LOGS / 'ORB_SLAM3/experiments/orbslam3_mapheight_full_20260913/ORB-SLAM3-Mono/batch_per_frame.csv', 'VGGT-SLAM': LOGS / 'VGGT-SLAM/experiments/full_persistent_20260825/VGGT-SLAM/batch_per_frame.csv'}
    remote_manifest = CTX.data / 'core/remote_sources.json'
    if remote_manifest.exists():
        register(remote_manifest, 'imported periodic baseline manifest')
        external.update({r['method']: Path(r['path']) if Path(r['path']).is_absolute() else CTX.data / 'core' / r['path'] for r in CTX.load_json(remote_manifest)})
        for file in (CTX.root('revision') / 'statistics/remote_periodic').glob('*.json'):
            register(file, 'periodic baseline protocol/completion')
    methods, native = ({}, {})
    for method, root in internal.items():
        methods[method] = {}
        for seq in sequences:
            rows = read_csv(root / seq / 'trajectory_per_frame_comparison.csv', method)
            mapped = {framekey(r['frame']): r for r in rows}
            assert len(mapped) == len(rows), (method, seq, 'duplicate frames')
            assert set(mapped) == set(ground[seq]), (method, seq, 'different frame set')
            p, y = ([], [])
            for frame in ground[seq]:
                r = mapped[frame]
                e = val(r, 'corrected_position_error_m')
                recalc = math.hypot(val(r, 'corrected_easting') - val(r, 'gt_easting'), val(r, 'corrected_northing') - val(r, 'gt_northing'))
                assert abs(e - recalc) < 1e-06, (method, seq, frame)
                yaw_recalc = abs((val(r, 'corrected_yaw_deg') - val(r, 'gt_yaw_deg') + 180) % 360 - 180)
                assert abs(abs(val(r, 'corrected_yaw_error_deg')) - yaw_recalc) < 1e-06
                p.append(e)
                y.append(val(r, 'corrected_yaw_error_deg'))
                if method == 'ScalLoc':
                    reference[seq, frame] = [val(r, 'gt_easting'), val(r, 'gt_northing'), val(r, 'gt_yaw_deg')]
            methods[method][seq] = (np.array(p), np.array(y))
    for method, path in external.items():
        rows = read_csv(path, method)
        mapped = {(r['sequence'], framekey(r['frame'])): r for r in rows}
        assert len(mapped) == len(rows), (method, 'duplicate frames')
        extra = set(mapped) - set(reference)
        assert not extra, (method, 'unexpected frames', len(extra))
        native[method] = Counter()
        methods[method] = {}
        max_gt_difference = 0.0
        for seq in sequences:
            p, y = ([], [])
            for frame in ground[seq]:
                r = mapped.get((seq, frame), {})
                e, ye = (val(r, 'position_error_m'), val(r, 'yaw_error_deg'))
                if r:
                    gt = reference[seq, frame]
                    gt_diff = max((abs(val(r, k) - v) for k, v in zip(('gt_easting', 'gt_northing', 'gt_yaw_deg'), gt)))
                    max_gt_difference = max(max_gt_difference, gt_diff)
                    assert gt_diff < 1e-05, (method, seq, frame, 'reference mismatch')
                    if all((k in r for k in ('pred_easting', 'pred_northing'))):
                        recalculated = math.hypot(val(r, 'pred_easting') - gt[0], val(r, 'pred_northing') - gt[1])
                        assert not math.isfinite(e) or abs(e - recalculated) < 1e-05
                    yaw_recalc = abs((val(r, 'pred_yaw_deg') - gt[2] + 180) % 360 - 180)
                    assert not math.isfinite(ye) or abs(abs(ye) - yaw_recalc) < 1e-06
                    native[method]['native_success_true' if truth(r.get('native_success')) else 'native_success_false'] += 1
                    native[method]['source:' + str(r.get('prediction_source', 'UNSPECIFIED'))] += 1
                p.append(e)
                y.append(ye)
            methods[method][seq] = (np.array(p), np.array(y))
        CHECKS.append({'method': method, 'input_rows': len(rows), 'max_reference_coordinate_yaw_difference': max_gt_difference})
    all_summary, per_seq, scene_rows, motion_rows = ([], [], [], [])
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(sequences), size=(REPS, len(sequences)))
    macro_by_method = {}
    for method, seq_data in methods.items():
        vals = []
        for seq in sequences:
            stats = summary(*seq_data[seq], len(ground[seq]))
            vals.append(stats['ME_m'])
            per_seq.append({'method': method, 'sequence': seq, 'scene': metadata[seq]['scene'], 'lighting': metadata[seq]['lighting'], 'motion': metadata[seq]['motion'], **stats})
        macro = np.array(vals)
        macro_by_method[method] = macro
        pos = np.concatenate([seq_data[s][0] for s in sequences])
        yaw = np.concatenate([seq_data[s][1] for s in sequences])
        stats = summary(pos, yaw, expected_total)
        boots = np.nanmean(macro[draws], axis=1)
        all_summary.append({'method': method, 'trajectories': len(sequences), **stats, 'trajectory_equal_ME_m': float(np.nanmean(macro)), 'trajectory_ME_CI95_low_m': float(np.quantile(boots, 0.025)), 'trajectory_ME_CI95_high_m': float(np.quantile(boots, 0.975)), 'native_failed_frames': native[method]['native_success_false'] if method in native else 'not_defined'})
        for groupcol, keys, destination in [('scene_lighting', ['Urban-Day', 'Urban-Night', 'Rural-Day', 'Rural-Night'], scene_rows), ('motion', ['Straight', 'Curve', 'Orbit'], motion_rows)]:
            for group in keys:
                selected = [s for s in sequences if (metadata[s]['scene'] + '-' + metadata[s]['lighting'] if groupcol == 'scene_lighting' else metadata[s]['motion']) == group]
                destination.append({'method': method, 'group': group, 'trajectories': len(selected), **summary(np.concatenate([seq_data[s][0] for s in selected]), np.concatenate([seq_data[s][1] for s in selected]), sum((len(ground[s]) for s in selected)))})
    differences = []
    for method, macro in macro_by_method.items():
        if method == 'ScalLoc':
            continue
        delta = macro_by_method['ScalLoc'] - macro
        boots = np.nanmean(delta[draws], axis=1)
        differences.append({'comparator': method, 'paired_trajectories': int(np.isfinite(delta).sum()), 'difference_ScalLoc_minus_comparator_m': float(np.nanmean(delta)), 'CI95_low_m': float(np.quantile(boots, 0.025)), 'CI95_high_m': float(np.quantile(boots, 0.975)), 'resamples': REPS, 'seed': SEED, 'unit': 'whole trajectory', 'estimator': 'trajectory_equal_ME_difference'})
    write_csv('all_methods_summary.csv', all_summary)
    write_csv('per_trajectory_metrics.csv', per_seq)
    write_csv('scene_lighting_metrics.csv', scene_rows)
    write_csv('motion_metrics.csv', motion_rows)
    write_csv('paired_bootstrap_95ci.csv', differences)
    reconciliation = []
    for computed in all_summary:
        method = computed['method']
        source = internal[method] / 'batch_metrics_summary.csv' if method in internal else external[method].parent / 'batch_metrics_summary.csv'
        saved = read_csv(source, method + ' independent archived summary')
        archived = next((r for r in saved if r.get('label') == 'overall_corrected')) if method in internal else next((r for r in saved if r.get('group') == 'overall' or r.get('label', '').endswith(':overall')))
        for output_key, input_key in [('ME_m', 'position_mean_m'), ('SD_m', 'position_std_m'), ('MedE_m', 'position_median_m'), ('P95_m', 'position_p95_m')]:
            difference = computed[output_key] - float(archived[input_key])
            assert abs(difference) < 1e-08, (method, output_key, difference)
            reconciliation.append({'method': method, 'metric': output_key, 'recomputed': computed[output_key], 'archived': float(archived[input_key]), 'difference': difference, 'passed': True})
    write_csv('archived_summary_reconciliation.csv', reconciliation)
    write_json('native_success_and_fallback_counts.json', native)
    coverage_rows = [{k: r[k] for k in ['method', 'expected_frames', 'position_frames', 'yaw_frames', 'missing_position', 'missing_yaw', 'coverage_pct', 'native_failed_frames']} for r in all_summary]
    write_csv('output_coverage_and_native_failures.csv', coverage_rows)
    report('output_coverage_results.md', '输出完整性与原生失败标记', '回退预测参与全部误差统计。native_success=False仅沿用该适配器的原生状态标记，各算法定义不同，不把它当作统一定位失败率。', coverage_rows, [('method', '方法'), ('expected_frames', '参考帧数'), ('position_frames', '位置输出'), ('yaw_frames', '航向输出'), ('coverage_pct', '覆盖率/%'), ('native_failed_frames', '原生失败标记帧')], '内部ScalLoc版本无同名帧级native_success字段，填not_defined；窗口接受/拒绝另表统计。所有方法使用同一参考帧名单，已逐帧校验参考位置与航向一致，并从预测/参考坐标和航向复算误差。')
    report('S1_day_night_results.md', 'S1：主要基线的城乡与昼夜对比', '所有数值从原始逐帧输出重新计算。百分比以该分组全部参考帧为分母；回退位姿保留。SD 为总体标准差，P95 为帧级第95百分位。', scene_rows, [('method', '方法'), ('group', '分组'), ('expected_frames', '参考帧数'), ('ME_m', 'ME/m'), ('MedE_m', 'MedE/m'), ('P95_m', 'P95/m'), ('pos_acc20_pct', 'Acc@20/%'), ('yaw_acc5_pct', 'Yaw@5/%'), ('coverage_pct', '覆盖率/%')], '这些是各方法原协议下的系统比较，不代表输入信息预算完全相同。各方法精确来源见 source_manifest.json；完整精度指标见 CSV。')
    report('S2_balanced_and_tail_results.md', 'S2：轨迹均衡与长尾误差', '帧加权 ME 与每条轨迹等权 ME 并列。95% CI 对整条轨迹进行 2,000 次 bootstrap，种子20261209；统计单位不是独立视频帧。', all_summary, [('method', '方法'), ('trajectories', '轨迹数'), ('ME_m', '帧加权ME/m'), ('trajectory_equal_ME_m', '轨迹等权ME/m'), ('trajectory_ME_CI95_low_m', '等权CI下界/m'), ('trajectory_ME_CI95_high_m', '等权CI上界/m'), ('P95_m', '帧P95/m'), ('over100_pct_finite', '>100m/%'), ('missing_position', '缺失位置帧')], '区间仅描述现有采集地点下的轨迹不确定性。未追溯到可靠四地点映射，因此没有生成地点均衡或地点bootstrap结果，也不能据此声称跨地点泛化。')
    report('S2_paired_comparison_results.md', 'S2：ScalLoc与基线的配对差值', '差值定义为ScalLoc轨迹等权ME减去对照方法；负值表示ScalLoc均值较低。所有方法共用相同bootstrap轨迹索引。', differences, [('comparator', '对照方法'), ('paired_trajectories', '配对轨迹数'), ('difference_ScalLoc_minus_comparator_m', '差值/m'), ('CI95_low_m', '95%CI下界/m'), ('CI95_high_m', '95%CI上界/m')], '该区间不是独立地点验证，也不说明中位数、航向或每个运动类别均占优。未进行多重比较校正。')
    anchor_rows = []
    reasons = Counter()
    for seq in sequences:
        rows = read_csv(FULL / seq / 'anchor_diagnostics.csv', 'ScalLoc anchor decisions')
        pmap = dict(zip(ground[seq], methods['ScalLoc'][seq][0]))
        for r in rows:
            accepted = truth(r['anchor_accepted'])
            error = pmap.get(framekey(r['center_frame']), float('nan'))
            reason = r.get('reason', '')
            if not accepted:
                reasons[reason or 'unspecified'] += 1
            anchor_rows.append({'sequence': seq, 'scene_lighting': metadata[seq]['scene'] + '-' + metadata[seq]['lighting'], 'motion': metadata[seq]['motion'], 'window_idx': int(r['window_idx']), 'accepted': int(accepted), 'rejected': int(not accepted), 'rescue_triggered': int(truth(r.get('bev_rescue_triggered'))), 'rescue_relocalized': int(truth(r.get('bev_rescue_relocalized'))), 'guided_retry_executed': int(truth(r.get('bev_guided_ly_retry_executed'))), 'guided_retry_accepted': int(truth(r.get('bev_guided_ly_retry_accepted'))), 'accepted_center_final_error_gt20': int(accepted and error > 20), 'accepted_center_final_error_gt100': int(accepted and error > 100), 'center_final_error_m': error, 'candidate_center_error_m': val(r, 'candidate_center_to_gt_m'), 'reason': reason})
    anchor_groups = []
    for col, groups in [(None, ['All']), ('motion', ['Straight', 'Curve', 'Orbit']), ('scene_lighting', ['Urban-Day', 'Urban-Night', 'Rural-Day', 'Rural-Night'])]:
        for group in groups:
            selected = [r for r in anchor_rows if col is None or r[col] == group]
            record = {'group': group, 'windows': len(selected)}
            for key in ['accepted', 'rejected', 'rescue_triggered', 'rescue_relocalized', 'guided_retry_executed', 'guided_retry_accepted', 'accepted_center_final_error_gt20', 'accepted_center_final_error_gt100']:
                record[key] = sum((r[key] for r in selected))
            record['acceptance_pct'] = 100 * record['accepted'] / len(selected)
            anchor_groups.append(record)
    write_csv('anchor_events.csv', anchor_rows)
    write_csv('anchor_event_summary.csv', anchor_groups)
    write_csv('anchor_rejection_reason_counts.csv', [{'reason': k, 'windows': v} for k, v in reasons.most_common()])
    report('failure_rescue_results.md', '失败与救援统计：原始ScalLoc运行', '从2,618个窗口的anchor_diagnostics.csv统计。救援与guided retry可能重叠，不应相加为独立事件总数。', anchor_groups, [('group', '分组'), ('windows', '窗口数'), ('accepted', '接受'), ('rejected', '拒绝'), ('acceptance_pct', '接受率/%'), ('rescue_triggered', '救援触发'), ('rescue_relocalized', '救援重定位'), ('guided_retry_executed', '引导重试'), ('guided_retry_accepted', '重试接受'), ('accepted_center_final_error_gt20', '接受但中心最终误差>20m')], '最后一列使用归档最终轨迹的窗口中心误差，不能解释为在线首次输出。自然失败统计不能替代E5受控断锚；正确恢复时间仍需新实验的因果输出日志。')
    runtime_rows = []
    interval_rows = []
    for seq in sequences:
        rows = read_csv(FULL / seq / 'runtime_window_breakdown.csv', 'ScalLoc window timings')
        ts = times[seq]
        first = np.full(len(ts), np.nan)
        last = np.full(len(ts), np.nan)
        finish = 0.0
        for r in rows:
            start, end = (int(r['start_idx']), int(r['end_idx']))
            compute = val(r, 'window_total_sec')
            release = float(ts[end - 1])
            finish = max(release, finish) + compute
            for frame in range(start, end):
                if not math.isfinite(first[frame]):
                    first[frame] = finish - ts[frame]
                last[frame] = finish - ts[frame]
            runtime_rows.append({'sequence': seq, 'motion': metadata[seq]['motion'], 'window_idx': int(r['window_idx']), 'time_basis': metadata[seq]['latency_estimate_time_basis'], 'start_idx': start, 'end_idx_exclusive': end, 'frame_count': end - start, 'collection_span_s': float(ts[end - 1] - ts[start]), 'processing_s': compute, 'hypothetical_causal_publish_time_from_start_s': finish, 'first_frame_in_window_latency_s': finish - ts[start], 'last_frame_in_window_latency_s': finish - ts[end - 1]})
        interval_rows.append({'sequence': seq, 'motion': metadata[seq]['motion'], 'windows': len(rows), 'frames': len(ts), 'time_basis': metadata[seq]['latency_estimate_time_basis'], 'first_window_collection_s': float(ts[int(rows[0]['end_idx']) - 1]), 'first_window_processing_s': val(rows[0], 'window_total_sec'), 'hypothetical_first_window_publish_s': float(first[0]), 'hypothetical_frame_first_output_latency_mean_s': float(np.nanmean(first)), 'hypothetical_frame_first_output_latency_P95_s': float(np.nanquantile(first, 0.95)), 'hypothetical_frame_last_revision_latency_mean_s': float(np.nanmean(last)), 'window_processing_total_s': sum((val(r, 'window_total_sec') for r in rows)), 'nominal_stride_frames': 11, 'observed_frame_interval_median_s': float(np.median(np.diff(ts)))})
    timing_groups = []
    for group in ['All', 'Straight', 'Curve', 'Orbit']:
        ws = [r for r in runtime_rows if group == 'All' or r['motion'] == group]
        sq = [r for r in interval_rows if group == 'All' or r['motion'] == group]
        process = np.array([r['processing_s'] for r in ws])
        timing_groups.append({'group': group, 'trajectories': len(sq), 'windows': len(ws), 'frames': sum((r['frames'] for r in sq)), 'nominal_time_fallback_trajectories': sum((r['time_basis'] != 'recorded_timestamp' for r in sq)), 'processing_mean_s': float(process.mean()), 'processing_P95_s': float(np.quantile(process, 0.95)), 'first_collection_mean_s': float(np.mean([r['first_window_collection_s'] for r in sq])), 'hypothetical_first_publish_mean_s': float(np.mean([r['hypothetical_first_window_publish_s'] for r in sq])), 'window_processing_s_per_frame': float(process.sum() / sum((r['frames'] for r in sq))), 'window_throughput_frames_per_s': float(sum((r['frames'] for r in sq)) / process.sum())})
    stage = read_csv(FULL / 'batch_runtime_stage_summary.csv', 'ScalLoc batch stage timing')
    stage_total = sum((float(r['total_sec']) for r in stage))
    write_csv('runtime_per_window.csv', runtime_rows)
    write_csv('runtime_per_sequence.csv', interval_rows)
    write_csv('runtime_summary.csv', timing_groups)
    report('S4_latency_results.md', 'S4：吞吐、窗口等待与输出延迟证据', '历史日志记录计算用时，没有真实在线publish时间戳。表内首次发布值是在按遥测时间到帧、串行窗口处理、每窗口计算结束立即发布的假设下重放所得估计；不是已测机载或在线端到端延迟。', timing_groups, [('group', '分组'), ('windows', '窗口数'), ('processing_mean_s', '窗口计算均值/s'), ('processing_P95_s', '窗口计算P95/s'), ('first_collection_mean_s', '首窗收集均值/s'), ('hypothetical_first_publish_mean_s', '假设首次发布均值/s'), ('window_processing_s_per_frame', '窗口计算s/帧'), ('window_throughput_frames_per_s', '窗口计算帧/s')], f'全部阶段计时总和为{stage_total:.3f}s，即{stage_total / expected_total:.6f}s/帧；这与仅窗口计算不同，均不包含真实传输/发布延迟。12帧、严格1Hz时收集跨度为11s。抽帧审计已验证216份SRT的28112个选择样本与1Hz目标网格差为0ms，这是选帧规则吻合，不是传感器同步精度。CSV显示date中发现{len(timestamp_anomalies)}处非递增时间戳，涉及的序列用标称1Hz估算且在CSV明确标记；异常原值见reference_timestamp_anomalies.csv。源码最终轨迹在全序列结束后序列化，不能以最终CSV证明逐窗在线可用性。需在本轮预检记录实际接收、开始、结束、首次发布和修订时间。')
    confirmation = CTX.data / 'core/author_protocol_confirmation.json'
    register(confirmation, 'author protocol confirmation')
    extraction_path = CTX.data / 'evidence/extraction_summary.json'
    register(extraction_path, 'archived extraction audit (not rerun here)')
    extraction = CTX.load_json(extraction_path)
    assert extraction['sequences'] == 216 and extraction['csv_rows'] == 28112 and (extraction['mismatched_rows'] == 0)
    gaps = [{'question': '参数选择与评估协议', 'evidence': '作者2026-12-09确认：所有参数在跑216条轨迹前已固定，实际直接评估全部216条，没有调参集', 'status': '按作者确认修正协议；旧稿27条调参的描述错误', 'action': '删除旧稿及回复中的27/189划分描述；报告固定参数下的216条评估，不再寻找不存在的27条名单'}, {'question': '本轮12条的含义', 'evidence': '本轮计划预先分层选择12条用于初始化/持续偏差/断锚压力测试', 'status': '12条是返修鲁棒性评估子集，不是历史调参集', 'action': '报告固定选样规则；不得把12条写成调参或训练集合'}, {'question': '四地点映射', 'evidence': '稿件声明四地点（两城市两乡村）；序列名含重复码S01/S02', 'status': '未找到序列→物理地点正式映射', 'action': '不把S01/S02当地点；暂不生成site-level CI'}, {'question': '地理独立性', 'evidence': '预先固定参数与物理地点隔离是不同问题；当前统计覆盖全部216条', 'status': '四地点身份/空间重叠尚未核实，未提供地点留出验证', 'action': '可说明参数预先固定；不能据此声称已完成跨地点独立泛化验证'}]
    write_csv('S3_independence_evidence.csv', gaps)
    report('S3_independence_results.md', 'S3：固定参数评估与地点独立性', '以作者2026-12-09明确确认的实际流程为准：窗口、关键帧、验证阈值等参数在运行216条轨迹前已固定，没有单独调参集。旧稿27条调参的文字是待修正错误，不是实验事实。该声明的证据类型为作者确认，见author_protocol_confirmation.json。', gaps, [('question', '问题'), ('evidence', '可核实证据'), ('status', '状态'), ('action', '处理')], 'dataset_manifest.csv保留216条的帧数、场景、光照、运动、标称高度/pitch、首帧坐标；调参身份标记为不适用（作者确认无调参集），site_id仍为UNVERIFIED。坐标可辅助核实地点，但不能自动替代原始地点定义。')
    quality = [{'question': 'GNSS/RTK真值精度', 'found': '全部216张遥测表含lat/lon及高度', 'gap': '没有RTK FIX/FLOAT、卫星数、HDOP/协方差或独立控制点误差', 'conclusion': '不能提供实测厘米级参考精度，也不能将厂商标称精度作为本数据精度'}, {'question': '抽帧与遥测字段对应', 'found': '216份SRT、28112行CSV逐字段核对：lat/lon/height/pitch/roll/yaw/date零不匹配；FrameCnt均从0开始，与顺序解码帧索引一致', 'gap': '这验证软件抽帧及字段传递，不是独立传感器精度测量', 'conclusion': '可据pipeline.py和extraction_audit/summary.json说明可复现抽帧协议'}, {'question': '采样与物理同步', 'found': f'1Hz目标网格与SRT选择样本差均0ms；CSV显示date检出{len(timestamp_anomalies)}处非递增', 'gap': '缺少曝光—遥测硬件同步/对时误差、GNSS与相机时延标定', 'conclusion': '0ms仅表示SRT采样网格匹配，不可表述为图像曝光和传感器物理同步误差为0'}, {'question': '相机—天线/云台标定', 'found': '遥测有pitch/roll/yaw；源码有固定相机内参', 'gap': '未找到lever-arm、boresight、外参标定报告及不确定度', 'conclusion': '需要作者采集/标定资料；不能补造外参精度'}, {'question': '航向参考定义', 'found': 'pipeline.py第301/353行将SRT gb_yaw写入CSV yaw；参考为云台/相机航向；28112行字段核对一致', 'gap': '未见独立证据确认真北/磁北基准及其测量误差', 'conclusion': '可明确参考是云台/相机航向，不应称独立机体yaw；北向基准与精度仍需设备/采集记录'}, {'question': '卫星—DSM物理配准', 'found': '稿件报告网格仿射最大坐标差0.11m', 'gap': '没有独立同名地标配准RMSE或检查点记录', 'conclusion': '0.11m只代表栅格坐标一致性，不是物理配准误差'}]
    write_csv('D1_reference_quality_evidence.csv', quality)
    intervals = np.array(raw_intervals)
    write_json('reference_timestamp_audit.json', {'sequences': len(sequences), 'frames': expected_total, 'header_variants': [{'columns': list(k), 'sequences': v} for k, v in field_sets.items()], 'frame_interval_s': {'min': float(intervals.min()), 'median': float(np.median(intervals)), 'p95': float(np.quantile(intervals, 0.95)), 'max': float(intervals.max())}, 'all_sequence_timestamps_strictly_increasing': not bool(timestamp_anomalies), 'nonincreasing_timestamp_pairs': timestamp_anomalies})
    report('D1_reference_quality_results.md', 'D1：真值、同步、标定与配准证据', f'审核216份原始Thermal_info.csv，共{expected_total}帧。相邻记录时间间隔中位数{np.median(intervals):.3f}s、P95 {np.quantile(intervals, 0.95):.3f}s；这描述采样时间，不等于同步精度。', quality, [('question', '问题'), ('found', '已有证据'), ('gap', '缺少证据'), ('conclusion', '可支持的结论')], '抽帧审计来源：../extraction_audit/summary.json、per_sequence.csv、per_sample.csv，复现代码../planar/audit_extraction.py；抽帧源码archived extraction pipeline。本轮没有新的独立地标测量，也没有访问遥测外的采集设备原始质量日志。资料缺口不能由推理统计补足。')
    CHECKS.extend([{'check': 'expected frames', 'value': expected_total}, {'check': 'expected trajectories', 'value': len(sequences)}, {'check': 'ScalLoc recomputed ME', 'value': all_summary[0]['ME_m']}, {'check': 'reference GT and frame keys matched', 'value': True}])
    assert abs(all_summary[0]['ME_m'] - 26.96914171634171) < 1e-08
    write_json('validation_checks.json', CHECKS)
    register(Path(__file__), 'reproducible analysis code')
    write_json('source_manifest.json', {'run_date_local': '2026-12-09', 'seed': SEED, 'bootstrap_repetitions': REPS, 'percentile_method': 'numpy.quantile linear', 'standard_deviation_ddof': 0, 'missing_policy': 'threshold denominator=all expected reference frames; ME over finite outputs with missing counts disclosed', 'sources': list(SOURCES.values()), 'remote_periodic_sources_imported': remote_manifest.exists()})
    write_json('results_bundle.json', {'summary': all_summary, 'paired_CI': differences, 'scene_lighting': scene_rows, 'anchor_summary': anchor_groups, 'runtime_summary': timing_groups, 'evidence_gaps': gaps, 'reference_quality': quality})
    print(json.dumps({'output': str(OUT), 'methods': list(methods), 'frames': expected_total, 'sequences': len(sequences), 'sources': len(SOURCES), 'stage_total_s': stage_total, 'reconciled_archived_metrics': len(reconciliation)}, ensure_ascii=False))
if __name__ == '__main__':
    main()
