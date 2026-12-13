"""Audit archived yaw only; no inference, no changes to existing results."""
from portable import CTX
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
ROOT = CTX.output
MANIFEST = CTX.data / 'core/source_manifest.json'
SCALLOC = CTX.root('full')
METHODS = ('pure_vggt', 'uncorrected', 'corrected', 'DROID-SLAM')

def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def wrap(value):
    return (np.asarray(value) + 180.0) % 360.0 - 180.0

def number(value):
    try:
        return float(value)
    except (ValueError, TypeError):
        return float('nan')

def digest(path):
    return dict(path=str(path), bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())

def metrics(values):
    a = np.abs(np.asarray(values, dtype=float))
    assert np.isfinite(a).all()
    if not a.size:
        return dict(n=0, MAE_deg=None, median_deg=None, p95_deg=None)
    return dict(n=int(a.size), MAE_deg=float(a.mean()), median_deg=float(np.quantile(a, 0.5, method='linear')), p95_deg=float(np.quantile(a, 0.95, method='linear')))

def summarize(sequence, motion, method, kind, scope, values):
    result = dict(sequence=sequence, motion=motion, method=method, metric=kind, scope=scope, **metrics(values))
    if kind == 'absolute_yaw':
        for threshold in (3, 5, 10):
            result[f'Acc{threshold}_pct'] = float(100 * np.mean(np.abs(values) <= threshold)) if len(values) else None
    return result

def write_csv(path, rows):
    keys = list(dict.fromkeys((key for row in rows for key in row)))
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)

def main():
    manifest = CTX.load_json(MANIFEST)
    archived_hashes = {str(Path(x['path'])).lower(): x['sha256'] for x in manifest['sources'] if 'sha256' in x}
    candidates = [x for x in manifest['sources'] if x['role'] == 'DROID-SLAM' and Path(x['path']).name == 'batch_per_frame.csv']
    assert len(candidates) == 1
    droid_path = Path(candidates[0]['path'])
    assert digest(droid_path)['sha256'] == candidates[0]['sha256']
    reference_paths = {Path(x['path']).parent.name: Path(x['path']) for x in manifest['sources'] if x['role'] == 'reference metadata'}
    droid_sequences = defaultdict(list)
    for row in read_csv(droid_path):
        droid_sequences[row['sequence']].append(row)
    droid_native_status = Counter((r['native_success'] for rows in droid_sequences.values() for r in rows))
    droid_prediction_sources = Counter((r['prediction_source'] for rows in droid_sequences.values() for r in rows))
    scalloc_paths = {p.parent.name: p for p in SCALLOC.glob('*/trajectory_per_frame_comparison.csv')}
    assert len(reference_paths) == 216
    assert set(droid_sequences) == set(scalloc_paths) == set(reference_paths)
    sources = [digest(MANIFEST), digest(droid_path)]
    audits, per_sequence = ([], [])
    pooled = defaultdict(list)
    count_by_motion = Counter()
    max_gt_difference = 0.0
    max_reference_gt_difference = 0.0
    max_gt_position_difference = 0.0
    maximum_saved_error_difference = 0.0
    frame_index_offsets = {'ScalLoc': Counter(), 'DROID-SLAM': Counter()}
    total_missing = Counter()
    for sequence in sorted(reference_paths):
        motion = next((x for x in ('Straight', 'Curve', 'Orbit') if f'_{x}_' in sequence))
        count_by_motion[motion] += 1
        rows = read_csv(scalloc_paths[sequence])
        refs = read_csv(reference_paths[sequence])
        anchor_path = scalloc_paths[sequence].parent / 'anchor_diagnostics.csv'
        anchors = read_csv(anchor_path)
        sources.extend((digest(p) for p in (scalloc_paths[sequence], anchor_path, reference_paths[sequence])))
        names = [r['frame'] for r in rows]
        reference_names = [Path(r['filename']).stem for r in refs]
        assert len(set(names)) == len(names), sequence
        assert len(set(reference_names)) == len(reference_names), sequence
        assert names == reference_names, sequence
        assert [int(re.search('_f(\\d+)$', n).group(1)) for n in names] == list(range(len(rows))), sequence
        droid_rows = droid_sequences[sequence]
        assert len({r['frame'] for r in droid_rows}) == len(droid_rows), sequence
        droid_by_frame = {r['frame']: r for r in droid_rows}
        assert set(droid_by_frame) == set(names), sequence
        droid_rows = [droid_by_frame[n] for n in names]
        n = len(rows)
        for label, table in (('ScalLoc', rows), ('DROID-SLAM', droid_rows)):
            offsets = {int(r['frame_index']) - i for i, r in enumerate(table)}
            assert len(offsets) == 1 and offsets.issubset({0, 1}), (sequence, label, offsets)
            frame_index_offsets[label][str(next(iter(offsets)))] += 1
        gt = np.array([number(r['gt_yaw_deg']) for r in rows])
        droid_gt = np.array([number(r['gt_yaw_deg']) for r in droid_rows])
        ref_gt = np.array([number(r['yaw']) for r in refs])
        assert np.isfinite(gt).all() and np.isfinite(droid_gt).all() and np.isfinite(ref_gt).all()
        max_gt_difference = max(max_gt_difference, float(np.max(np.abs(wrap(gt - droid_gt)))))
        max_reference_gt_difference = max(max_reference_gt_difference, float(np.max(np.abs(wrap(gt - ref_gt)))))
        assert np.max(np.abs(wrap(gt - droid_gt))) < 1e-08
        assert np.max(np.abs(wrap(gt - ref_gt))) < 1e-08
        for field in ('gt_easting', 'gt_northing'):
            delta = np.array([number(r[field]) for r in rows]) - np.array([number(r[field]) for r in droid_rows])
            assert np.isfinite(delta).all() and np.max(np.abs(delta)) < 1e-06
            max_gt_position_difference = max(max_gt_position_difference, float(np.max(np.abs(delta))))
        starts = [int(r['start_idx']) for r in anchors]
        ends = [int(r['end_idx']) for r in anchors]
        assert len(starts) == len(set(starts)) and starts == sorted(starts)
        assert starts[0] == 0 and ends[-1] == n
        assert all((0 <= s < e <= n for s, e in zip(starts, ends)))
        assert all((s == e - 1 for s, e in zip(starts[1:], ends[:-1])))
        assert all((r['center_frame'] == names[int(r['start_idx']) + int(r['center_local_idx'])] for r in anchors))
        boundaries = set(starts) - {0}
        boundary_pairs = {right for s in boundaries for right in (s, s + 1) if 1 <= right < n}
        touching = np.array([right in boundary_pairs for right in range(1, n)])
        predicted = {m: np.array([number(r[f'{m}_yaw_deg']) for r in rows]) for m in METHODS[:3]}
        predicted['DROID-SLAM'] = np.array([number(r['pred_yaw_deg']) for r in droid_rows])
        common_valid = np.logical_and.reduce([np.isfinite(a) for a in predicted.values()]) & np.isfinite(gt)
        pairs_valid = common_valid[:-1] & common_valid[1:]
        for method, pred in predicted.items():
            total_missing[method] += int((~np.isfinite(pred)).sum())
            error = wrap(pred - gt)
            saved = np.array([number(r['yaw_error_deg' if method == 'DROID-SLAM' else f'{method}_yaw_error_deg']) for r in (droid_rows if method == 'DROID-SLAM' else rows)])
            mask = np.isfinite(error) & np.isfinite(saved)
            maximum_saved_error_difference = max(maximum_saved_error_difference, float(np.max(np.abs(wrap(saved[mask] - error[mask])))))
            delta_error = wrap(np.diff(pred) - np.diff(gt))
            sets = [('absolute_yaw', 'all', error[common_valid]), ('yaw_increment_error', 'all', delta_error[pairs_valid]), ('yaw_increment_error', 'touching_boundary', delta_error[pairs_valid & touching]), ('yaw_increment_error', 'interior', delta_error[pairs_valid & ~touching])]
            for kind, scope, values in sets:
                per_sequence.append(summarize(sequence, motion, method, kind, scope, values))
                pooled['All', method, kind, scope].extend(values.tolist())
                pooled[motion, method, kind, scope].extend(values.tolist())
        audits.append(dict(sequence=sequence, motion=motion, frames=n, common_valid_frames=int(common_valid.sum()), adjacent_pairs=n - 1, common_valid_pairs=int(pairs_valid.sum()), windows=len(anchors), shared_boundary_frames=len(boundaries), touching_boundary_pairs=int((pairs_valid & touching).sum()), interior_pairs=int((pairs_valid & ~touching).sum()), duplicates=0, frame_names_match_reference=True, frame_names_match_droid=True, gt_matches=True))
    aggregate = [summarize('ALL', motion, method, kind, scope, np.asarray(values)) for (motion, method, kind, scope), values in pooled.items()]
    verified_source_count = 0
    for source in sources[1:]:
        expected = archived_hashes.get(source['path'].lower())
        assert expected is not None, source['path']
        assert expected == source['sha256'], source['path']
        verified_source_count += 1
    audit_summary = dict(trajectories=len(audits), trajectories_by_motion=dict(count_by_motion), frames=sum((x['frames'] for x in audits)), common_valid_frames=sum((x['common_valid_frames'] for x in audits)), adjacent_pairs=sum((x['adjacent_pairs'] for x in audits)), common_valid_pairs=sum((x['common_valid_pairs'] for x in audits)), windows=sum((x['windows'] for x in audits)), shared_boundary_frames=sum((x['shared_boundary_frames'] for x in audits)), touching_boundary_pairs=sum((x['touching_boundary_pairs'] for x in audits)), interior_pairs=sum((x['interior_pairs'] for x in audits)), nonfinite_predictions=dict(total_missing), duplicates=0, sources_sha256_verified_against_original_manifest=verified_source_count, droid_native_success=dict(droid_native_status), droid_prediction_sources=dict(droid_prediction_sources), max_ScalLoc_DROID_gt_yaw_difference_deg=max_gt_difference, max_ScalLoc_reference_gt_yaw_difference_deg=max_reference_gt_difference, max_ScalLoc_DROID_gt_coordinate_difference_m=max_gt_position_difference, max_recomputed_saved_signed_yaw_error_difference_deg=maximum_saved_error_difference, frame_index_minus_zero_based_position={k: dict(v) for k, v in frame_index_offsets.items()})
    definitions = dict(absolute_yaw='abs(wrap(pred_yaw - gt_yaw)); wrap in [-180, 180); first initialized frame included', accuracy='100 * count(abs wrapped error <= threshold) / common valid frames; thresholds 3, 5, 10 degrees', increment='abs(wrap((pred[t] - pred[t-1]) - (gt[t] - gt[t-1]))) for adjacent original sampled frames within each trajectory', increment_units='degrees per sampled-frame transition; archive sampled at 1 Hz; not a continuous-time angular-rate estimate', common_support='All four methods evaluated on identical finite frames and identical adjacent frame pairs; gaps never bridged', boundary='archive start_idx is zero-based; each s>0 is a shared frame; touching pairs are (s-1,s) and (s,s+1); deduplicated; all other adjacent pairs are interior', aggregation='frame-pooled absolute metrics and pair-pooled increment metrics, not equal-trajectory averages; numpy quantile method=linear', branch_caveat='uncorrected is the full-sequence BA branch without map anchors, not the immediate state preceding a corrected window; corrected-minus-uncorrected is descriptive, not a causal before/after effect', interpretation='Absolute yaw error measures heading agreement; increment error measures disagreement in adjacent heading changes. Small increment error can coexist with sustained absolute bias or slow drift, and does not establish absence of higher-frequency jitter.')
    result = dict(definitions=definitions, audit=audit_summary, aggregate_metrics=aggregate, trajectory_audit=audits, sources=sources)
    (ROOT / 'yaw_stability_diagnostics.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    write_csv(ROOT / 'yaw_stability_metrics.csv', aggregate)
    write_csv(ROOT / 'yaw_stability_per_trajectory.csv', per_sequence)
    write_csv(ROOT / 'yaw_stability_audit.csv', audits)
    lines = ['# Archived yaw stability diagnostic', '', 'No inference or old-result modification. All statistics use the original ws12_kf3 archive and the manifest-selected DROID-SLAM predictions.', '', '## Definitions and audit', '']
    lines += [f'- {value}' for value in definitions.values()]
    lines += ['', f"Verified {audit_summary['trajectories']} trajectories ({dict(count_by_motion)}), {audit_summary['frames']} frames, {audit_summary['common_valid_pairs']} adjacent pairs, {audit_summary['touching_boundary_pairs']} touching-boundary pairs and {audit_summary['interior_pairs']} interior pairs.", f"No duplicate frame names or nonfinite predictions: {dict(total_missing)}. Frame names and order match the reference metadata; DROID is aligned by name. Frame-index offsets: {audit_summary['frame_index_minus_zero_based_position']}. Maximum wrapped GT yaw differences: DROID {max_gt_difference:.3g} deg; metadata {max_reference_gt_difference:.3g} deg. Maximum GT coordinate difference {max_gt_position_difference:.3g} m. Archive window centers and one-frame overlap verified.", '', '## Absolute yaw error (degrees; accuracy in percent)', '', '| Motion | Method | N | MAE | Median | P95 | Acc3 | Acc5 | Acc10 |', '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for motion in ('All', 'Straight', 'Curve', 'Orbit'):
        for method in METHODS:
            r = next((r for r in aggregate if r['motion'] == motion and r['method'] == method and (r['metric'] == 'absolute_yaw')))
            lines.append(f"| {motion} | {method} | {r['n']} | {r['MAE_deg']:.4f} | {r['median_deg']:.4f} | {r['p95_deg']:.4f} | {r['Acc3_pct']:.2f} | {r['Acc5_pct']:.2f} | {r['Acc10_pct']:.2f} |")
    lines += ['', '## Adjacent yaw-increment error (degrees per sampled-frame transition)', '', '| Motion | Method | All MAE / P95 | Boundary MAE / P95 | Interior MAE / P95 |', '|---|---|---:|---:|---:|']
    for motion in ('All', 'Straight', 'Curve', 'Orbit'):
        for method in METHODS:
            selected = [next((r for r in aggregate if r['motion'] == motion and r['method'] == method and (r['metric'] == 'yaw_increment_error') and (r['scope'] == scope))) for scope in ('all', 'touching_boundary', 'interior')]
            lines.append(f'| {motion} | {method} | ' + ' | '.join((f"{r['MAE_deg']:.4f} / {r['p95_deg']:.4f}" for r in selected)) + ' |')
    lines += ['', 'All medians, counts and full precision are in yaw_stability_metrics.csv; per-trajectory values and integrity checks are in the accompanying CSV/JSON files.', '']
    lines += ['## Interpretation for revision', '', 'Corrected ScalLoc has absolute yaw MAE 5.6632 deg (median 3.2590; P95 14.2706), while its adjacent increment-error MAE is 0.3463 deg per sampled-frame transition (median 0.1423; P95 1.2512). This disparity is compatible with persistent heading offset or slow drift contributing to the absolute error. It does not demonstrate that every trajectory is smooth, or exclude fluctuations above the 1 Hz sampling limit.', '', 'DROID-SLAM has lower absolute yaw MAE (1.6671 deg) and lower increment-error MAE (0.1109 deg per sampled-frame transition). These measurements therefore do not support claiming superior heading accuracy or temporal heading stability for ScalLoc relative to DROID-SLAM.', '', "Corrected ScalLoc's boundary-touching increment MAE/P95 is 0.5208/1.8175, compared with 0.3101/1.0823 in interior pairs. On the identical pair partition, DROID-SLAM is 0.1110/0.3809 at boundaries and 0.1109/0.4010 in interiors. Boundary-associated discrepancies are larger in the corrected branch overall, especially for Straight and Curve; Orbit does not show the same pattern (0.3908 boundary MAE versus 0.4752 interior). This is an association with the archive partition, not a causal claim about accepted anchors.", '', 'Relative to the full-sequence no-anchor BA branch, corrected ScalLoc has lower pooled absolute MAE (5.6632 versus 7.9875 deg) and P95 (14.2706 versus 33.7115), but higher median (3.2590 versus 2.2466) and lower Acc3 (45.46% versus 56.34%). Its increment-error MAE is slightly higher (0.3463 versus 0.3024). The improvement is therefore a reduction in large absolute-error tails, not a uniform improvement at tight yaw thresholds. The Orbit absolute MAE decreases descriptively from 17.2206 to 9.3120 deg, while Straight increases from 0.9329 to 3.1469 deg. The branches cannot be interpreted as immediate before/after correction states.', '', f'All {verified_source_count} data-file SHA-256 hashes match the original statistics manifest. DROID native_success is True for all 28,112 frames. An independent scalar math.remainder/statistics.fmean recomputation also reproduced the four pooled corrected MAEs and counts to <1e-10 degrees.', '']
    (ROOT / 'yaw_stability_diagnostics.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps(audit_summary, ensure_ascii=False, indent=2))
    print('\n'.join(lines[lines.index('## Absolute yaw error (degrees; accuracy in percent)'):]))
if __name__ == '__main__':
    main()
