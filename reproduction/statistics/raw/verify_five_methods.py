"""Independently re-score five archived methods for Reviewer 2, Comment 7.

No inference, network, or old-file writes. Every accuracy denominator includes
all reference frames, including archived fallback predictions. Median and SD
are computed from pooled frame errors, never from trajectory summary averages.
"""
from __future__ import annotations
from portable import CTX
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from pyproj import Transformer
OUT = CTX.output
EXPERIMENT_ROOT = CTX.root('revision')
STATS = CTX.data / 'core'
ROOT = CTX.root('scalloc')
FULL = CTX.root('full')
DATA = CTX.root('dataset')
TEX = CTX.data / 'five/overall_metrics.csv'
PLANAR = CTX.root('planar')
METHODS = ('OrthoTrack', 'DROID-SLAM', 'DROID-SLAM-C', 'Planar-H', 'ScalLoc')
DISPLAY = {'OrthoTrack': 'OrthoTrack', 'DROID-SLAM': 'DROID-SLAM (S)', 'DROID-SLAM-C': 'DROID-SLAM (R)', 'Planar-H': 'MINIMA_RoMa + Homography', 'ScalLoc': 'ScalLoc'}
GROUPS = {'Urban-Day': 6910, 'Urban-Night': 6799, 'Rural-Day': 7121, 'Rural-Night': 7282}
PATTERN = re.compile('^(Urban|Rural)_(Day|Night)_(Straight|Curve|Orbit)_H\\d+_P\\d+_S\\d+$')
FIELDS = ('ME_m', 'SD_m', 'MedE_m', 'pos_acc5_pct', 'pos_acc10_pct', 'pos_acc20_pct', 'yaw_acc3_pct', 'yaw_acc5_pct', 'yaw_acc10_pct')

def framekey(name):
    return Path(str(name).replace('\\', '/')).stem

def wrap(angle):
    return (angle + 180.0) % 360.0 - 180.0

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

def write_csv(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def score(method, group, keys, predictions):
    rows = [predictions[k] for k in keys]
    p = np.asarray([r[0] for r in rows], dtype=float)
    y = np.asarray([r[1] for r in rows], dtype=float)
    assert np.isfinite(p).all() and np.isfinite(y).all()
    n = len(keys)
    result = {'method': method, 'display_name': DISPLAY[method], 'group': group, 'trajectories': len(set((k[0] for k in keys))), 'expected_frames': n, 'position_frames': n, 'yaw_frames': n, 'missing_position': 0, 'missing_yaw': 0, 'ME_m': float(p.mean()), 'SD_m': float(p.std(ddof=0)), 'MedE_m': float(np.median(p)), **{f'pos_acc{t}_pct': 100 * int(np.count_nonzero(p <= t)) / n for t in (5, 10, 20)}, **{f'yaw_acc{t}_pct': 100 * int(np.count_nonzero(y <= t)) / n for t in (3, 5, 10)}}
    return result

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest_path = STATS / 'source_manifest.json'
    manifest = CTX.load_json(manifest_path)
    registered = {str(Path(x['path']).resolve()).lower(): x for x in manifest['sources']}
    planar_manifest_path = CTX.data / 'evidence/e1_input_manifest.json'
    planar_manifest = CTX.load_json(planar_manifest_path)
    registered.update({str(Path(x['path']).resolve()).lower(): x for x in planar_manifest['files']})
    sources = []

    def source(path, role):
        path = Path(path).resolve()
        key = str(path).lower()
        expected = registered[key]
        digest = sha256(path)
        assert digest == expected['sha256'], f'Source changed: {path}'
        sources.append({'path': str(path), 'role': role, 'bytes': path.stat().st_size, 'sha256': digest, 'matches_manifest': True})
        return read_csv(path) if path.suffix.lower() == '.csv' else CTX.load_json(path)
    sequences = sorted((p.name for p in FULL.iterdir() if p.is_dir() and PATTERN.fullmatch(p.name)))
    assert len(sequences) == 216
    projector = Transformer.from_crs('EPSG:4326', 'EPSG:32649', always_xy=True)
    reference, ground, group_keys = ({}, {}, defaultdict(list))
    predictions = {m: {} for m in METHODS}
    maxima = Counter()
    audit_rows = []
    for sequence in sequences:
        metadata = source(DATA / sequence / 'Thermal_info.csv', 'reference metadata')
        names = [framekey(r['filename']) for r in metadata]
        assert len(names) == len(set(names))
        ground[sequence] = names
        scene, lighting, motion = PATTERN.fullmatch(sequence).groups()
        group = scene + '-' + lighting
        xy = np.asarray(projector.transform([float(r['lon']) for r in metadata], [float(r['lat']) for r in metadata])).T
        raw = source(FULL / sequence / 'trajectory_per_frame_comparison.csv', 'ScalLoc')
        mapped = {framekey(r['frame']): r for r in raw}
        assert len(mapped) == len(raw) and set(mapped) == set(names)
        for idx, (name, meta) in enumerate(zip(names, metadata)):
            row = mapped[name]
            key = (sequence, name)
            gt = np.asarray([float(row[k]) for k in ('gt_easting', 'gt_northing', 'gt_yaw_deg')])
            gt_xy_diff = float(np.max(np.abs(gt[:2] - xy[idx])))
            gt_yaw_diff = abs(wrap(gt[2] - float(meta['yaw'])))
            maxima['metadata_gt_xy_difference_m'] = max(maxima['metadata_gt_xy_difference_m'], gt_xy_diff)
            maxima['metadata_gt_yaw_difference_deg'] = max(maxima['metadata_gt_yaw_difference_deg'], gt_yaw_diff)
            assert gt_xy_diff < 1e-05 and gt_yaw_diff < 1e-07
            reference[key] = gt
            p = math.hypot(float(row['corrected_easting']) - gt[0], float(row['corrected_northing']) - gt[1])
            y = abs(wrap(float(row['corrected_yaw_deg']) - gt[2]))
            dp, dy = (abs(p - float(row['corrected_position_error_m'])), abs(y - abs(float(row['corrected_yaw_error_deg']))))
            maxima['ScalLoc_stored_position_error_difference_m'] = max(maxima['ScalLoc_stored_position_error_difference_m'], dp)
            maxima['ScalLoc_stored_yaw_error_difference_deg'] = max(maxima['ScalLoc_stored_yaw_error_difference_deg'], dy)
            assert dp < 1e-05 and dy < 1e-07
            predictions['ScalLoc'][key] = (p, y)
            group_keys[group].append(key)
        audit_rows.append({'sequence': sequence, 'scene': scene, 'lighting': lighting, 'motion': motion, 'frames': len(names), 'frame_sets_equal': True})
    assert len(reference) == 28112
    assert {g: len(k) for g, k in group_keys.items()} == GROUPS
    assert all((len(set((k[0] for k in keys))) == 54 for keys in group_keys.values()))
    imported = {r['method']: STATS / r['path'] for r in CTX.load_json(STATS / 'remote_sources.json')}
    external = {'OrthoTrack': ROOT / 'Other_methods/logs/Orthotrack/experiments/full_gate_fix_20260822/OrthoTrack/batch_per_frame.csv', 'DROID-SLAM': ROOT / 'Other_methods/logs/DROID-SLAM/DROID-SLAM-Mono/batch_per_frame.csv', 'DROID-SLAM-C': imported['DROID-SLAM-C']}
    native_counts = {}
    planar_native = Counter()
    assert sorted((p.name for p in PLANAR.iterdir() if p.is_dir() and PATTERN.fullmatch(p.name))) == sequences
    for sequence in sequences:
        raw = source(PLANAR / sequence / 'trajectory_per_frame_comparison.csv', 'Planar-H')
        marker = source(PLANAR / sequence / 'revision_completed.json', 'Planar-H completion')
        assert marker['sequence'] == sequence and (not marker['pilot_truncated'])
        assert marker['expected_images'] == marker['frames'] == len(ground[sequence])
        assert marker['inference_exceptions'] == 0
        mapped = {framekey(r['frame']): r for r in raw}
        assert len(mapped) == len(raw) and set(mapped) == set(ground[sequence])
        n_accepted = 0
        for idx, name in enumerate(ground[sequence]):
            row = mapped[name]
            assert int(row['frame_index']) == idx
            key = (sequence, name)
            gt = reference[key]
            diff = max(abs(float(row['gt_easting']) - gt[0]), abs(float(row['gt_northing']) - gt[1]))
            ydiff = abs(wrap(float(row['gt_yaw_deg']) - gt[2]))
            maxima['Planar-H_gt_xy_difference_m'] = max(maxima['Planar-H_gt_xy_difference_m'], diff)
            maxima['Planar-H_gt_yaw_difference_deg'] = max(maxima['Planar-H_gt_yaw_difference_deg'], ydiff)
            assert diff < 1e-05 and ydiff < 1e-07
            p = math.hypot(float(row['corrected_easting']) - gt[0], float(row['corrected_northing']) - gt[1])
            y = abs(wrap(float(row['corrected_yaw_deg']) - gt[2]))
            dp, dy = (abs(p - float(row['corrected_position_error_m'])), abs(y - abs(float(row['corrected_yaw_error_deg']))))
            maxima['Planar-H_stored_position_error_difference_m'] = max(maxima['Planar-H_stored_position_error_difference_m'], dp)
            maxima['Planar-H_stored_yaw_error_difference_deg'] = max(maxima['Planar-H_stored_yaw_error_difference_deg'], dy)
            assert dp < 1e-05 and dy < 1e-07 and math.isfinite(p) and math.isfinite(y)
            predictions['Planar-H'][key] = (p, y)
            initialized = row['initialized'].lower() == 'true'
            accepted = row['anchor_accepted'].lower() == 'true'
            assert initialized == (idx == 0)
            if idx == 0:
                planar_native['initialized'] += 1
            else:
                planar_native['accepted' if accepted else 'fallback'] += 1
                n_accepted += int(accepted)
        assert n_accepted == marker['accepted_matches']
        assert marker['failed_matches'] == marker['match_calls'] - n_accepted
    native_counts['Planar-H'] = dict(planar_native)
    for method, path in external.items():
        raw = source(path, method)
        mapped = {(r['sequence'], framekey(r['frame'])): r for r in raw}
        assert len(mapped) == len(raw) and set(mapped) == set(reference)
        native = Counter()
        for key, gt in reference.items():
            row = mapped[key]
            seq = key[0]
            scene, lighting, motion = PATTERN.fullmatch(seq).groups()
            assert (row['scene'], row['lighting'], row['motion']) == (scene, lighting, motion)
            diff = max(abs(float(row['gt_easting']) - gt[0]), abs(float(row['gt_northing']) - gt[1]))
            ydiff = abs(wrap(float(row['gt_yaw_deg']) - gt[2]))
            maxima[method + '_gt_xy_difference_m'] = max(maxima[method + '_gt_xy_difference_m'], diff)
            maxima[method + '_gt_yaw_difference_deg'] = max(maxima[method + '_gt_yaw_difference_deg'], ydiff)
            assert diff < 1e-05 and ydiff < 1e-07
            p = math.hypot(float(row['pred_easting']) - gt[0], float(row['pred_northing']) - gt[1])
            y = abs(wrap(float(row['pred_yaw_deg']) - gt[2]))
            dp, dy = (abs(p - float(row['position_error_m'])), abs(y - abs(float(row['yaw_error_deg']))))
            maxima[method + '_stored_position_error_difference_m'] = max(maxima[method + '_stored_position_error_difference_m'], dp)
            maxima[method + '_stored_yaw_error_difference_deg'] = max(maxima[method + '_stored_yaw_error_difference_deg'], dy)
            assert dp < 1e-05 and dy < 1e-07
            assert math.isfinite(p) and math.isfinite(y)
            predictions[method][key] = (p, y)
            native['native_success_' + str(row['native_success']).lower()] += 1
            native['source:' + row['prediction_source']] += 1
        native_counts[method] = dict(native)
    selected = [score(method, group, group_keys[group], predictions[method]) for group in GROUPS for method in METHODS]
    overall = [score(method, 'All', list(reference), predictions[method]) for method in METHODS]
    existing_groups = {(r['method'], r['group']): r for r in read_csv(STATS / 'scene_lighting_metrics.csv')}
    existing_overall = {r['method']: r for r in read_csv(STATS / 'all_methods_summary.csv')}
    max_summary_difference = 0.0
    for row in selected + overall:
        if row['method'] == 'Planar-H':
            continue
        old = existing_overall[row['method']] if row['group'] == 'All' else existing_groups[row['method'], row['group']]
        for field in FIELDS:
            difference = abs(row[field] - float(old[field]))
            max_summary_difference = max(max_summary_difference, difference)
            assert difference < 1e-07, (row['method'], row['group'], field, difference)
            assert f'{row[field]:.2f}' == f'{float(old[field]):.2f}'
        for field in ('trajectories', 'expected_frames', 'position_frames', 'yaw_frames', 'missing_position', 'missing_yaw'):
            assert row[field] == int(old[field])
    expected_table = {r['method']: r for r in read_csv(TEX)}
    table_checks = []
    for row in overall:
        old = expected_table[row['method']]
        for field in FIELDS:
            assert abs(row[field] - float(old[field])) < 1e-07, (row['method'], field)
        table_checks.append({'method': row['method'], 'archived_nine_metrics_match': True})
    audit = {'status': 'passed', 'inference_run': False, 'network_used': False, 'methods': list(METHODS), 'trajectories_per_method': 216, 'frames_per_method': 28112, 'group_frames': GROUPS, 'group_trajectories': 54, 'source_manifest': str(manifest_path), 'source_manifest_sha256': sha256(manifest_path), 'planar_source_manifest': str(planar_manifest_path), 'planar_source_manifest_sha256': sha256(planar_manifest_path), 'verified_source_count': len(sources), 'source_hash_mismatches': 0, 'duplicate_frames': 0, 'missing_frames': 0, 'nonfinite_outputs': 0, 'definitions': {'position': 'hypot(pred_easting-gt_easting,pred_northing-gt_northing)', 'yaw': 'abs(wrap(pred_yaw-gt_yaw)) in [0,180] degrees', 'accuracy': 'count(error<=threshold)/all expected reference frames; initialized and fallback frames retained', 'SD_ddof': 0, 'aggregation': 'pooled per-frame errors within each group; no trajectory-summary averaging', 'rounding': 'format original full-precision floating values to two decimals only once'}, 'max_differences': dict(maxima), 'max_existing_summary_difference': max_summary_difference, 'native_success_and_prediction_sources': native_counts, 'table2_source': str(TEX), 'table2_source_sha256': sha256(TEX), 'table2_checks': table_checks, 'sources': sources}
    write_csv('group_metrics.csv', selected)
    write_csv('overall_metrics.csv', overall)
    write_csv('trajectory_coverage.csv', audit_rows)
    (OUT / 'audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: audit[k] for k in ('status', 'trajectories_per_method', 'frames_per_method', 'group_frames', 'verified_source_count', 'max_existing_summary_difference', 'table2_checks')}, indent=2))
    for row in selected:
        print(f"{row['group']:12} {row['method']:14} ME={row['ME_m']:.2f} SD={row['SD_m']:.2f} MedE={row['MedE_m']:.2f} Pos20={row['pos_acc20_pct']:.2f} Yaw10={row['yaw_acc10_pct']:.2f}")
if __name__ == '__main__':
    main()
