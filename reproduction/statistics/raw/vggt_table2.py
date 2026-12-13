"""Read-only audit of archived VGGT-SLAM data; writes only table2_* audit files."""
from portable import CTX
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from pyproj import Transformer
OUT = CTX.output
STATS = CTX.data / 'core'
BASE = CTX.root('vggt_baseline').parent
ROOT = CTX.root('vggt_baseline')
MANIFEST = STATS / 'source_manifest.json'
manifest = CTX.load_json(MANIFEST)
sources = {x['path']: x for x in manifest['sources']}
batch_path = ROOT / 'batch_per_frame.csv'

def read_csv(path):
    return pd.read_csv(path, float_precision='round_trip', keep_default_na=False)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def wrap(value):
    return (value + 180.0) % 360.0 - 180.0

def metrics(e, y):
    return {'count': len(e), 'ME_m': float(np.mean(e)), 'SD_ddof0_m': float(np.std(e, ddof=0)), 'MedE_m': float(np.median(e)), 'position_counts_le': {str(t): int(np.count_nonzero(e <= t)) for t in (5, 10, 20)}, 'position_percent_le': {str(t): float(np.mean(e <= t) * 100) for t in (5, 10, 20)}, 'yaw_counts_abs_le': {str(t): int(np.count_nonzero(np.abs(y) <= t)) for t in (3, 5, 10)}, 'yaw_percent_abs_le': {str(t): float(np.mean(np.abs(y) <= t) * 100) for t in (3, 5, 10)}}
batch = read_csv(batch_path)
refs = {Path(x['path']).parent.name: Path(x['path']) for x in manifest['sources'] if x['role'] == 'reference metadata'}
groups = dict(tuple(batch.groupby('sequence', sort=True)))
per_seq = []
issues = []
config_keys = ('protocol', 'submap_size', 'scale_window_size', 'fixed_first_window_scale', 'first_window_sim2_anchor', 'anchor_frame_count', 'anchor_crop_size_px', 'max_loops', 'graph_backend', 'native_sequence_failure')
configs = {k: Counter() for k in config_keys}
anchor_status = Counter()
anchor_reasons = Counter()
height_status = Counter()
prediction_sources = Counter(batch.prediction_source)
anchor_file_metadata_mismatch = []
reference_hash_mismatches = []
per_frame_differences = []
all_position, all_yaw = ([], [])
max_diffs = Counter()
frame_lengths = Counter()
log_stats = Counter()
file_hashes = []
first_frame_errors = []
for sequence in sorted(set(groups) | set(refs)):
    if sequence not in groups or sequence not in refs:
        issues.append({'sequence': sequence, 'type': 'missing_sequence', 'batch': sequence in groups, 'reference': sequence in refs})
        continue
    df = groups[sequence].sort_values('frame_index').reset_index(drop=True)
    ref = read_csv(refs[sequence])
    ref_hash = sha(refs[sequence])
    if ref_hash != sources[str(refs[sequence])]['sha256']:
        reference_hash_mismatches.append(sequence)
    expected_frames = ref.filename.map(lambda f: Path(f).stem).tolist()
    observed_frames = df.frame.tolist()
    missing = sorted(set(expected_frames) - set(observed_frames))
    extra = sorted(set(observed_frames) - set(expected_frames))
    duplicate_frames = int(df.duplicated('frame').sum())
    duplicate_indices = int(df.duplicated('frame_index').sum())
    if missing or extra or duplicate_frames or duplicate_indices or (expected_frames != observed_frames):
        issues.append({'sequence': sequence, 'type': 'frame_mismatch', 'missing': missing, 'extra': extra, 'duplicate_frames': duplicate_frames, 'duplicate_indices': duplicate_indices, 'same_order': expected_frames == observed_frames})
    assert expected_frames == observed_frames, sequence
    zone = int((float(ref.lon.iloc[0]) + 180) // 6) + 1
    epsg = (32600 if float(ref.lat.iloc[0]) >= 0 else 32700) + zone
    transformer = Transformer.from_crs('EPSG:4326', f'EPSG:{epsg}', always_xy=True)
    gt_e, gt_n = transformer.transform(ref.lon.to_numpy(float), ref.lat.to_numpy(float))
    gt_y = wrap(ref.yaw.to_numpy(float))
    e = np.hypot(df.pred_easting.to_numpy(float) - gt_e, df.pred_northing.to_numpy(float) - gt_n)
    y = wrap(df.pred_yaw_deg.to_numpy(float) - gt_y)
    all_position.extend(e)
    all_yaw.extend(y)
    diffs = {'gt_easting_m': np.abs(df.gt_easting.to_numpy(float) - gt_e), 'gt_northing_m': np.abs(df.gt_northing.to_numpy(float) - gt_n), 'gt_yaw_deg': np.abs(wrap(df.gt_yaw_deg.to_numpy(float) - gt_y)), 'position_error_m': np.abs(df.position_error_m.to_numpy(float) - e), 'yaw_error_deg': np.abs(df.yaw_error_deg.to_numpy(float) - y), 'delta_east_m': np.abs(df.delta_east_m.to_numpy(float) - (df.pred_easting.to_numpy(float) - gt_e)), 'delta_north_m': np.abs(df.delta_north_m.to_numpy(float) - (df.pred_northing.to_numpy(float) - gt_n))}
    for k, values in diffs.items():
        max_diffs[k] = max(max_diffs[k], float(np.max(values)))
    for fname in ('trajectory.csv', 'trajectory_per_frame.csv'):
        p = ROOT / sequence / fname
        local = read_csv(p).sort_values('frame_index').reset_index(drop=True)
        if local.shape != df.shape or local.columns.tolist() != df.columns.tolist():
            per_frame_differences.append({'sequence': sequence, 'file': fname, 'type': 'shape_or_columns'})
            continue
        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]) and pd.api.types.is_numeric_dtype(local[col]):
                if not np.allclose(df[col].to_numpy(float), local[col].to_numpy(float), atol=1e-09, rtol=1e-12, equal_nan=True):
                    per_frame_differences.append({'sequence': sequence, 'file': fname, 'column': col})
            elif not df[col].equals(local[col]):
                per_frame_differences.append({'sequence': sequence, 'file': fname, 'column': col})
    seq_dir = ROOT / sequence
    seq_meta = CTX.load_json(seq_dir / 'sequence_metrics.json')
    meta = seq_meta['metadata']
    anchor = CTX.load_json(seq_dir / 'first_window_sim2_anchor.json')
    height = CTX.load_json(seq_dir / 'first_window_metric_scale.json')
    for k in config_keys:
        configs[k][json.dumps(meta.get(k, '<MISSING>'))] += 1
    anchor_status[str(anchor.get('accepted'))] += 1
    anchor_reasons[str(anchor.get('reason', ''))] += 1
    height_status[str(height.get('accepted'))] += 1
    if anchor != meta['first_window_metric_scale']['map_sim2'] or height != meta['first_window_metric_scale']['height_scale']:
        anchor_file_metadata_mismatch.append(sequence)
    text = (seq_dir / 'native_stdout.log').read_text(encoding='utf-8-sig')
    windows = []
    for line in text.splitlines():
        if line.startswith("['"):
            ids = [int(x) for x in re.findall('_T_f(\\d+)\\.JPG', line)]
            if ids:
                windows.append(ids)
    flattened = [x for i, w in enumerate(windows) for x in (w if i == 0 else w[1:])]
    overlapping = all((windows[i - 1][-1] == windows[i][0] for i in range(1, len(windows))))
    contiguous = all((w == list(range(w[0], w[-1] + 1)) for w in windows))
    log_stats['sequences'] += 1
    log_stats['first_window_size_10'] += bool(windows and len(windows[0]) == 10)
    log_stats['one_frame_boundary_overlap'] += overlapping
    log_stats['windows_contiguous'] += contiguous
    log_stats['all_expected_frames_covered_once_after_dedup_overlap'] += flattened == list(range(len(ref)))
    log_stats['reused_preloaded_vggt'] += 'Reusing preloaded VGGT model' in text
    log_stats['total_windows'] += len(windows)
    log_stats['fixed_inter_submap_scale_messages'] += text.count('using fixed inter-submap scale factor 1.0')
    native_lines = (seq_dir / 'native_poses.txt').read_text().splitlines()
    native_rows = [x for x in native_lines if x.strip() and (not x.startswith('#'))]
    native = np.asarray([[float(v) for v in row.split()] for row in native_rows])
    native_ids = native[:, 0].astype(int)
    native_counts = Counter(native_ids.tolist())
    native_duplicates = sorted((k for k, v in native_counts.items() if v > 1))
    native_duplicate_max_difference = max((float(np.max(np.abs(native[native_ids == k, 1:] - native[native_ids == k, 1:][0]))) for k in native_duplicates), default=0.0)
    native_expected_boundary_duplicates = [w[0] for w in windows[1:]]
    frame_lengths[len(df)] += 1
    first_frame_errors.append({'sequence': sequence, 'position_error_m': float(e[0]), 'yaw_error_deg': float(y[0])})
    per_seq.append({'sequence': sequence, 'expected_frames': len(ref), 'observed_frames': len(df), 'native_pose_rows': len(native_rows), 'native_unique_frame_ids': len(native_counts), 'native_unique_frame_ids_cover_reference': sorted(native_counts) == list(range(len(ref))), 'native_duplicate_frame_ids': native_duplicates, 'native_duplicates_match_window_boundaries': native_duplicates == native_expected_boundary_duplicates, 'native_row_count_equals_frames_plus_overlap': len(native_rows) == len(ref) + len(windows) - 1, 'native_duplicate_max_pose_difference': native_duplicate_max_difference, 'missing_frames': len(missing), 'extra_frames': len(extra), 'duplicate_frames': duplicate_frames, 'duplicate_indices': duplicate_indices, 'contiguous_frame_indices': df.frame_index.tolist() == list(range(len(ref))), 'metrics': metrics(e, y), 'max_field_differences': {k: float(np.max(v)) for k, v in diffs.items()}, 'map_sim2_accepted': anchor.get('accepted'), 'map_sim2_reason': anchor.get('reason'), 'map_sim2_selected_frame_ids': anchor.get('selected_frame_ids'), 'map_sim2_usable_anchor_count': anchor.get('usable_anchor_count'), 'height_scale_accepted': height.get('accepted'), 'map_anchor_records': [{k: a.get(k) for k in ('frame_index', 'source', 'accepted')} for a in anchor.get('anchors', [])], 'window_sizes': [len(w) for w in windows], 'fixed_inter_submap_scale_messages': text.count('using fixed inter-submap scale factor 1.0'), 'window_boundary_one_overlap': overlapping, 'window_frame_coverage': flattened == list(range(len(ref))), 'reference_path': str(refs[sequence]), 'sequence_metrics_path': str(seq_dir / 'sequence_metrics.json'), 'anchor_path': str(seq_dir / 'first_window_sim2_anchor.json')})
e = np.asarray(all_position)
y = np.asarray(all_yaw)
for p in (batch_path, ROOT / 'batch_metrics_summary.csv'):
    file_hashes.append({'path': str(p), 'sha256': sha(p), 'matches_manifest': sha(p) == sources[str(p)]['sha256']})
report = {'audit_date': '2026-12-10', 'operation': 'read-only archived outputs, no inference', 'source_manifest': str(MANIFEST), 'archive_root': str(BASE), 'source_files': file_hashes, 'definition': {'position': 'hypot(pred_easting - ref_utm_easting, pred_northing - ref_utm_northing)', 'yaw': 'wrap_to_[-180,180)(pred_yaw - ref_yaw)', 'reference': 'Thermal_info.csv lon/lat transformed WGS84 to first-frame UTM zone per sequence using pyproj', 'aggregation': 'all frames micro average, threshold comparison <=, SD ddof=0'}, 'coverage': {'reference_sequence_count': len(refs), 'observed_sequence_count': len(groups), 'expected_frames': sum((x['expected_frames'] for x in per_seq)), 'observed_rows': len(batch), 'duplicate_sequence_frame': int(batch.duplicated(['sequence', 'frame']).sum()), 'duplicate_sequence_frame_index': int(batch.duplicated(['sequence', 'frame_index']).sum()), 'all_frame_indices_contiguous': all((x['contiguous_frame_indices'] for x in per_seq)), 'native_pose_total_rows_before_overlap_deduplication': sum((x['native_pose_rows'] for x in per_seq)), 'all_native_unique_frame_ids_cover_reference': all((x['native_unique_frame_ids_cover_reference'] for x in per_seq)), 'all_native_duplicates_match_window_boundaries': all((x['native_duplicates_match_window_boundaries'] for x in per_seq)), 'all_native_row_counts_equal_frames_plus_overlap': all((x['native_row_count_equals_frames_plus_overlap'] for x in per_seq)), 'native_duplicate_max_pose_difference': max((x['native_duplicate_max_pose_difference'] for x in per_seq)), 'all_numeric_positions_yaws_finite': bool(np.isfinite(e).all() and np.isfinite(y).all()), 'all_native_success': bool(batch.native_success.all()), 'issues': issues, 'frame_count_min': min(frame_lengths), 'frame_count_max': max(frame_lengths), 'frame_length_distribution': dict(sorted(frame_lengths.items()))}, 'recomputed_from_coordinates': metrics(e, y), 'recomputed_from_archived_errors': metrics(batch.position_error_m.to_numpy(float), batch.yaw_error_deg.to_numpy(float)), 'max_abs_differences_vs_original_reference': dict(max_diffs), 'per_trajectory_csv_differences': per_frame_differences, 'reference_manifest_hash_mismatches': reference_hash_mismatches, 'metadata_distributions': {k: dict(v) for k, v in configs.items()}, 'first_window_map_sim2_accepted': dict(anchor_status), 'first_window_map_sim2_reasons': dict(anchor_reasons), 'first_window_height_scale_accepted': dict(height_status), 'anchor_file_metadata_mismatch': anchor_file_metadata_mismatch, 'prediction_sources': dict(prediction_sources), 'log_statistics': dict(log_stats), 'first_frame_max_position_error_m': max((x['position_error_m'] for x in first_frame_errors)), 'first_frame_max_abs_yaw_error_deg': max((abs(x['yaw_error_deg']) for x in first_frame_errors)), 'limitations': ['Archived runtime source commit/hash not recorded by inspected sequence metadata.', 'Logged window/overlap/scale observations do not establish equivalence to official upstream VGGT-SLAM.', 'The inspected source data are the provided thermal metadata references, not independent survey truth.'], 'per_sequence': per_seq}
OUT.mkdir(parents=True, exist_ok=True)
(OUT / 'table2_recomputed_audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps({k: v for k, v in report.items() if k not in ('per_sequence',)}, ensure_ascii=False, indent=2))
