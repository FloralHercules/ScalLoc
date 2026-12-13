"""Pure perturbations and evaluation-only audit hooks for the patched pipeline."""
import json
import math
from datetime import datetime, date, time as datetime_time
from pathlib import Path

_states = {}


def apply_initial_prior(e, n, initial, config):
    prior = dict(initial)
    angle = math.radians(float(config.get('position_bearing_deg', 0)))
    distance = float(config.get('initial_position_m', 0))
    e = float(e) + distance * math.cos(angle)
    n = float(n) + distance * math.sin(angle)
    prior['yaw'] = (float(prior['yaw']) + float(config.get('initial_yaw_deg', 0)) + 180) % 360 - 180
    old_height = float(prior['rel_height'])
    prior['rel_height'] = old_height * (1 + float(config.get('initial_height_fraction', 0))) * (1 + float(config.get('height_bias_fraction', 0)))
    prior['abs_height'] = float(prior['abs_height']) + prior['rel_height'] - old_height
    prior['pitch'] = float(prior['pitch']) + float(config.get('pitch_bias_deg', 0))
    if prior['rel_height'] <= 0:
        raise ValueError('Nonpositive perturbed initialization height')
    return e, n, prior


def apply_frame_bias(pitch, height, absolute_height, config):
    new_height = height * (1 + float(config.get('height_bias_fraction', 0)))
    return (pitch + float(config.get('pitch_bias_deg', 0)), new_height,
            absolute_height + new_height - height)


def _write(path, data, mode='w'):
    with Path(path).open(mode, encoding='utf-8') as f:
        f.write(json.dumps(data, ensure_ascii=False, allow_nan=False) + '\n')


def record_start(save_dir, dataset, config, gt, prior, e, n):
    key = str(save_dir)
    _states[key] = {'first_output': set(), 'replay_available': 0.0, 'time_origin': None}
    _write(Path(save_dir) / 'revision_injection.json', {
        'sequence': dataset, 'config': config, 'initial_reference': gt,
        'initial_prior': dict(prior, easting=e, northing=n),
        'coordinate_note': 'position_bearing_deg measured CCW from east',
        'timestamp_fallback': '1 Hz frame index when no recognized capture timestamp',
        'outage_policy': 'skip full candidate block; clear pending unconfirmed BEV rescue; freeze map scale updates',
    })
    for name in ('revision_online.jsonl', 'revision_windows.jsonl'):
        (Path(save_dir) / name).write_text('', encoding='utf-8')


def _timestamp(row, index):
    original_keys = {str(k).lower(): k for k in row.keys()}
    for name in ('timestamp_sec', 'timestamp', 'time_sec', 'time', 'datetime'):
        value = row.get(original_keys.get(name, name))
        if value is None or str(value).lower() in ('nan', ''):
            continue
        try:
            number = float(value)
            # Conventional Unix milliseconds, microseconds, nanoseconds.
            unit = 'seconds'
            if abs(number) > 1e17: number /= 1e9; unit = 'nanoseconds'
            elif abs(number) > 1e14: number /= 1e6; unit = 'microseconds'
            elif abs(number) > 1e11: number /= 1e3; unit = 'milliseconds'
            if math.isfinite(number): return number, name + ':' + unit
        except (TypeError, ValueError):
            try: return datetime.fromisoformat(str(value).replace('Z', '+00:00')).timestamp(), name + ':iso_datetime'
            except ValueError:
                try:
                    parsed = datetime_time.fromisoformat(str(value))
                    seconds = parsed.hour*3600 + parsed.minute*60 + parsed.second + parsed.microsecond/1e6
                    return seconds, name + ':time_of_day'
                except ValueError: pass
    return float(index), 'sampled_1Hz_frame_index'


def sequence_clock(rows):
    """One source and unit for the ENTIRE sequence, otherwise nominal 1 Hz."""
    parsed = [_timestamp(row, idx) for idx, row in enumerate(rows)]
    sources = {source for _, source in parsed}
    valid = (len(sources) == 1 and 'sampled_1Hz_frame_index' not in sources
             and all(b[0] > a[0] for a,b in zip(parsed, parsed[1:])))
    if not valid:
        return {'source': 'sampled_1Hz_frame_index', 'reason': 'unavailable_mixed_units_or_nonmonotonic_capture_timestamps', 'by_stem': {}}
    origin = parsed[0][0]
    return {'source': parsed[0][1], 'reason': 'entire_sequence_strictly_monotonic_single_source_and_unit',
            'by_stem': {Path(str(row['filename'])).stem: value-origin for row,(value,_) in zip(rows,parsed)}}


def record_window(save_dir, summary, indices, names, xy, yaw, metadata,
                  gt_by_stem, gt_df, legacy, region, region_config, prior,
                  first_e, first_n, outage, scale_before, scale_after,
                  compute_sec, elapsed_sec):
    """No return value: reference coordinates only enter evaluation log files."""
    state = _states[str(save_dir)]
    rows = []
    for idx, name in zip(indices, names):
        row = gt_by_stem.get(Path(name).stem)
        if row is None: row = gt_df.iloc[idx]
        rows.append(row)
    if 'clock' not in state:
        sequence_rows = sorted(gt_df.to_dict('records'), key=lambda r: Path(str(r['filename'])).stem)
        state['clock'] = sequence_clock(sequence_rows)
        _write(Path(save_dir)/'revision_clock.json', {k:v for k,v in state['clock'].items() if k!='by_stem'})
    clock = state['clock']
    relative_times = ([float(idx) for idx in indices] if clock['source']=='sampled_1Hz_frame_index'
                      else [clock['by_stem'][Path(name).stem] for name in names])
    available = max(state['replay_available'], relative_times[-1]) + compute_sec
    state['replay_available'] = available
    center = len(indices) // 2
    window_event = {'window_idx': summary['window_idx'], 'start_idx': indices[0],
                    'end_idx': indices[-1] + 1, 'outage': bool(outage),
                    'anchor_accepted': bool(summary['anchor_accepted']),
                    'scale_before': scale_before, 'scale_after': scale_after,
                    'compute_sec': compute_sec, 'offline_elapsed_sec': elapsed_sec,
                    'capture_start_sec': relative_times[0], 'capture_end_sec': relative_times[-1],
                    'causal_replay_available_sec': available,
                    'replay_note': 'serial 1-window processing simulation, not measured live capture latency',
                    'center_frame_idx': indices[center], 'frame_metadata': metadata,
                    'pipeline_branch': summary['pipeline_branch']}
    for local, (idx, name, row) in enumerate(zip(indices, names, rows)):
        gt_e, gt_n = legacy.deg2utm(region, region_config, float(row['lon']), float(row['lat']))
        e, n, heading = float(xy[local][0]), float(xy[local][1]), float(yaw[local])
        if idx == 0:
            e, n, heading = float(first_e), float(first_n), float(prior['yaw'])
        error = math.hypot(e - gt_e, n - gt_n)
        event = {'window_idx': summary['window_idx'], 'frame_idx': idx, 'frame': name,
                 'first_output': idx not in state['first_output'], 'outage': bool(outage),
                 'easting': e, 'northing': n, 'yaw_deg': heading,
                 'position_error_m': error,
                 'yaw_error_deg': abs((heading - float(row['yaw']) + 180) % 360 - 180),
                 'capture_sec': relative_times[local], 'timestamp_source': clock['source'],
                 'causal_replay_available_sec': available, 'offline_elapsed_sec': elapsed_sec}
        state['first_output'].add(idx)
        _write(Path(save_dir) / 'revision_online.jsonl', event, 'a')
        if local == center: window_event['center_error_m'] = error
    _write(Path(save_dir) / 'revision_windows.jsonl', window_event, 'a')
