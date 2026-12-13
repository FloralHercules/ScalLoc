"""Read archived benchmark statistics; do not rerun inference or edit the paper."""
from portable import CTX
import csv
import hashlib
import json
from pathlib import Path
ROOT = CTX.output
STATS = CTX.data / 'core'

def read_csv(name):
    with (STATS / name).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

def weighted(rows):
    frames = sum((int(row['position_frames']) for row in rows))
    total_error = sum((int(row['position_frames']) * float(row['ME_m']) for row in rows))
    return (frames, total_error, total_error / frames)

def main():
    trajectories = [row for row in read_csv('per_trajectory_metrics.csv') if row['method'] == 'ScalLoc' and row['motion'] == 'Orbit']
    events = [row for row in read_csv('anchor_events.csv') if row['motion'] == 'Orbit']
    assert len(trajectories) == 72
    assert sum((int(row['position_frames']) for row in trajectories)) == 10363
    pitch_summary = []
    cells = []
    for pitch in (30, 35, 40):
        selected = [row for row in trajectories if f'_P{pitch}_' in row['sequence']]
        frame_count, error_sum, me = weighted(selected)
        window_events = [row for row in events if f'_P{pitch}_' in row['sequence']]
        rejected = sum((int(row['rejected']) for row in window_events))
        pitch_summary.append(dict(pitch=pitch, trajectories=len(selected), frames=frame_count, ME_m=me, windows=len(window_events), rejected_windows=rejected, rejection_pct=100 * rejected / len(window_events), low_anchor_inlier_ratio_events=sum(('low_inlier_ratio' in row['reason'] for row in window_events))))
        for height in (150, 200, 250):
            subset = [row for row in selected if f'_H{height}_' in row['sequence']]
            assert len(subset) == 8
            count, total, cell_me = weighted(subset)
            ranked = sorted(subset, key=lambda row: int(row['position_frames']) * float(row['ME_m']), reverse=True)
            cells.append(dict(height=height, pitch=pitch, trajectories=8, frames=count, ME_m=cell_me, error_contributions=[dict(sequence=row['sequence'], frames=int(row['position_frames']), ME_m=float(row['ME_m']), cumulative_error_share_pct=100 * int(row['position_frames']) * float(row['ME_m']) / total) for row in ranked]))
    sources = []
    for name in ('per_trajectory_metrics.csv', 'anchor_events.csv', 'motion_metrics.csv'):
        path = STATS / name
        sources.append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    result = dict(definition='Frame-weighted mean of archived horizontal errors; no trajectories excluded.', source_scope='Original ws12_kf3 benchmark, not the Figure 9 diagnostic reruns.', caveat='low_inlier_ratio denotes map-anchor correspondence support, not ground-plane RANSAC support; reasons may co-occur.', sources=sources, pitch_summary=pitch_summary, cells=cells)
    (ROOT / 'orbit_diagnostics.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(pitch_summary, indent=2, ensure_ascii=False))
    for cell in cells:
        if cell['pitch'] == 30:
            print(json.dumps(cell, ensure_ascii=False))
if __name__ == '__main__':
    main()
