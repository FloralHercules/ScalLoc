"""Summarize window-size and keyframe-count parameter experiments."""
from __future__ import annotations
from portable import CTX
import argparse
import re
from pathlib import Path
import numpy as np
import pandas as pd
EXPERIMENT_PATTERN = re.compile('^ws(?P<window>\\d+)_kf(?P<keyframes>\\d+)_')
MOTIONS = ('Straight', 'Curve', 'Orbit')

def parse_args() -> argparse.Namespace:
    workspace = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument('--result-root', type=Path, default=workspace / 'Result')
    parser.add_argument('--experiment-glob', default='ws*_kf*_20260824_113209')
    parser.add_argument('--output-dir', type=Path, default=workspace / 'Result' / '结果分析' / 'parameter_experiments')
    return parser.parse_args()

def load_experiment(path: Path) -> tuple[dict[str, float], list[dict[str, float | str]]]:
    match = EXPERIMENT_PATTERN.match(path.name)
    if match is None:
        raise ValueError(f'Invalid experiment name: {path.name}')
    window = int(match.group('window'))
    keyframes = int(match.group('keyframes'))
    frame_parts: list[pd.DataFrame] = []
    frame_paths = sorted(path.glob('*/trajectory_per_frame_comparison.csv'))
    if len(frame_paths) != 216:
        raise RuntimeError(f'{path.name}: expected 216 trajectories, found {len(frame_paths)}')
    reference_table = pd.read_csv(CTX.data / 'core/dataset_manifest.csv')
    expected_names = set(reference_table.sequence)
    if {p.parent.name for p in frame_paths} != expected_names:
        raise RuntimeError('Parameter experiment sequence identity mismatch')
    for frame_path in frame_paths:
        motion = next((candidate for candidate in MOTIONS if f'_{candidate}_' in frame_path.parent.name), None)
        if motion is None:
            raise RuntimeError(f'Cannot parse motion from {frame_path.parent.name}')
        frame = pd.read_csv(frame_path)
        reference = pd.read_csv(CTX.root('dataset') / frame_path.parent.name / 'Thermal_info.csv')
        keys = frame['frame'].map(lambda value: Path(str(value).replace('\\', '/')).stem)
        reference_keys = reference['filename'].map(lambda value: Path(str(value).replace('\\', '/')).stem)
        if keys.duplicated().any() or set(keys) != set(reference_keys):
            raise RuntimeError(f'{frame_path.parent.name}: duplicate/missing/extra frame keys')
        position = np.hypot(frame.corrected_easting-frame.gt_easting, frame.corrected_northing-frame.gt_northing)
        yaw = np.abs((frame.corrected_yaw_deg-frame.gt_yaw_deg+180)%360-180)
        if not np.isfinite(position).all() or not np.isfinite(yaw).all():
            raise RuntimeError('Nonfinite parameter experiment output')
        if not np.allclose(position, frame.corrected_position_error_m, rtol=0, atol=1e-6):
            raise RuntimeError('Parameter position errors disagree with coordinates')
        if not np.allclose(yaw, np.abs(frame.corrected_yaw_error_deg), rtol=0, atol=1e-6):
            raise RuntimeError('Parameter heading errors disagree with headings')
        frame['motion'] = motion
        frame_parts.append(frame)
    frames = pd.concat(frame_parts, ignore_index=True)
    frames['position'] = pd.to_numeric(frames['corrected_position_error_m'], errors='coerce')
    frames['yaw'] = pd.to_numeric(frames['corrected_yaw_error_deg'], errors='coerce').abs()
    frames = frames.dropna(subset=['position', 'yaw'])
    if len(frames) != 28112:
        raise RuntimeError(f'{path.name}: expected 28112 valid frames, found {len(frames)}')
    summary = pd.read_csv(path / 'batch_sequence_metrics.csv')
    summary = summary.loc[summary['kind'].eq('corrected')]
    if len(summary) != 216:
        raise RuntimeError(f'{path.name}: expected 216 corrected summaries, found {len(summary)}')
    runtime_sec = float(summary['runtime_sec'].sum())
    runtime_frames = int(summary['frame_count'].sum())
    position = frames['position']
    yaw = frames['yaw']
    overall = {'window_size': window, 'keyframes': keyframes, 'frames': len(frames), 'position_acc_5': float((position <= 5).mean() * 100), 'position_acc_10': float((position <= 10).mean() * 100), 'position_acc_20': float((position <= 20).mean() * 100), 'position_me': float(position.mean()), 'position_sd': float(position.std(ddof=0)), 'position_median': float(position.median()), 'position_rmse': float(np.sqrt(np.mean(np.square(position)))), 'yaw_acc_3': float((yaw <= 3).mean() * 100), 'yaw_acc_5': float((yaw <= 5).mean() * 100), 'yaw_acc_10': float((yaw <= 10).mean() * 100), 'yaw_mae': float(yaw.mean()), 'runtime_sec': runtime_sec, 'time_per_frame': runtime_sec / runtime_frames}
    by_motion: list[dict[str, float | str]] = []
    for motion in MOTIONS:
        motion_position = frames.loc[frames['motion'].eq(motion), 'position']
        by_motion.append({'window_size': window, 'keyframes': keyframes, 'motion': motion, 'frames': len(motion_position), 'position_me': float(motion_position.mean()), 'position_median': float(motion_position.median()), 'position_acc_20': float((motion_position <= 20).mean() * 100)})
    return (overall, by_motion)

def latex_value(value: float, rank: int, math: bool=False, decimals: int=2) -> str:
    formatted = f'{value:.{decimals}f}'
    if rank == 1:
        command = 'mathbf' if math else 'textbf'
        return f'\\{command}{{{formatted}}}'
    if rank == 2:
        return f'\\underline{{{formatted}}}'
    return formatted

def metric_ranks(table: pd.DataFrame, column: str, lower_is_better: bool) -> dict[int, int]:
    ordered = table[column].sort_values(ascending=lower_is_better).index.tolist()
    return {index: rank for rank, index in enumerate(ordered, start=1)}

def write_latex(path: Path, table: pd.DataFrame) -> None:
    directions = {'position_acc_5': False, 'position_acc_10': False, 'position_acc_20': False, 'yaw_acc_3': False, 'yaw_acc_5': False, 'yaw_acc_10': False, 'position_me': True, 'position_sd': True, 'position_median': True, 'time_per_frame': True}
    ranks = {column: metric_ranks(table, column, lower_is_better) for column, lower_is_better in directions.items()}
    lines = ['\\begin{table*}[t]', '\\centering', '\\caption{Parameter analysis of window size and keyframe count on Thermal-Oblique. Best and second-best results are highlighted in \\textbf{bold} and \\underline{underlined}, respectively.}', '\\label{tab:window_keyframe_analysis}', '\\renewcommand{\\arraystretch}{1.12}', '\\setlength{\\tabcolsep}{4pt}', '\\resizebox{\\textwidth}{!}{%', '\\begin{tabular}{ccccccc}', '\\toprule', '\\makecell{\\textbf{Window}\\\\\\textbf{Size}}', '& \\makecell{\\textbf{Keyframe}\\\\\\textbf{Count}}', '& \\makecell{\\textbf{Pos.}\\\\\\textbf{Acc@5/10/20}}', '& \\makecell{\\textbf{Yaw}\\\\\\textbf{Acc@3/5/10}}', '& \\textbf{ME $\\pm$ SD}', '& \\textbf{MedE}', '& \\makecell{\\textbf{Time}\\\\\\textbf{Per Frame}} \\\\', '\\midrule']
    for window_index, window in enumerate(sorted(table['window_size'].unique())):
        group = table.loc[table['window_size'].eq(window)].sort_values('keyframes')
        for row_index, (index, row) in enumerate(group.iterrows()):
            window_cell = f'\\multirow{{3}}{{*}}{{{int(window)}}}' if row_index == 0 else ''
            position = ' / '.join((latex_value(row[column], ranks[column][index]) for column in ('position_acc_5', 'position_acc_10', 'position_acc_20')))
            yaw = ' / '.join((latex_value(row[column], ranks[column][index]) for column in ('yaw_acc_3', 'yaw_acc_5', 'yaw_acc_10')))
            mean = latex_value(row['position_me'], ranks['position_me'][index], math=True)
            sd = latex_value(row['position_sd'], ranks['position_sd'][index], math=True)
            median = latex_value(row['position_median'], ranks['position_median'][index])
            runtime = latex_value(row['time_per_frame'], ranks['time_per_frame'][index], decimals=3)
            lines.append(f"{window_cell} & {int(row['keyframes'])} & {position} & {yaw} & ${mean} \\pm {sd}$ & {median} & {runtime} \\\\")
        if window_index < len(table['window_size'].unique()) - 1:
            lines.append('\\midrule')
    lines.extend(['\\bottomrule', '\\end{tabular}%', '}', '\\end{table*}'])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')

def write_markdown(path: Path, overall: pd.DataFrame, motion: pd.DataFrame) -> None:
    rows = ['# Window Size x Keyframe Count Parameter Analysis', '', 'All metrics are computed over all valid test frames. Each setting contains 216 trajectories and 28,112 frames.', '', '## Overall', '', '| Window | Keyframes | Pos. Acc@5/10/20 | Yaw Acc@3/5/10 | ME +/- SD | MedE | Time/frame |', '|---:|---:|---:|---:|---:|---:|---:|']
    for _, row in overall.iterrows():
        rows.append(f'| {int(row.window_size)} | {int(row.keyframes)} | {row.position_acc_5:.2f} / {row.position_acc_10:.2f} / {row.position_acc_20:.2f} | {row.yaw_acc_3:.2f} / {row.yaw_acc_5:.2f} / {row.yaw_acc_10:.2f} | {row.position_me:.2f} +/- {row.position_sd:.2f} | {row.position_median:.2f} | {row.time_per_frame:.3f} |')
    rows.extend(['', '## By Motion', '', '| Window | Keyframes | Straight ME | Curve ME | Orbit ME |', '|---:|---:|---:|---:|---:|'])
    for _, row in overall.iterrows():
        values = motion.loc[motion['window_size'].eq(row.window_size) & motion['keyframes'].eq(row.keyframes)].set_index('motion')
        rows.append(f"| {int(row.window_size)} | {int(row.keyframes)} | {values.loc['Straight', 'position_me']:.2f} | {values.loc['Curve', 'position_me']:.2f} | {values.loc['Orbit', 'position_me']:.2f} |")
    best_me = overall.loc[overall['position_me'].idxmin()]
    fastest = overall.loc[overall['time_per_frame'].idxmin()]
    rows.extend(['', '## Findings', '', f'- Lowest overall ME: window {int(best_me.window_size)}, keyframes {int(best_me.keyframes)} ({best_me.position_me:.2f}).', f'- Fastest setting: window {int(fastest.window_size)}, keyframes {int(fastest.keyframes)} ({fastest.time_per_frame:.3f} per frame).', '- Window 12 gives the strongest overall position accuracy. Increasing keyframes from 3 to 5 only slightly improves position error while increasing runtime.', '- Window 8 degrades strongly on Orbit as keyframe count increases; window 16 improves Orbit but loses accuracy on Straight and Curve.'])
    path.write_text('\n'.join(rows) + '\n', encoding='utf-8')

def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    overall_rows: list[dict[str, float]] = []
    motion_rows: list[dict[str, float | str]] = []
    experiment_paths = sorted(args.result_root.glob(args.experiment_glob))
    if len(experiment_paths) != 9:
        raise RuntimeError(f'Expected 9 experiments, found {len(experiment_paths)}')
    for experiment_path in experiment_paths:
        overall, by_motion = load_experiment(experiment_path)
        overall_rows.append(overall)
        motion_rows.extend(by_motion)
    overall_table = pd.DataFrame(overall_rows).sort_values(['window_size', 'keyframes'])
    motion_table = pd.DataFrame(motion_rows).sort_values(['window_size', 'keyframes', 'motion'])
    overall_table.to_csv(args.output_dir / 'ws_kf_overall_metrics.csv', index=False)
    motion_table.to_csv(args.output_dir / 'ws_kf_motion_metrics.csv', index=False)
    write_latex(args.output_dir / 'ws_kf_parameter_table.tex', overall_table)
    write_markdown(args.output_dir / 'ws_kf_summary.md', overall_table, motion_table)
    print(overall_table.to_string(index=False, float_format=lambda value: f'{value:.3f}'))
    print(f'Artifacts written to: {args.output_dir}')
if __name__ == '__main__':
    main()
