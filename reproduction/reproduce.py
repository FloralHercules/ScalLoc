"""Regenerate compact numerical tables and figures without model inference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=('tables', 'figures', 'all'))
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/reproduction')
    parser.add_argument('--reference-map', type=Path,
                        help='Optional public reference GeoTIFF, needed for the satellite trajectory figure')
    args = parser.parse_args()
    output = args.output_dir.resolve()
    commands = []
    if args.task in ('tables', 'all'):
        commands.append([sys.executable, str(HERE/'statistics/reproduce_tables.py'),
                         '--output', str(output/'tables')])
    if args.task in ('figures', 'all'):
        for name in ('plot_trajectory_error_scatter', 'plot_height_pitch_bars',
                     'plot_scene_lighting', 'plot_anchor_candidates_216', 'plot_robustness_panels'):
            commands.append([sys.executable, str(HERE/'figures'/f'{name}.py'),
                             '--output-dir', str(output/'figures')])
        if args.reference_map:
            if not args.reference_map.is_file():
                parser.error(f'Reference map does not exist: {args.reference_map}')
            commands.append([sys.executable, str(HERE/'figures/plot_six_column_trajectories.py'),
                             '--reference-map', str(args.reference_map.resolve()),
                             '--output-dir', str(output/'figures')])
    for command in commands:
        print('Running:', subprocess.list2cmdline(command), flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
    output.mkdir(parents=True, exist_ok=True)
    receipt = {'task': args.task, 'completed_commands': len(commands), 'model_inference': False,
               'input_level': 'archived compact numerical records; see statistics/README.md',
               'satellite_trajectory_figure_requested': bool(args.reference_map),
               'commands': commands}
    (output/'reproduction_receipt.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    print(f'Completed {len(commands)} commands. Outputs: {output}')
    if args.task in ('all', 'figures') and not args.reference_map:
        print('Satellite trajectory figure not requested; add --reference-map /path/to/ref.tif.')


if __name__ == '__main__':
    main()
