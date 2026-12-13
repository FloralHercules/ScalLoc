"""Redraw Figure 8 from its original 27 condition rows; no inference or re-selection."""
from pathlib import Path
from common import DATA_ROOT, OUTPUT_ROOT, REPO_ROOT, preferred_font
FONT = preferred_font()
import argparse
import csv
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = DATA_ROOT / 'height_pitch' / 'height_pitch_me_metrics.csv'
OUT = OUTPUT_ROOT / 'height_pitch'
MOTIONS = ['Straight', 'Curve', 'Orbit']
HEIGHTS = [150, 200, 250]
PITCHES = [30, 35, 40]
COLORS = ['#4C78A8', '#E3A34B', '#549F8E']


def main():
    global DATA, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    args = parser.parse_args()
    DATA, OUT = args.data, args.output_dir
    with DATA.open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    lookup = {(r['motion'], int(r['height']), int(r['pitch'])): r for r in rows}
    assert len(rows) == len(lookup) == 27
    plt.rcParams.update({
        'font.family': FONT, 'font.size': 14,
        'pdf.fonttype': 42, 'ps.fonttype': 42,
        'axes.linewidth': .8, 'xtick.labelsize': 12.5, 'ytick.labelsize': 14,
    })
    fig, axes = plt.subplots(2, 3, figsize=(11.8, 7.2))
    fig.subplots_adjust(left=.067, right=.985, top=.895, bottom=.095,
                        wspace=.20, hspace=.38)
    y = np.arange(3)
    offsets = [-.24, 0, .24]
    plotted = []
    labels = []
    for ri, (metric, name) in enumerate([('me', 'ME'), ('acc20', 'Pos. Acc@20')]):
        for ci, motion in enumerate(MOTIONS):
            ax = axes[ri, ci]
            ax.set_facecolor('#FAFBFC')
            ax.spines[['top', 'right', 'left']].set_visible(False)
            ax.spines['bottom'].set_color('#AAB2BC')
            ax.set_axisbelow(True)
            ax.grid(axis='x', color='#DDE2E7', linewidth=.65)
            ax.set_xlim(0, 121 if ri == 0 else 112)
            ax.set_xticks(np.arange(0, 121 if ri == 0 else 101, 20))
            ax.set_ylim(2.48, -.48)
            ax.set_yticks(y, [f'{p}\N{DEGREE SIGN}' for p in PITCHES])
            ax.tick_params(axis='y', length=0, pad=8)
            ax.tick_params(axis='x', length=3, color='#AAB2BC', pad=5)
            for boundary in [.5, 1.5]:
                ax.axhline(boundary, color='#E3E7EB', linewidth=.7, zorder=0)
            if ci == 0:
                ax.set_ylabel('Pitch', fontsize=14, labelpad=6)
            for hi, (height, offset, color) in enumerate(zip(HEIGHTS, offsets, COLORS)):
                values = np.array([float(lookup[(motion, height, pitch)][metric]) for pitch in PITCHES])
                assert np.isfinite(values).all() and (values >= 0).all()
                if metric == 'acc20':
                    assert (values <= 100).all()
                bars = ax.barh(y + offset, values, height=.195,
                               color=color, edgecolor='white', linewidth=.45, zorder=3)
                for pitch, value, bar in zip(PITCHES, values, bars):
                    labels.append(ax.annotate(f'{value:.2f}',
                        (value, bar.get_y() + bar.get_height() / 2), xytext=(4, 0),
                        textcoords='offset points', ha='left', va='center',
                        fontsize=12.1, color='#263342', annotation_clip=False))
                    plotted.append({'motion': motion, 'height': height, 'pitch': pitch,
                                    'metric': metric, 'value': float(value)})
            letter = chr(ord('a') + ri * 3 + ci)
            ax.set_xlabel(f'({letter}) {motion} - {name}', fontsize=14.5,
                          fontweight='bold', labelpad=10)
    fig.legend(handles=[Patch(facecolor=c, edgecolor='none', label=f'{h} m')
                        for h, c in zip(HEIGHTS, COLORS)],
               loc='upper center', bbox_to_anchor=(.535, .997), ncol=3,
               title='Flight height', title_fontsize=14.5, fontsize=14,
               frameon=False, columnspacing=2.3, handlelength=1.8, handleheight=.85)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [label.get_window_extent(renderer) for label in labels]
    assert not any(a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[i+1:]), 'Value labels overlap'
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / 'height_pitch_grouped_bars.pdf', bbox_inches='tight', pad_inches=.07)
    fig.savefig(OUT / 'height_pitch_grouped_bars.png', dpi=240, bbox_inches='tight', pad_inches=.07)
    audit = {
        'source_csv': DATA.name, 'source_sha256': hashlib.sha256(DATA.read_bytes()).hexdigest(),
        'source_original': 'legacy_scalloc/paper_figures/height_pitch_me_metrics.csv',
        'statistics': 'Original frame-pooled condition statistics, unchanged from Figure 8; no reweighting.',
        'condition_rows': len(rows), 'plotted_values': plotted,
        'display_precision': 2, 'x_axis_baseline': 0,
        'inference_run': False, 'value_labels_overlap': False,
    }
    (OUT / 'figure_audit.json').write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding='utf-8')
    print('Saved PDF and PNG. All 54 original values preserved; no value-label overlap.')


if __name__ == '__main__':
    main()
