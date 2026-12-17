"""Render compact manuscript figures from the unchanged historical result tables."""
import argparse
import csv
import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch


def save_figure(fig, stem):
    for extension in ('svg', 'pdf', 'png'):
        path = stem.with_suffix('.' + extension)
        fig.savefig(path, dpi=220, bbox_inches='tight')
        if extension == 'svg':
            path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines()) + '\n')
    plt.close(fig)


def main():
    repo = Path(__file__).resolve().parents[1]
    audit = repo / 'docs/tgif_case1_revision_20261217'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=repo / 'outputs/tgif_manuscript_figures')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'svg.fonttype': 'none'})
    with (audit / 'reports/main_comparison.csv').open() as f:
        rows = list(csv.DictReader(f))
    methods = ['full_frame', 'previous_dwa']
    colors = ['#b6b9bc', '#428fbd']
    plotted = []
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.7))
    for ax, metric, title in zip(axes, ['acc', 'edit'], ['Accuracy (%)', 'Edit score (0–100)']):
        records = [next(r for r in rows if r['method'] == m and r['metric'] == metric) for m in methods]
        plotted.extend(records)
        means = [float(r['mean']) for r in records]
        sd = [float(r['population_sd']) for r in records]
        ax.bar([0, 1], means, yerr=sd, color=colors, edgecolor='#333333', linewidth=.7, capsize=4, width=.6)
        for i, (value, uncertainty) in enumerate(zip(means, sd)):
            ax.text(i, value + uncertainty + .4, f'{value:.2f}', ha='center', fontsize=11)
        ax.set_xticks([])
        ax.set_xlabel(title)
        ax.set_ylim(80, 100)
        ax.set_yticks([80, 85, 90, 95, 100])
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
    fig.legend([Patch(facecolor=c, edgecolor='#333333') for c in colors],
               ['Full-frame video baseline', 'Final video + vibration'],
               loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(.5, 1.02))
    fig.text(.5, .015, 'Y-axes truncated to 80–100; error bars show population SD.',
             ha='center', fontsize=9, color='#4b5563')
    fig.tight_layout(rect=(0, .07, 1, .92), w_pad=3)
    save_figure(fig, args.output / 'fig5_case1_evaluation')

    with (audit / 'reports/confusion_previous_dwa.csv').open() as f:
        reader = csv.DictReader(f)
        count_rows = {r['']: r for r in reader}
    order = ['sewing', 'handling', 'idle']
    counts = np.array([[int(count_rows[a][b]) for b in order] for a in order])
    assert int(counts.sum()) == 67380
    assert int(counts[1, 1]) == 23322
    percentages = 100 * counts / counts.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.9))
    im = ax.imshow(percentages, cmap='Blues', vmin=0, vmax=100)
    labels = ['Stitching', 'Handling', 'Idling']
    ax.set_xticks(range(3), labels)
    ax.set_yticks(range(3), labels)
    ax.set_xlabel('Predicted class')
    ax.set_ylabel('Reference class')
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f'{percentages[i, j]:.1f}%\n(n={counts[i, j]:,})',
                    ha='center', va='center', color='white' if percentages[i, j] > 50 else '#222222')
    ax.set_xticks(np.arange(-.5, 3, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 3, 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=1)
    ax.tick_params(which='minor', bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(im, ax=ax, label='Within-class percentage (%)', pad=.05)
    fig.tight_layout()
    save_figure(fig, args.output / 'fig6_confusion_matrix')

    dot = audit / 'figures/manuscript/case1_method.dot'
    for extension in ('svg', 'pdf', 'png'):
        subprocess.run(['dot', '-T' + extension, str(dot), '-o',
                        str(args.output / ('case1_method.' + extension))], check=True)
    verification = {
        'figure5_source': 'reports/main_comparison.csv',
        'figure5_plotted_records': plotted,
        'figure5_y_limits': [80, 100],
        'figure5_y_ticks': [80, 85, 90, 95, 100],
        'figure5_axis_truncation_disclosed': True,
        'figure6_source': 'reports/confusion_previous_dwa.csv',
        'figure6_code_class_order': order,
        'figure6_counts': counts.tolist(),
        'figure6_total': int(counts.sum()),
        'figure6_handling_diagonal': int(counts[1, 1]),
        'saved_predictions_modified': False,
        'overleaf_modified': False,
    }
    (args.output / 'figure_verification.json').write_text(json.dumps(verification, indent=2) + '\n')
    print('Rendered three manuscript figures in SVG, PDF and PNG from unchanged tables.')


if __name__ == '__main__':
    main()
