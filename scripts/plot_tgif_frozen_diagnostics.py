"""Plot committed TGIF frozen-diagnostic summaries without private data."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    repo = Path(__file__).resolve().parents[1]
    audit = repo / 'docs/tgif_case1_revision_20261217'
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--summary', type=Path, default=audit / 'frozen_diagnostics/summary.csv')
    p.add_argument('--output', type=Path, default=repo / 'outputs/tgif_frozen_figures')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with args.summary.open() as f:
        rows = list(csv.DictReader(f))
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharey=True)
    variants = ['first_round', 'no_sensor', 'no_resize']
    names = ['First-round output', 'Mask all vibration', 'Disable resizing']
    keys = [('accuracy', 'Accuracy'), ('macro_f1', 'Macro-F1'), ('edit', 'Edit'),
            ('f1_10', 'F1@0.10'), ('f1_25', 'F1@0.25'), ('f1_50', 'F1@0.50')]
    for ax, (key, title) in zip(axes.flat, keys):
        ax.axvline(0, color='#555555', lw=1)
        for cohort, color, marker, shift, label in [
            ('all_historical_validation', '#315b8b', 'o', -.10, 'All 30 appearances'),
            ('cache_available_only', '#b36127', 'D', .10, '16 cache-available appearances')]:
            values = [float(next(r for r in rows if r['cohort'] == cohort and r['variant'] == v and r['metric'] == key)['mean_difference_vs_full']) for v in variants]
            ax.scatter(values, [i + shift for i in range(3)], c=color, marker=marker, s=48, label=label, zorder=3)
        ax.set_title(title)
        ax.set_xlim(-2.7, 1.7)
        ax.set_yticks(range(3), names)
        ax.set_ylim(2.6, -.6)
        ax.grid(axis='x', alpha=.2)
        ax.set_xlabel('Difference from full model (' + ('score units' if key == 'edit' else 'pp') + ')')
        ax.spines[['top', 'right']].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .945), ncol=2, frameon=False)
    fig.suptitle('TGIF frozen-checkpoint diagnostics — no retraining', fontsize=16, y=.99)
    fig.text(.5, .015, 'Positive = intervention higher. Descriptive split means; no confidence intervals.\nHistorical label-assisted preprocessing, dependent splits and validation-selected weights remain.', ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .085, 1, .90), h_pad=2.0, w_pad=2.0)
    stem = args.output / 'frozen_diagnostic_differences'
    fig.savefig(stem.with_suffix('.svg'))
    fig.savefig(stem.with_suffix('.png'), dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    main()
