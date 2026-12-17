"""Render the single fixed-versus-dynamic frozen attention comparison."""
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
    p.add_argument('--summary', type=Path, default=audit / 'window_attention/summary.csv')
    p.add_argument('--output', type=Path, default=repo / 'outputs/tgif_window_attention_figures')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with args.summary.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 12
    assert {r['cohort'] for r in rows} == {'all_historical_validation'}
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.5))
    methods = ['fixed_single_round', 'dynamic_two_round']
    labels = ['Fixed window\nOne pass', 'Dynamic window\nTwo passes']
    metrics = [('accuracy', 'Accuracy (%)'), ('macro_f1', 'Macro-F1 (%)'), ('edit', 'Edit (0–100)'),
               ('f1_10', 'F1@0.10 (%)'), ('f1_25', 'F1@0.25 (%)'), ('f1_50', 'F1@0.50 (%)')]
    for ax, (metric, title) in zip(axes.flat, metrics):
        records = [next(r for r in rows if r['variant'] == m and r['metric'] == metric) for m in methods]
        means = [float(r['mean']) for r in records]
        sds = [float(r['population_sd']) for r in records]
        ax.bar([0, 1], means, yerr=sds, capsize=4, color=['#617786', '#267e78'], width=.55)
        ax.set_xticks([0, 1], labels)
        ax.set_ylim(0, 108)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_title(title)
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.18)
        ax.spines[['top', 'right']].set_visible(False)
        for i, (mean, sd) in enumerate(zip(means, sds)):
            ax.text(i, mean + sd + 1.5, f'{mean:.2f}', ha='center', fontsize=10)
    fig.suptitle('TGIF: fixed versus dynamic window attention', fontsize=16, y=.98)
    fig.text(.5, .925, 'Same archived weights; no retraining. Fixed attention has no second-pass window reselection.', ha='center', fontsize=10)
    fig.text(.5, .02, 'Means and population SD across five historical validation splits; six chunks averaged within each split.\nLabel-assisted preprocessing and dependent validation remain. These results do not establish a dynamic-window advantage.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .09, 1, .89), h_pad=2, w_pad=2)
    stem = args.output / 'window_attention_comparison'
    fig.savefig(stem.with_suffix('.svg'))
    fig.savefig(stem.with_suffix('.png'), dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    main()
