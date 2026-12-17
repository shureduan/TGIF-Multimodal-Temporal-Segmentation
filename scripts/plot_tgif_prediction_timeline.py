"""Plot GT, full-frame video and multimodal predictions for one saved validation chunk."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np


def runs(labels, edges):
    changes = np.flatnonzero(np.r_[True, labels[1:] != labels[:-1], True])
    for start, end in zip(changes[:-1], changes[1:]):
        yield int(labels[start]), float(edges[start]), float(edges[end] - edges[start])


def main():
    repo = Path(__file__).resolve().parents[1]
    audit = repo / 'docs/tgif_case1_revision_20261217'
    data_dir = audit / 'timeline'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=repo / 'outputs/tgif_prediction_timeline')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data_path = data_dir / 'selected_predictions.csv'
    metadata = json.loads((data_dir / 'provenance.json').read_text())
    assert hashlib.sha256(data_path.read_bytes()).hexdigest() == metadata['export_sha256']
    with data_path.open() as f:
        rows = list(csv.DictReader(f))
    time = np.array([float(r['time_seconds']) for r in rows])
    assert len(rows) == 2247 and time[0] == 0 and np.all(np.diff(time) > 0)
    assert [int(r['anchor_index']) for r in rows] == list(range(2247))
    edges = np.r_[time, time[-1] + np.median(np.diff(time))]
    columns = ['ground_truth_id', 'full_frame_prediction_id', 'multimodal_prediction_id']
    values = [np.array([int(r[c]) for r in rows]) for c in columns]
    assert all(set(v.tolist()) <= {-100, 0, 1, 2} for v in values)
    known = values[0] >= 0
    accuracy = [float(100 * np.mean(v[known] == values[0][known])) for v in values[1:]]
    assert int(known.sum()) == metadata['valid_anchors']
    split = json.loads((audit / 'reports/legacy_splits.json').read_text())
    assert metadata['segment_id'] in split['validation_segments'][str(metadata['split_seed'])]
    with (audit / 'reports/metrics_by_chunk.csv').open() as f:
        metrics = list(csv.DictReader(f))
    for method, actual in zip(['full_frame', 'previous_dwa'], accuracy):
        record = next(r for r in metrics if r['method'] == method and
                      r['segment_id'] == metadata['segment_id'] and
                      int(r['split_seed']) == metadata['split_seed'])
        assert abs(float(record['acc']) - actual) < 1e-10
    colors = {0: '#3ca45c', 1: '#d95045', 2: '#368fc3', -100: '#d4d4d4'}
    names = {0: 'Idling', 1: 'Stitching', 2: 'Handling', -100: 'Unlabeled'}
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'svg.fonttype': 'none'})
    fig, ax = plt.subplots(figsize=(14, 4.1))
    ys = [2, 1, 0]
    for y, labels in zip(ys, values):
        for label, start, length in runs(labels, edges):
            ax.broken_barh([(start, length)], (y - .27, .54), facecolors=colors[label], edgecolors='none')
    ax.set_yticks(ys, ['GT', f'Pure-video baseline\nAccuracy: {accuracy[0]:.2f}%',
                       f'Video + vibration\nAccuracy: {accuracy[1]:.2f}%'])
    ax.set_ylim(-.55, 2.55)
    ax.set_xlim(0, float(edges[-1]))
    ax.set_xticks(np.arange(0, 300, 30))
    ax.set_xlabel('Elapsed time within the validation chunk (s)')
    ax.set_axisbelow(True)
    ax.grid(axis='x', color='#555555', alpha=.15, linewidth=.6)
    ax.tick_params(axis='y', length=0, pad=10)
    ax.spines[['top', 'left', 'right']].set_visible(False)
    present = [c for c in [1, 2, 0, -100] if any(c in v for v in values)]
    fig.legend([Patch(facecolor=colors[c]) for c in present], [names[c] for c in present],
               loc='upper center', bbox_to_anchor=(.59, .89), ncol=len(present), frameon=False)
    fig.suptitle(f"Historical validation timeline · {metadata['segment_id']} · split {metadata['split_seed']}",
                 fontsize=14, x=.59, y=.98)
    fig.text(.59, .025, 'Identical saved anchors; no smoothing or relabeling. One historical validation chunk, not an independent test.',
             ha='center', fontsize=9, color='#4b5563')
    fig.subplots_adjust(left=.16, right=.99, bottom=.21, top=.76)
    stem = args.output / 'gt_video_multimodal_timeline'
    for ext in ['svg', 'pdf', 'png']:
        fig.savefig(stem.with_suffix('.' + ext), dpi=220, bbox_inches='tight')
    plt.close(fig)
    verification = {
        'status': 'PASSED', 'split_seed': metadata['split_seed'], 'segment_id': metadata['segment_id'],
        'anchors': len(rows), 'valid_anchors': int(known.sum()),
        'elapsed_extent_seconds': float(edges[-1]), 'baseline_accuracy_percent': accuracy[0],
        'multimodal_accuracy_percent': accuracy[1], 'export_sha256': metadata['export_sha256'],
        'chunk_metrics_match_published_record': True, 'sequence_smoothing': False,
        'prediction_changes': 0, 'training_performed': False,
    }
    (args.output / 'timeline_verification.json').write_text(json.dumps(verification, indent=2) + '\n')
    print(json.dumps(verification, indent=2))


if __name__ == '__main__':
    main()
