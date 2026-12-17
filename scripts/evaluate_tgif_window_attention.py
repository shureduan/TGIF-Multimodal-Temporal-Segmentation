"""Fixed single-pass versus dynamic two-pass attention using frozen TGIF weights.

These inference interventions are NOT independently retrained ablations.
Private cached features and labels are required; no raw data are exported.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
PACK = REPO / 'tgif_dwa_reproducibility/dwa_code_and_weights'
AUDIT = REPO / 'docs/tgif_case1_revision_20261217'
sys.path.insert(0, str(PACK))
from tgif_dwa.tgif_adaptation import TGIFSignalDWA
from tgif_dwa.signal_dwa import SignalAblationConfig

spec = importlib.util.spec_from_file_location('legacy_metrics', REPO / 'src/tgif_dwa/segmentation_metrics.py')
metrics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(metrics)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--feature-root', type=Path, required=True)
    p.add_argument('--vibration-root', type=Path, required=True)
    p.add_argument('--reference-predictions', type=Path, required=True,
                   help='Private paired_frame_predictions.csv from the archived comparison')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(0)
    cfg = json.loads((AUDIT / 'reports/legacy_splits.json').read_text())
    plan = json.loads((AUDIT / 'reports/window_attention_plan.json').read_text())
    expected = pd.read_csv(args.reference_predictions)
    assert sha(args.reference_predictions) == cfg['paired_prediction_sha256']
    norm_path = PACK / 'weights/video_norm.npz'
    with np.load(norm_path) as z:
        vm = z['mean'].reshape(-1).astype(np.float32)
        vs = np.maximum(z['std'].reshape(-1).astype(np.float32), 1e-6)
    identities = []
    for path in [norm_path, *sorted((PACK / 'weights').glob('seed_*_best.pt'))]:
        identities.append({'path': str(path.relative_to(REPO)), 'sha256': sha(path)})
    rows = []
    differences = 0
    all_missing_checks = 0
    per_cohort_counts = {}
    fixed_support_checks = 0
    fixed_round_checks = 0
    for seed in cfg['seeds']:
        payload = torch.load(PACK / 'weights' / f'seed_{seed}_best.pt', map_location='cpu', weights_only=True)
        model = TGIFSignalDWA(beta=0.0).eval()
        model.load_state_dict(payload['model'], strict=True)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        sm = np.asarray(payload['sensor_mean'], np.float32).reshape(1, 6)
        ss = np.asarray(payload['sensor_std'], np.float32).reshape(1, 6)
        assert np.isfinite(ss).all() and (ss > 0).all()
        for segment in cfg['validation_segments'][str(seed)]:
            name, chunk = segment.rsplit('_seg', 1)
            lo, hi = int(chunk) * 2247, (int(chunk) + 1) * 2247
            base = args.feature_root / name
            g = np.load(base / 'global_features.npy', mmap_mode='r')[lo:hi]
            o = np.load(base / 'operator_features.npy', mmap_mode='r')[lo:hi]
            video = ((np.concatenate([g, o], 1).astype(np.float32) - vm) / vs).astype(np.float32)
            path = args.vibration_root / f'{name}_vib2040.npy'
            available = path.is_file()
            raw = np.load(path, mmap_mode='r')[lo:hi].astype(np.float32) if available else np.zeros((2247, 6), np.float32)
            sensor = ((raw - sm) / ss).astype(np.float32)
            valid = np.full(2247, available, bool)
            y = np.load(base / 'labels.npy', mmap_mode='r')[lo:hi]
            known = y >= 0
            q = expected[(expected.split_seed == seed) & (expected.segment_id == segment)].sort_values('frame_index')
            assert len(q) == 2247 and np.array_equal(y, q.ground_truth_id.to_numpy())
            v, s, m = torch.from_numpy(video), torch.from_numpy(sensor), torch.from_numpy(valid)
            with torch.inference_mode():
                model.parent.n_rounds = 2
                model.parent.ablation_config = SignalAblationConfig()
                full = model(v, s, aux_valid=m, return_diagnostics=False)
                preds = {'dynamic_two_round': full['predictions'].numpy()}
                assert len(full['parent']['round_logits']) == 2
                differences += int((preds['dynamic_two_round'] != q.previous_dwa_prediction_id.to_numpy()).sum())
                # Fixed attention means ONE fixed-support pass. It must never
                # obtain another support from predicted activity segments.
                model.parent.n_rounds = 1
                model.parent.ablation_config = SignalAblationConfig(resize=False)
                original_reselection = model.parent.segment_seed_expand_attention
                def reject_reselection(*args, **kwargs):
                    raise AssertionError('fixed attention must not reselect predicted segments')
                model.parent.segment_seed_expand_attention = reject_reselection
                try:
                    fixed = model(v, s, aux_valid=m, return_diagnostics=True)
                finally:
                    model.parent.segment_seed_expand_attention = original_reselection
                assert len(fixed['parent']['round_logits']) == 1
                assert len(fixed['parent']['round_diagnostics']) == 1
                fixed_round_checks += 1
                diag = fixed['parent']['round_diagnostics'][0]
                positions = torch.arange(2247)
                radius = model.parent.initial_radius_steps
                assert radius == plan['fixed_single_round']['initial_radius_steps']
                # Historical masks are all-true or all-false per chunk. In an
                # all-false chunk support collapses to the masked query itself.
                left = (positions - radius).clamp_min(0) if available else positions
                right = (positions + radius).clamp_max(2246) if available else positions
                assert torch.equal(diag['selected_window_start'], left)
                assert torch.equal(diag['selected_window_end'], right)
                fixed_support_checks += 2247
                preds['fixed_single_round'] = fixed['predictions'].numpy()
                model.parent.n_rounds = 2
                model.parent.ablation_config = SignalAblationConfig()
            if not available:
                for value in preds.values():
                    assert np.array_equal(value, preds['dynamic_two_round'])
                all_missing_checks += 1
            assert sorted(preds) == sorted(plan['variants'])
            for variant, pred in preds.items():
                score = metrics.core_metrics(pred[known], y[known])
                rows.append(dict(split_seed=seed, segment_id=segment, variant=variant,
                                 cached_sensor_available=available, valid_anchors=int(known.sum()),
                                 changed_vs_full=int((pred[known] != preds['dynamic_two_round'][known]).sum()), **score))
        assert all(torch.equal(before[k], value) for k, value in model.state_dict().items())
        print(json.dumps({'completed_split': seed, 'reference_disagreements': differences}), flush=True)
    assert differences == 0
    assert len(rows) == 30 * len(plan['variants'])
    table = pd.DataFrame(rows)
    table.to_csv(args.output / 'by_chunk.csv', index=False)
    keys = ['accuracy', 'macro_f1', 'edit', 'f1_10', 'f1_25', 'f1_50']
    splits, summaries = [], []
    for cohort in plan['cohorts']:
        subset = table
        per_cohort_counts[cohort] = int(len(subset[subset.variant == 'dynamic_two_round']))
        split = subset.groupby(['variant', 'split_seed'])[keys].mean().reset_index()
        assert split.groupby('variant').split_seed.nunique().eq(5).all()
        split.insert(0, 'cohort', cohort)
        splits.append(split)
        reference = split[split.variant == 'dynamic_two_round'].set_index('split_seed')
        for variant in plan['variants']:
            sub = split[split.variant == variant].set_index('split_seed')
            for key in keys:
                summaries.append(dict(cohort=cohort, variant=variant, metric=key,
                                      mean=float(sub[key].mean()), population_sd=float(sub[key].std(ddof=0)),
                                      mean_difference_vs_dynamic=float((sub[key] - reference[key]).mean())))
    pd.concat(splits, ignore_index=True).to_csv(args.output / 'by_split.csv', index=False)
    pd.DataFrame(summaries).to_csv(args.output / 'summary.csv', index=False)
    for identity in identities:
        assert sha(REPO / identity['path']) == identity['sha256']
    result = dict(status='PASSED', trained_models=0, optimizer_steps=0,
                  plan_sha256=sha(AUDIT / 'reports/window_attention_plan.json'),
                  script_sha256=sha(__file__), split_manifest_sha256=sha(AUDIT / 'reports/legacy_splits.json'),
                  reference_prediction_disagreements=differences, state_tensors_unchanged=True,
                  checkpoint_and_normalization_files_unchanged=True, checkpoint_identities=identities,
                  checkpoints=5, chunk_appearances=30, valid_anchor_appearances=67380,
                  cohort_chunk_appearances=per_cohort_counts,
                  no_cache_invariance_checks=all_missing_checks, variants=plan['variants'],
                  fixed_single_round_checks=fixed_round_checks, fixed_support_anchor_checks=fixed_support_checks,
                  fixed_predicted_segment_reselection_guard='PASSED',
                  interpretation='Fixed one-pass versus dynamic two-pass frozen inference; not matched independently trained ablations or independent tests.')
    (args.output / 'verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'checkpoint_identities'}, indent=2))


if __name__ == '__main__':
    main()
