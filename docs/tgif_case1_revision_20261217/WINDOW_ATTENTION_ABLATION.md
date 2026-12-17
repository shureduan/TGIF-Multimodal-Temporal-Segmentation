# Fixed-window versus dynamic-window attention

This is the single active Case 1 attention comparison. It follows the requested
definition: **fixed-window attention has one pass and never reselects a window
from predicted activity segments**. The final dynamic model has two passes.

## Exact implementation

| Property | Fixed-window attention | Dynamic-window attention |
|---|---|---|
| Passes | One | Two |
| First support | Constant radius of 15 feature steps, approximately ±2 s | Same initial candidate, then signal-controlled resizing |
| Signal-based shrinking/expansion | Disabled | Enabled in both passes |
| Predicted-segment reselection | Absent; no second pass | Second support starts from the detached first-pass predicted segment |
| Learned attention | Video Q → vibration K/V | Same |
| Visual projection / classifier | Same archived gated projection and MS-TCN | Same |
| Missing sensor context | Zero through the validity mask | Same |
| Weights | Existing DWA checkpoints, frozen | Same checkpoints, frozen |

Fixed supports are clipped only by sequence edges and missing-data barriers.
The historical masks are constant per chunk: all true for an existing cache,
all false otherwise. They do not establish true raw-data coverage within a cache.
The two-second FFT feature-extraction window is a separate preprocessing operation.

This differs from the earlier `no_resize` diagnostic: that earlier variant kept
two passes and still reselected the second support from predicted segments.
It is preserved in [historical diagnostics](HISTORICAL_DIAGNOSTICS.md), not
relabeled as this fixed-window control.

## Results

Both paths use all five archived split checkpoints and the same 30 validation
chunk appearances. There was no training, recalibration, checkpoint reselection
or outcome-dependent filtering. The plan was recorded before executing this
new comparison; this remains a post-hoc analysis of previously developed models.

| Frozen inference path | Accuracy (%) | Macro-F1 (%) | Edit | F1@0.10 (%) | F1@0.25 (%) | F1@0.50 (%) |
|---|---:|---:|---:|---:|---:|---:|
| Fixed-window, one pass | 91.4007 | 64.5533 | 90.5966 | 92.4921 | 92.1650 | 88.7764 |
| Dynamic-window, two passes | 91.3132 | 64.4947 | 90.2536 | 92.2167 | 91.7620 | 88.6456 |

Scores first average six chunks within each split, then average the five split
means equally. Population SD, per-split results and per-chunk results are in
[the numerical record](window_attention/summary.csv).

Fixed-window inference is slightly higher in all six mean metrics. Its
Accuracy and F1@0.50 differences are +0.0875 and +0.1308 percentage points,
respectively. These small descriptive differences do not establish statistical
significance. **This experiment does not support a dynamic-window performance
advantage.** The dynamic system remains the documented final implementation;
its retained status is not a claim that it is the highest-scoring variant.

## What the comparison establishes

The comparison checks two complete inference paths under identical saved weights.
It changes the number of passes, predicted-segment reselection and signal resizing
together. It is not an isolated test of resizing. Because the fixed path was not
trained independently, use the title **Frozen-model fixed-versus-dynamic attention
comparison**, or qualify any use of “ablation” with **at inference only**.

The fixed path uses weights optimized for the original two-pass model. It therefore
does not estimate the best achievable performance of a separately trained fixed
model. Annotation-assisted upstream alignment, shared visual normalization,
dependent validation splits and validation checkpoint selection remain in both
paths. No independent deployment accuracy or causal training benefit is inferred.

## Manuscript-ready paragraph

> We additionally compared fixed-window and dynamic-window attention at inference
> using the five archived multimodal checkpoints without retraining. The fixed
> path used a single approximately ±2-second support, retained learned video-to-
> vibration attention, disabled signal-driven resizing, and performed no second
> pass or predicted-segment window reselection. The dynamic path retained the
> original two-round procedure. On the same historical validation chunks, fixed
> and dynamic paths obtained mean Accuracies of 91.40% and 91.31%, Edit scores
> of 90.60 and 90.25, and F1@0.50 values of 88.78% and 88.65%, respectively.
> These frozen-weight results did not demonstrate a dynamic-window advantage.
> They compare complete inference paths rather than independently trained
> architectures and inherit the historical preprocessing and validation limitations.

## Reproduction and checks

```bash
python scripts/evaluate_tgif_window_attention.py \
  --feature-root /path/to/extracted_features \
  --vibration-root /path/to/data_vib_ts \
  --reference-predictions /path/to/paired_frame_predictions.csv \
  --output outputs/tgif_window_attention
```

The script requires the private historical arrays and NumPy, pandas, PyTorch and
scikit-learn. It uses the existing public checkpoint package. It does not train
or fit preprocessing. The inference guard raises an error if the fixed path
attempts predicted-segment reselection.

- [Plan fixed before this comparison](reports/window_attention_plan.json)
- [Per-chunk results](window_attention/by_chunk.csv)
- [Per-split results](window_attention/by_split.csv)
- [Six-metric means, SD and differences](window_attention/summary.csv)
- [Verification and hashes](window_attention/verification.json)
- [Comparison figure](figures/window_attention_comparison.svg)
- [Evaluation script](../../scripts/evaluate_tgif_window_attention.py)

Verification confirmed one fixed pass for all 30 chunk appearances and the
expected fixed supports at all 67,410 anchors. Dynamic predictions exactly match
the archived reference. All model tensors, checkpoints and normalization files
are unchanged. All 14 no-cache appearances produce identical fixed and dynamic
predictions. There were zero optimizer steps.
