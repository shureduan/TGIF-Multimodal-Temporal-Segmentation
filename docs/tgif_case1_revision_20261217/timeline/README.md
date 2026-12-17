# GT, pure-video baseline and multimodal prediction timeline

![Three aligned activity timelines](gt_video_multimodal_timeline.png)

[Vector PDF](gt_video_multimodal_timeline.pdf) · [SVG](gt_video_multimodal_timeline.svg) · [PNG](gt_video_multimodal_timeline.png)

The figure compares ground truth, the simpler full-frame video baseline, and the
final video + vibration model on **the same 2,247 visual anchors** in
`station3_seg02`, under historical split seed 43. It spans approximately five
minutes. The source clip's cached anchors start near 599.8 seconds; the displayed
axis is elapsed time within the chunk.

This chunk is the validation portion of the previously documented station3,
split-43 qualitative timeline. The rest of that older 30-minute display contains
training chunks and is excluded here. Selection follows that existing example,
not a search for the largest multimodal advantage.

| Configuration | Accuracy on this chunk (%) |
|---|---:|
| Full-frame video baseline | 88.2510 |
| Final video + vibration | 87.9840 |

These are example-specific scores, not the overall five-split means of 90.2374%
and 91.3132%. The multimodal prediction is slightly lower on this example. No
smoothing, boundary adjustment, relabeling or retraining was applied. Every
anchor and both predictions are preserved, including disagreements with GT.

The plot uses one shared class mapping and color palette: Sewing/Stitching is
red, Handling blue, and Idle/Idling green. The baseline is the archived full-frame
video model, not the dual-ROI video comparator or the zero-sensor inference path.
A vibration cache is available for this chunk.

Suggested caption:

> Ground-truth and predicted activity timelines for the same approximately five-minute historical validation chunk (station3_seg02, split 43). Rows show GT, the full-frame video baseline and the final video–vibration model. Colors denote stitching, handling and idling. Accuracy values apply only to this example. Predictions are shown at their original cached-anchor resolution without smoothing. This is segment-level validation with the previously described preprocessing and source-dependence limitations, not an independent deployment test.

The saved CSV's elapsed timestamps define the shared horizontal axis. The final
cell extends by the median anchor interval; widths indicate feature-anchor time
support, not independently annotated item-level cycle durations.

## Data and verification

- [Exact selected labels and predictions](selected_predictions.csv)
- [Source hash, selection rule and class mapping](provenance.json)
- [Plot checks and recounted accuracies](timeline_verification.json)

The source prediction-table checksum matches the frozen split manifest. All GT
labels were checked against the cached annotation array, and both accuracies
match the published per-chunk audit. No source video or sensor recordings are
included. Both model predictions were already stored in the archived paired
comparison; this update renders them without new model inference.

Reproduce the plot from the repository root:

```bash
python scripts/plot_tgif_prediction_timeline.py --output outputs/tgif_prediction_timeline
```

The script uses the small public CSV in this directory and requires NumPy and
Matplotlib. Private feature caches are not needed to regenerate the figure.
