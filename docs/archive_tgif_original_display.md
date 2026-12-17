# Archived TGIF homepage display (superseded for final Case 1)

These image annotations belong to an earlier display record. They have not been
mapped to the five saved DWA checkpoints and validation instances used by the
December 17 Case 1 audit. Do not combine these numbers with the current historical
90.24%/91.31% table or describe them as the final model's verified results.

The images are retained byte-for-byte for provenance. The following text records
what was previously displayed; it does not endorse an independent efficacy claim.

## Original annotations

The TGIF homepage values are transcribed from the annotations in
`assets/tgif_video_vs_multimodal.png`, as confirmed by the project owner. They
are not estimated from bar heights and were not recomputed in this release pass.

| Metric | Video-only (%) | Multimodal (%) | Change (percentage points) |
|---|---:|---:|---:|
| Accuracy | 91.9 | 92.5 | +0.6 |
| Edit score | 89.7 | 91.4 | +1.7 |
| Macro-F1 | 92.3 | 92.7 | +0.4 |
| Idle recall | 93.6 | 94.2 | +0.6 |
| Sewing recall | 91.8 | 92.3 | +0.5 |
| Handling recall | 87.7 | 88.2 | +0.5 |

The source figure contains error bars, but their statistical definition is not
available in the release materials. This document therefore does not assign a
seed count, standard deviation, confidence interval, or significance test to
them. It also does not add F1@50 because that value is not present in the
specified figure.

The timeline `assets/tgif_timeline_seed43.png` is explicitly labeled seed 43 and
“val good-vib, concatenated.” It contains two time panels, each approximately
0–900 seconds, with GT, pure-video, and multimodal tracks for idle, sewing, and
handling. It is used as a qualitative prediction trace only; no specific
boundary correction is inferred from the image.

This display has been superseded for final Case 1 reporting by the checkpoint-backed historical record linked in the current results page. The original image annotations alone do not supply a complete validation protocol.

