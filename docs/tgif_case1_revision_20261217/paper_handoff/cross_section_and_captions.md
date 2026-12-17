# Cross-section wording, captions and editorial replacements

These English passages accompany the [complete revision guide](../README.md).
They are proposed replacements, not line-by-line edits to the latest shared
Overleaf manuscript, which has not been accessed or compiled. Preserve the
collaborator's labels, Case 2 text and reference keys when merging.

## Abstract

Preferred wording without a central numerical efficacy claim:

> Case 1 illustrates the integration of cached visual features and vibration descriptors into workstation activity timelines using two-round dynamic-window attention and a shared temporal classifier. Its archived results are reported as retrospective, label-assisted segment-level validation, rather than an independent assessment of deployment accuracy or the isolated contribution of dynamic-window attention.

If numerical results are included, retain their scope in the same passage:

> In the retrospective Case 1 illustration, the archived full-frame and multimodal configurations obtained mean segment-level validation accuracies of 90.24% and 91.31%, respectively. Historical processing used activity-label-assisted synchronization and dependent validation splits, so these values are descriptive and do not establish an independent fusion benefit.

## Highlights

- A documented pipeline converts cached workstation observations into activity timelines.
- Two-round dynamic-window attention reuses one temporal classifier across both rounds.
- A frozen-weight comparison distinguishes single-pass fixed attention from two-pass dynamic attention.

Do not claim demonstrated dynamic-window superiority, unseen-workstation accuracy
above 90%, or verified capacity improvements. Case 2 requires its own evidence.

## Discussion

> The TGIF results demonstrate that the archived implementation and its saved outputs can be reproduced, but their evidential scope is limited. Temporal alignment used activity annotations before the segment-level split; the fixed visual normalization was not documented as split-exclusive; and validation chunks had same-source training counterparts, including known overlapping crops. Checkpoints were also selected and summarized on the same validation data. These conditions prevent interpretation of the reported percentages as independent deployment accuracies.
>
> The main table compares a simpler full-frame video pipeline with the final video–vibration system. Their ROI inputs, gating, vibration features, fusion and temporal initialization differ. The 1.08-percentage-point Accuracy difference therefore cannot be attributed specifically to DWA. Earlier comparator configurations and diagnostics remain in the supplementary historical record; they do not establish a consistent isolated component advantage.
>
> The single active attention comparison used the same archived weights for a one-pass fixed-window path and the original two-pass dynamic path. The fixed path did not resize its support from sensor statistics and did not reselect a second window from predicted activity segments. Fixed inference obtained slightly higher mean Accuracy, Edit and F1@0.50. Consequently, this comparison did not demonstrate a dynamic-window advantage. It compares complete inference paths rather than independently trained architectures and inherits the historical validation dependencies.
>
> Separate retrospective workstation-held-out video audits use different exclusions and evaluation rules and are retained in the supplementary record. Their lower results cannot be paired with the historical 91.31% multimodal score or used to compute a fusion gain. They provide additional reason to avoid interpreting the historical near-90% values as evidence of unseen-workstation generalization.
>
> Activity durations derived from these predictions are possible middleware outputs, not evidence that individual-item cycle time or production capacity has been validated. Original acquisition-session metadata, independently supported synchronization and appropriately separated evaluation data remain necessary for those claims. The present case supports an implementation illustration with explicit limitations; it does not establish universal superiority of the multimodal configuration.

The supplementary historical record retains the earlier dual-ROI video result,
two-pass no-resizing diagnostic and stricter video audits. Do not delete those
records or claim that all stricter evaluations reached the historical scores.

## Conclusion

> Case 1 provides a reproducible retrospective illustration of how visual and vibration representations can be combined to generate workstation activity timelines. The saved system comparison is descriptive because of label-assisted preprocessing, dependent validation splits and differences between the model configurations. A frozen-weight fixed-versus-dynamic attention comparison did not demonstrate a dynamic-window performance advantage. Independent generalization, isolated DWA gains and downstream production-capacity benefits are not established by this case.

## Figure 5: main system comparison

> **Historical repeated segment-level validation of two system configurations.** The full-frame baseline uses a 768-dimensional global VideoMAE stream and scratch initialization; the multimodal configuration uses global and operator streams, vibration descriptors and transferred WEAR temporal-residual layers. Each of five split seeds selects six validation chunks from a pool of 66. Bars show the mean of the five split-level values after averaging six chunks within each split; error bars show the population standard deviation across splits. Checkpoints were selected on these same validation data. Historical preprocessing used activity-label-assisted sensor alignment and shared visual normalization, and same-source or overlapping crops could occur in training and validation. These are descriptive validation results, not an independent test or an isolated fusion ablation. Accuracy and F1 are percentages; Edit is a score on a 0–100 scale, with higher values better.

Retain the original values and use the corrected zero-based axes. Do not rename
SD as a confidence interval or as variability across model initialization seeds.

## Figure 6: confusion matrices

> **Historical pooled validation confusion matrices.** Each matrix contains 67,380 valid prediction instances from the same five repeated validation draws. The 30 chunk appearances comprise 27 distinct chunk IDs, with repeated selections retained; distinct IDs do not establish physical independence between crops. Rows indicate reference labels and columns predicted labels, ordered Idle, Sewing and Handling. Cell percentages are row-normalized, and both panels use the same color scale. Counts and percentages are retained from the archived experiment. The label-assisted preprocessing, checkpoint-selection and dependence limitations described in Figure 5 apply.

## Case 1 method diagram

> **Implemented historical Case 1 processing flow.** A gated projection maps two cached 768-dimensional visual streams to 512 dimensions. Each round uses video queries and sensor keys with six-dimensional sensor values, concatenates the resulting context with the visual vector, and applies the same four-stage MS-TCN. The first round starts from an approximately ±2-second candidate support; the second starts from detached first-round predicted segments. The signal controller adjusts support in both rounds. The preprocessing branch explicitly records the historical use of activity annotations for time alignment and interpolation of missing sensor features. The classifier's use of predicted segments must not be confused with upstream label-assisted preprocessing. Zero sensor context applies to unavailable caches; historical masks did not identify all raw gaps inside available caches. This is an implementation diagram, not evidence of independent predictive validity.

## Single attention-comparison figure or table

> **Frozen-model fixed-versus-dynamic attention comparison.** Fixed attention uses one approximately ±2-second support and one classification pass, without signal-driven resizing or predicted-segment reselection. Dynamic attention retains both original passes, signal resizing and predicted-segment reselection. Both paths use the same five archived DWA checkpoints and the same historical validation chunks, without training or recalibration. Metrics average six chunks within each split and then five split means equally; error bars show population SD, not confidence intervals. This compares complete inference paths, not independently trained architectures. Historical annotation-assisted preprocessing, dependent splits and validation checkpoint selection apply. Fixed inference is slightly higher in this comparison; a dynamic-window advantage is not established.

Use the [completed comparison paragraph](../WINDOW_ATTENTION_ABLATION.md#manuscript-ready-paragraph)
for the Results section. Keep this table separate from the main video-versus-
multimodal system table.

## If retaining the old 30-minute timeline

> Qualitative reconstruction of the station3 timeline with the saved split-43 checkpoints. Only station3_seg02 belonged to that split's validation set; the other displayed chunks were used for training. This mixed training/validation timeline is not a fully held-out 30-minute evaluation.

Mark training and validation intervals inside the figure, restrict it to the
confirmed validation chunk, or move the full timeline to an implementation
illustration. Do not call the entire sequence unseen.

## Manuscript-wide replacement checklist

| Search phrase | Required correction for Case 1 |
|---|---|
| test / unseen recording / four test segments | Five repeated 60/6 segment-level validation draws; no independent final test |
| 32 segments / 200 epochs / five model seeds | 66 chunks; 150-epoch budget; five split seeds and one model seed, 0 |
| synchronized / label-free / no leakage | Historical alignment used whole-recording Sewing annotations before splitting |
| per-frame missing mask / all gaps excluded | Historical file-level availability with internal filling/interpolation; distinguish runtime capability |
| fixed-window first round of the final model | Initial candidate is fixed, but the final model resizes it |
| fixed-window control with a second prediction-based window | Incorrect: the active fixed control has exactly one pass and no reselection |
| no-resize = fixed-window control | Earlier no-resize retained two passes; preserve it as a different archived diagnostic |
| independent pre-classifier / 2→64 / 256-D residual fusion | Final DWA has shared two-pass MS-TCN and 512+6=518-D input |
| Edit Distance | Edit score, 0–100, higher is better |
| DWA improves Accuracy by 1.08% | A 1.08-percentage-point difference between complete historical configurations |
| ablation proves dynamic attention superior | Unsupported by the completed frozen comparison; report its actual direction |
| retrained fixed-window baseline | The current fixed path reuses frozen DWA weights; no retraining occurred |
| cycle-time / capacity improvement | Activity-duration output or potential downstream use, unless separately validated |
| both cases have independent test sets | Describe Case 1 and Case 2 separately using their actual protocols |
