# Minimal edits to the current manuscript

Reviewed source: `cas-dc-template.tex`, downloaded from the shared Overleaf
project on December 17, 2026. Line numbers below refer to that snapshot and may
move during editing. Preserve existing section headings, figure labels and the
Case 2 discussion. These are suggested edits, not changes already applied to
Overleaf. The paper remains a framework paper.

## Case 1 opening and method figure (lines 449–451)

Keep the explanation of stitching, handling and idling. Add one sentence after
the intended cycle-time breakdown:

> Here, the pipeline estimates the time spent in these activity states over the observed intervals; individual-item cycle boundaries and downstream production capacity were not independently evaluated.

The downloaded diagram still contains “To be updated,” three vibration features,
and residual fusion. Use the [corrected original-style diagram](../figures/manuscript/case1_method_original_style.png).
It preserves the pastel panels, temporal-window illustration, token groups and
horizontal layout, while correcting the feature dimensions and two-round flow.
The earlier [compact vector alternative](../figures/manuscript/case1_method.svg)
remains available, but is not the preferred replacement for this revision.
The window bars are schematic illustrations, not measured segment durations.
Overlapping shaded windows and dashed center-anchor guides connect the two rows.
The first-row 4-second candidates correspond to the initial ±2-second support;
the second-row 2-, 6- and 3-second examples illustrate candidate-size changes.
Signal-driven resizing still applies in both rounds. Do not report the example
durations as learned parameters or measured results.

Suggested caption:

> Case 1 middleware pipeline for extracting workstation activity information from video and vibration. Two attention/classification passes share the same temporal classifier; the second pass uses predicted activity intervals to revise the candidate vibration support. Historical preprocessing used annotation-assisted alignment, as described in Section 4.1.3.

## 4.1.1 Data collection (lines 453–473)

Keep the four-workstation and sensor-installation description. At the end add:

> The retained analysis data comprise 11 video/crop identifiers associated with the four workstations, partitioned into 66 approximately five-minute chunks. These chunks are analysis units rather than independent recordings; their workstation and source relationships are documented in the supplementary data ledger.

Use the existing [recording](../reports/recording_ledger.csv) and
[chunk](../reports/chunk_ledger.csv) ledgers for that supplement. Do not infer
11 independent acquisition sessions from 11 file identifiers.

## 4.1.2 Visual feature extraction (lines 475–482)

Delete the opening sentence claiming six recordings and 36 segments; the data
count is now stated in 4.1.1. Preserve the manual-annotation paragraph and the
centered 16-frame sampling description, using “approximately one second before
and after the anchor” for the temporal extent.

The fixed ROI and 1536-to-512 gated projection are already broadly consistent.
Only refine the ROI provenance:

> The operator stream uses a fixed crop for each video, obtained from the saved person-detection aggregation, rather than a frame-by-frame tracked hand region.

Replace the two sentences asserting a specific VideoMAE V2 pretraining recipe
and its claimed effect on shortcut learning with:

> Each stream was represented by a cached 768-dimensional embedding from a pretrained VideoMAE encoder.

Then keep the existing concatenation and gated-projection description. The
retained caches support this description; a homogeneous V2 extraction recipe
has not been established for all historical inputs. Use the verified VideoMAE
reference in [references_verified.bib](references_verified.bib), without claiming
a fresh end-to-end extraction run. Encoder/checkpoint provenance belongs in the
supplement, not a new main-text subsection.

## 4.1.3 Vibration feature extraction (lines 483–511)

Keep the existing paragraph and six-feature table. Make these local corrections:

- Define RMS using the **de-baselined acceleration magnitude**.
- In the table, use `log10(E20–40 + epsilon)` and add `epsilon` to each ratio denominator. Define `epsilon = 10^-12` and total energy over 0.5–150 Hz. The 30-Hz bin belongs to the upper sub-band. These are summed FFT-power features, not calibrated power spectral densities.
- Replace the claimed exact correspondence between 20–40 Hz and 1,200–1,400 stitches/min with: “The 20–40 Hz band was used as an engineering feature range for machine vibration.” The stated stitch-rate range corresponds to approximately 20–23.3 events/s and does not establish the full band's bounds.

After the table add this short alignment and missing-data description:

> Historical video–vibration offsets were estimated using whole-recording Sewing annotations before the training/validation split and were not independently verified. Accepted sensor windows used zero filling for missing raw samples and interpolation for missing feature rows; when no vibration cache was available, the sensor context was set to zero and visual classification continued. The reported results therefore concern a retrospective, annotation-assisted processing pipeline.

The commented-out “manually identified temporal offset” and “keeping flagged”
paragraphs are **not active manuscript claims**. Remove those stale comments or
leave them disabled; do not restore them as the method description. The saved
results do not support a claim that every internal sensor gap triggered video-only
fallback. The two-second vibration feature window remains separate from the
attention support described next.

## 4.1.4 Multimodal fusion and activity classification (lines 513–519)

Replace only the first, obsolete fusion paragraph with:

> Visual and vibration features were combined through two rounds of local attention and activity classification. In each round, the visual features act as queries to select and weight nearby vibration features. The resulting six-dimensional vibration context is concatenated with the 512-dimensional visual representation and passed to an MS-TCN. The first round starts with a candidate interval of approximately two seconds on either side of each visual anchor. Predicted activity intervals from this round define the candidate support for the second round, and vibration statistics adjust the support in both rounds. The same classifier is reused to produce the final stitching, handling and idling labels. This process operates on precomputed vibration descriptors; it does not re-extract raw vibration features for each predicted activity interval. When a vibration cache is unavailable, the classifier continues with zero sensor context.

Keep the following MS-TCN explanation. Change its final sentence to:

> In the configuration adopted here, the network comprises four stages, each with eight dilated residual layers and 64 hidden channels, and takes a 518-dimensional fused input.

Replace the `(citation)` placeholder with the verified MS-TCN reference. Replace
the final training paragraph with:

> The 66 chunks were used in five repeated segment-level splits, with 60 training and six validation chunks per split. Models were trained using Adam for up to 150 epochs, with checkpoints selected by validation F1@0.50. The same validation chunks were used for reporting; there was no independent final test set. Source recordings, including some overlapping crops, occurred in both partitions, and the historical visual normalization was shared across splits without established training-only provenance. These results are therefore descriptive validation summaries. The full-frame video baseline was trained from scratch, whereas the multimodal model used transferred temporal-layer initialization; the detailed configurations are documented in the supplement.

This is enough main-text detail. Keep controller thresholds, full loss equations,
normalization provenance, split seeds and initialization inventories in the
[technical reference](../TECHNICAL_AUDIT_REFERENCE.md).

## 4.1.5 Results and Figure 5 (lines 521–534)

Keep the pure-video versus final-multimodal comparison and the two metrics.
Replace the first results paragraph with:

> The full-frame video model was used as a simple baseline for comparison with the final video–vibration pipeline under the historical validation protocol described above. Figure 5 reports Accuracy and Edit score. Accuracy is the proportion of correctly classified labeled visual anchors. Edit score is the normalized Levenshtein similarity between the predicted and reference sequences of activity labels after consecutive repetitions are collapsed; it ranges from 0 to 100, with higher values indicating closer agreement in activity ordering. Scores were calculated per chunk, averaged over six validation chunks in each split, and then averaged over the five splits. The multimodal pipeline obtained 91.31% Accuracy and an Edit score of 90.25, compared with 90.24% and 90.13 for the full-frame video baseline. The differences of 1.08 percentage points and 0.12 Edit units describe the complete configurations and cannot be attributed to an individual fusion component.

Use the existing LaTeX figure reference in place of the literal “Figure 5.”
The [updated two-panel figure](../figures/manuscript/fig5_case1_evaluation.svg)
retains the saved data and metric selection; it corrects the Edit label, uses an
80–100 vertical range in both panels, and shows split variability. It is also available as
[PDF](../figures/manuscript/fig5_case1_evaluation.pdf) and
[PNG](../figures/manuscript/fig5_case1_evaluation.png).

Suggested caption:

> Accuracy and Edit score for the full-frame video baseline and final video–vibration pipeline under historical repeated segment-level validation. Bars show means across five splits after averaging six chunks within each split; error bars show population standard deviations. Both vertical axes are truncated to 80–100 for visibility. The preprocessing and validation limitations described in Sections 4.1.3–4.1.4 apply.

The existing 0.2-point Edit claim comes from subtracting rounded values. Use the
unrounded difference, 0.12 score units. Edit is not an error distance or a
percentage of correctly recognized cycles.

## Figure 6 and its accompanying paragraph (lines 536–542)

Keep a single confusion matrix for the final multimodal model. Replace “across
the four test segments” with “pooled across the five repeated validation splits.”
Keep the reported 7.9% stitching-to-handling and 7.5% handling-to-stitching rates,
but use “labeled anchors” rather than raw video frames.

The downloaded figure contains a transcription error: the Handling/Handling
cell displays **23,372**, while the saved predictions contain **23,322**. The
[corrected figure](../figures/manuscript/fig6_confusion_matrix.svg) retains the
original class order and one-panel format, with the count corrected. It is also
available as [PDF](../figures/manuscript/fig6_confusion_matrix.pdf) and
[PNG](../figures/manuscript/fig6_confusion_matrix.png). No predictions were changed.

Suggested caption:

> Confusion matrix of the final multimodal model, pooled over five repeated validation splits: 30 chunk appearances, 27 distinct chunk identifiers and 67,380 labeled prediction instances. Repeated selections are retained. Rows show reference classes and columns predicted classes; percentages are normalized within each row. Stitching and idling correspond to the code labels Sewing and Idle.

## Optional prediction timeline

The [three-row timeline](../timeline/) compares GT, the full-frame video baseline
and the final multimodal model on the same `station3_seg02` validation chunk in
split 43. It is now displayed on GitHub; adding it to the paper is optional.
Keep the example-specific scores and caption supplied with the figure. Do not
present the older full 30-minute station3 trajectory as entirely held out.

## Fixed versus dynamic window comparison: supplement

Keep the single requested control in the supplement, without a new main-text
algorithm section. An optional one-sentence main-text reference is sufficient:

> A supplementary comparison using the same frozen checkpoints found similar performance for one-pass fixed-window and two-pass dynamic-window inference, with slightly higher scores for the fixed path; it did not establish a dynamic-window advantage.

The [supplementary comparison](../WINDOW_ATTENTION_ABLATION.md) specifies that
fixed inference has no second-pass window reselection and that neither model
was retrained for this comparison. It is not an independently trained ablation.

## Abstract (line 151)

Keep the abstract's framework contribution. Replace only the sentence beginning
“Each pipeline achieved over 90% accuracy” with:

> The two case studies illustrate the extraction of operator activity and sewing needle condition information, with Case 1 achieving 91.31% mean accuracy under retrospective, annotation-assisted segment-level validation.

This leaves Case 2's numerical findings to its own results section and avoids
claiming a common independent-test protocol. No DWA mechanics are needed here.

## Discussion (lines 659–665)

Keep the task-to-information-to-middleware argument and the sensor-cost paragraph.
Replace only “Both classification tasks achieved more than 90% accuracy on the
test set” and its attached inference with:

> The two cases illustrate how the middleware can derive the targeted shop-floor information. For Case 1, the 91.31% mean accuracy is a historical validation result subject to annotation-assisted preprocessing and dependent data splits, rather than an independent deployment estimate.

Replace “the core pipeline ... can be reused without significant modifications”
with:

> The pipeline structure and component roles can be reused, while synchronization, labels, calibration and model training or validation must be adapted to the new manufacturing environment.

Treat the earlier examples of applying a pipeline with different labels as
examples of this adaptation, not demonstrated transfer of the trained model.
The existing Conclusion already mentions training models for each manufacturer;
retain that point and make the Discussion consistent with it.

## Conclusion (lines 669–681)

Keep the current framework-focused conclusion and future-work directions.
Add one sentence to its existing limitations paragraph:

> Case 1 demonstrates the generation of activity information, while independent generalization and the accuracy of derived item-level cycle times or capacity estimates remain to be evaluated.

Do not insert the long technical audit or an attention-ablation summary here.
The proposed wording corrects the evidence scope while preserving the paper's
intended contribution.
