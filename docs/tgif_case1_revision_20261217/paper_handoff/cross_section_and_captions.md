# Suggested wording for Chapter 4

I have drafted the passages below for the parts of Case 1 that need to match
our implementation and results. They follow the same section order as the
current manuscript. I suggest keeping the existing headings, figure references
and Case 2 text, and using these passages where the description needs correcting.

## Case 1 opening and method figure

I would keep the explanation of stitching, handling and idling. To clarify what
we evaluated, I suggest adding this sentence after the intended cycle-time breakdown:

> Here, the pipeline estimates the time spent in these activity states over the observed intervals; individual-item cycle boundaries and downstream production capacity were not independently evaluated.

I have replaced the diagram's “To be updated” placeholder and corrected its
feature dimensions and fusion flow in the [updated original-style diagram](../figures/manuscript/case1_method_original_style.png).
It preserves the pastel panels, temporal-window illustration, token groups and
horizontal layout, while correcting the feature dimensions and two-round flow.
The earlier [compact vector alternative](../figures/manuscript/case1_method.svg)
remains available, but is not the preferred replacement for this revision.
The window bars are schematic illustrations, not measured segment durations.
Overlapping shaded windows and dashed center-anchor guides connect the two rows.
The first-row 4-second candidates correspond to the initial ±2-second support;
the second-row 2-, 6- and 3-second examples illustrate candidate-size changes.
Signal-driven resizing still applies in both rounds. I would describe these
durations as illustrative candidates rather than learned parameters or measured results.

Suggested caption:

> Case 1 middleware pipeline for extracting workstation activity information from video and vibration. Two attention/classification passes share the same temporal classifier; the second pass uses predicted activity intervals to revise the candidate vibration support. Historical preprocessing used annotation-assisted alignment, as described in Section 4.1.3.

## 4.1.1 Data collection

I suggest keeping the four-workstation and sensor-installation description and
adding the following sentence at the end:

> The retained analysis data comprise 11 video/crop identifiers associated with the four workstations, partitioned into 66 approximately five-minute chunks. These chunks are analysis units rather than independent recordings; their workstation and source relationships are documented in the supplementary data ledger.

The [recording](../reports/recording_ledger.csv) and
[chunk](../reports/chunk_ledger.csv) mappings can support this statement in the
supplement. The 11 file identifiers do not establish 11 independent acquisition sessions.

## 4.1.2 Visual feature extraction

With the data count clarified in 4.1.1, I suggest removing the opening sentence
about six recordings and 36 segments here. The manual-annotation paragraph and
centered 16-frame sampling description can stay, with “approximately one second
before and after the anchor” describing the temporal extent.

The fixed ROI and 1536-to-512 gated projection are already broadly consistent.
I would only clarify the ROI's source:

> The operator stream uses a fixed crop for each video, obtained from the saved person-detection aggregation, rather than a frame-by-frame tracked hand region.

For the two sentences about the specific VideoMAE V2 pretraining recipe and
shortcut learning, I suggest the following shorter description:

> Each stream was represented by a cached 768-dimensional embedding from a pretrained VideoMAE encoder.

The existing concatenation and gated-projection description can then remain.
The retained caches support this account, while a homogeneous V2 extraction
recipe has not been established for all inputs. I have included the VideoMAE
reference in [references_verified.bib](references_verified.bib). The extraction
and checkpoint details can stay in the supplement; we have not rerun the full
feature-extraction pipeline for this revision.

## 4.1.3 Vibration feature extraction

I would keep the existing paragraph and six-feature table, with these local corrections:

- Define RMS using the **de-baselined acceleration magnitude**.
- In the table, use `log10(E20–40 + epsilon)` and add `epsilon` to each ratio denominator. Define `epsilon = 10^-12` and total energy over 0.5–150 Hz. The 30-Hz bin belongs to the upper sub-band. These are summed FFT-power features, not calibrated power spectral densities.
- Replace the claimed exact correspondence between 20–40 Hz and 1,200–1,400 stitches/min with: “The 20–40 Hz band was used as an engineering feature range for machine vibration.” The stated stitch-rate range corresponds to approximately 20–23.3 events/s and does not establish the full band's bounds.

After the table, I suggest adding this short description of alignment and missing data:

> Historical video–vibration offsets were estimated using whole-recording Sewing annotations before the training/validation split and were not independently verified. Accepted sensor windows used zero filling for missing raw samples and interpolation for missing feature rows; when no vibration cache was available, the sensor context was set to zero and visual classification continued. The reported results therefore concern a retrospective, annotation-assisted processing pipeline.

I also noticed that the older “manually identified temporal offset” and
“keeping flagged” paragraphs are commented out. I would leave them out, since
they do not describe the processing used for these results. In particular,
internal sensor gaps were not all handled by video-only fallback. The two-second
vibration feature window is separate from the attention support described next.

## 4.1.4 Multimodal fusion and activity classification

For the first fusion paragraph, I suggest the following replacement:

> Visual and vibration features were combined through two rounds of local attention and activity classification. In each round, the visual features act as queries to select and weight nearby vibration features. The resulting six-dimensional vibration context is concatenated with the 512-dimensional visual representation and passed to an MS-TCN. The first round starts with a candidate interval of approximately two seconds on either side of each visual anchor. Predicted activity intervals from this round define the candidate support for the second round, and vibration statistics adjust the support in both rounds. The same classifier is reused to produce the final stitching, handling and idling labels. This process operates on precomputed vibration descriptors; it does not re-extract raw vibration features for each predicted activity interval. When a vibration cache is unavailable, the classifier continues with zero sensor context.

The following MS-TCN explanation can stay. I would update its final sentence to:

> In the configuration adopted here, the network comprises four stages, each with eight dilated residual layers and 64 hidden channels, and takes a 518-dimensional fused input.

The `(citation)` placeholder can use the MS-TCN reference included in the
bibliography file above. For the final training paragraph, I suggest:

> The 66 chunks were used in five repeated segment-level splits, with 60 training and six validation chunks per split. Models were trained using Adam for up to 150 epochs, with checkpoints selected by validation F1@0.50. The same validation chunks were used for reporting; there was no independent final test set. Source recordings, including some overlapping crops, occurred in both partitions, and the historical visual normalization was shared across splits without established training-only provenance. These results are therefore descriptive validation summaries. The full-frame video baseline was trained from scratch, whereas the multimodal model used transferred temporal-layer initialization; the detailed configurations are documented in the supplement.

I think this gives enough detail for the main text. Controller thresholds,
loss equations, normalization, split seeds and initialization details are
available in the [technical reference](../TECHNICAL_AUDIT_REFERENCE.md).

## 4.1.5 Results and Figure 5

I suggest keeping the pure-video versus final-multimodal comparison and the
two metrics, with the first results paragraph revised as follows:

> The full-frame video model was used as a simple baseline for comparison with the final video–vibration pipeline under the historical validation protocol described above. Figure 5 reports Accuracy and Edit score. Accuracy is the proportion of correctly classified labeled visual anchors. Edit score is the normalized Levenshtein similarity between the predicted and reference sequences of activity labels after consecutive repetitions are collapsed; it ranges from 0 to 100, with higher values indicating closer agreement in activity ordering. Scores were calculated per chunk, averaged over six validation chunks in each split, and then averaged over the five splits. The multimodal pipeline obtained 91.31% Accuracy and an Edit score of 90.25, compared with 90.24% and 90.13 for the full-frame video baseline. The differences of 1.08 percentage points and 0.12 Edit units describe the complete configurations and cannot be attributed to an individual fusion component.

The existing LaTeX figure reference can replace the literal “Figure 5” in this draft.
The [updated two-panel figure](../figures/manuscript/fig5_case1_evaluation.svg)
retains the saved data and metric selection; it corrects the Edit label, uses an
80–100 vertical range in both panels, and shows split variability. It is also available as
[PDF](../figures/manuscript/fig5_case1_evaluation.pdf) and
[PNG](../figures/manuscript/fig5_case1_evaluation.png).

Suggested caption:

> Accuracy and Edit score for the full-frame video baseline and final video–vibration pipeline under historical repeated segment-level validation. Bars show means across five splits after averaging six chunks within each split; error bars show population standard deviations. Both vertical axes are truncated to 80–100 for visibility. The preprocessing and validation limitations described in Sections 4.1.3–4.1.4 apply.

The existing 0.2-point Edit difference comes from subtracting rounded values.
I suggest using the unrounded difference, 0.12 score units, and describing Edit
as sequence similarity rather than an error distance or a percentage of correctly
recognized cycles.

## Figure 6 and its accompanying paragraph

I would keep a single confusion matrix for the final multimodal model and
change “across the four test segments” to “pooled across the five repeated
validation splits.” The reported 7.9% stitching-to-handling and 7.5%
handling-to-stitching rates can stay, with “labeled anchors” describing the
scoring units instead of raw video frames.

I found one transcription error in the current figure: the Handling/Handling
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
I suggest using its example-specific scores and the supplied caption if we
include it. Only this chunk from the older 30-minute station3 trajectory belongs
to the validation set for that split.

## Fixed versus dynamic window comparison: supplement

I suggest placing this comparison in the supplement and referring to it with
one sentence in the main text if needed:

> A supplementary comparison using the same frozen checkpoints found similar performance for one-pass fixed-window and two-pass dynamic-window inference, with slightly higher scores for the fixed path; it did not establish a dynamic-window advantage.

The [supplementary comparison](../WINDOW_ATTENTION_ABLATION.md) specifies that
fixed inference has no second-pass window reselection and that neither model
was retrained for this comparison. It is not an independently trained ablation.

## Abstract

The abstract's framework contribution can stay as written. For the sentence
beginning “Each pipeline achieved over 90% accuracy,” I suggest:

> The two case studies illustrate the extraction of operator activity and sewing needle condition information, with Case 1 achieving 91.31% mean accuracy under retrospective, annotation-assisted segment-level validation.

This leaves Case 2's numerical findings in its own results section and makes
Case 1's evaluation setting clear. I do not think we need DWA details in the abstract.

## Discussion

I would retain the task-to-information-to-middleware argument and the sensor-cost
paragraph. The sentence beginning “Both classification tasks achieved more than
90% accuracy on the test set” can be revised to:

> The two cases illustrate how the middleware can derive the targeted shop-floor information. For Case 1, the 91.31% mean accuracy is a historical validation result subject to annotation-assisted preprocessing and dependent data splits, rather than an independent deployment estimate.

For “the core pipeline ... can be reused without significant modifications,”
I suggest:

> The pipeline structure and component roles can be reused, while synchronization, labels, calibration and model training or validation must be adapted to the new manufacturing environment.

The earlier examples of applying a pipeline with different labels can then be
read as examples of adaptation. The existing Conclusion already mentions
training models for each manufacturer; this wording would make the Discussion
consistent with that point.

## Conclusion

I suggest keeping the current framework-focused conclusion and future-work
directions, with one sentence added to the existing limitations paragraph:

> Case 1 demonstrates the generation of activity information, while independent generalization and the accuracy of derived item-level cycle times or capacity estimates remain to be evaluated.

This keeps the conclusion focused on the framework and the information it
produces, while leaving further validation as future work.
