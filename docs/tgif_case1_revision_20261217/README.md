# Chapter 4: suggested revisions to Case 1

I reviewed our current Case 1 text against the implementation, saved results and
figures. The main changes I suggest are to make the data description, two-round
fusion process, validation protocol and result interpretation consistent
throughout the chapter. We can keep the existing structure and concise style,
with Case 1 supporting the paper's reusable middleware framework.

Below are my section-by-section comments. I have also prepared
[suggested replacement passages and captions](paper_handoff/cross_section_and_captions.md)
for the paragraphs that need updating.

## 4.1.1 Data collection

I suggest keeping the description of the four workstations and the camera and
accelerometer installation. The data count needs to be consistent: our retained
inputs contain **11 video/crop identifiers, divided into 66 approximately
five-minute analysis chunks**, rather than the 36 segments currently stated in
Section 4.1.2. These are analysis chunks, not 66 independently acquired recordings.

A short sentence connecting the workstations, video/crop identifiers and chunks
should be sufficient in the main text. I have included the
[recording and workstation mapping](reports/recording_ledger.csv) and
[chunk mapping](reports/chunk_ledger.csv) for the supplementary material.

## 4.1.2 Visual feature extraction

The manual-annotation description and the two visual streams can remain. I
suggest clarifying that the operator ROI is fixed for each video and comes from
the saved person-detection aggregation. The two streams each provide a
768-dimensional embedding, which are combined through the gated projection
into a 512-dimensional representation. This part of the existing description is
already broadly consistent with the model.

I would use “a pretrained VideoMAE encoder” for the cached features. We have not
established that all retained inputs share the specific VideoMAE V2 extraction
recipe currently described, so the more general wording matches what we can
verify. The sampling description only needs “approximately” added to the
one-second interval on either side of the anchor.

## 4.1.3 Vibration feature extraction

I suggest retaining the existing six-feature table and making a few local
corrections. RMS is calculated from the de-baselined acceleration magnitude;
the energy formulas need their implemented denominator range and small numerical
constant. The 20–40 Hz band can be described as an engineering feature range.
The stated 1,200–1,400 stitches/min corresponds to approximately 20–23.3 events/s,
so it does not explain the full 20–40 Hz range by itself.

We also need a short description of alignment and missing data. The historical
offsets were estimated using whole-recording Sewing annotations before the
training/validation split, without an independent synchronization check.
Accepted sensor windows used raw-sample zero filling and feature interpolation;
when a vibration cache was absent, the sensor context was zero and the visual
classification path continued. This distinguishes the actual saved processing
from a claim that every internal sensor gap was separately masked.

## 4.1.4 Multimodal fusion and activity classification

The first fusion paragraph describes an earlier model, so I suggest replacing
that paragraph with the actual two-round process. In the first round, visual
features attend to nearby vibration features, starting from an approximately
±2-second candidate support. Predicted activity intervals then provide the
candidate support for the second round. Signal statistics adjust the support
in both rounds, and both use the same MS-TCN.

The classifier input is the **512-dimensional visual representation concatenated
with a six-dimensional vibration context, giving 518 dimensions**. The existing
brief MS-TCN explanation can stay, with four stages, eight residual layers per
stage and 64 hidden channels. The old separate pre-classifier, reconstructed
two-feature vibration vector and 256-dimensional residual-fusion description
can be replaced by this shorter account.

## 4.1.5 Validation and results

I suggest describing the experiment as **five repeated segment-level validation
splits**, each using 60 training and six validation chunks from the same pool of
66. Training used Adam for up to 150 epochs. Checkpoints were selected by
validation F1@0.50 and reported on those same validation chunks; we did not use
an independent final test set. The current references to an unseen recording,
32/4 split and 200 epochs therefore need updating.

The methods should briefly acknowledge that related source recordings, including
some overlapping crops, occur across the partitions. Visual normalization was
also shared across splits without established training-only provenance. Together
with annotation-assisted alignment, these conditions mean that the percentages
should be interpreted as results of our existing retrospective validation.

We can retain the main comparison between the simpler full-frame video baseline
and the final video–vibration system:

| Configuration | Accuracy (%) | Edit (0–100) | F1@0.50 (%) |
|---|---:|---:|---:|
| Full-frame video baseline | 90.2374 | 90.1332 | 88.2958 |
| Final video + vibration DWA | 91.3132 | 90.2536 | 88.6456 |

The reported values average six chunks within each split and then the five
split means. I suggest using **Edit score**, defined as normalized Levenshtein
similarity with higher values indicating closer activity ordering. The differences
are **1.08 percentage points in Accuracy** and **0.12 Edit units**. The existing
0.2-unit Edit difference comes from subtracting rounded values.

These are differences between complete configurations. The visual inputs and
initialization also differ: the full-frame baseline was trained from scratch,
while the multimodal model used transferred temporal-layer initialization. I
would therefore describe the overall comparison without attributing the gain
specifically to vibration or dynamic-window attention.

## Method diagram and Figures 5–6

I have updated the [method diagram](figures/manuscript/case1_method_original_style.png)
while keeping the original layout and visual style. It now shows the correct
feature dimensions, concatenation and two-round flow. The overlapping windows,
center guides and 2/6/3-second examples illustrate candidate-size changes; those
durations are schematic rather than measured results.

[Figure 5](figures/manuscript/fig5_case1_evaluation.png) still contains only
Accuracy and Edit. Both vertical axes now run from 80 to 100, with the truncation
stated below the figure. The values are unchanged, and the error bars show
population standard deviations across the five splits.

[Figure 6](figures/manuscript/fig6_confusion_matrix.png) retains the single
multimodal confusion matrix. I corrected the Handling/Handling count from the
image's 23,372 to **23,322**, matching the saved predictions. Its caption should
refer to 67,380 labeled prediction instances from 30 validation-chunk appearances
across the five splits, representing 27 distinct chunk identifiers, rather than
four test segments.

I have also added a [GT/video/multimodal prediction timeline](timeline/) to
GitHub. It compares the same five-minute validation chunk in all three rows;
including it in the paper is optional. Its example-specific accuracies are
88.25% and 87.98%, which are separate from the overall averages above.

## Fixed-window and dynamic-window comparison

I suggest keeping this comparison in the supplementary material. The fixed
version uses one pass without signal-driven resizing or a second selection from
predicted intervals. Both versions reuse the same saved weights, so this is an
inference-only comparison rather than a separately trained ablation.

The fixed version is slightly higher in the [completed comparison](WINDOW_ATTENTION_ABLATION.md).
We can report that observation directly; it does not establish a dynamic-window
advantage. One sentence referring to the supplementary comparison is sufficient
for the main results section.

## Consistency with the Abstract, Discussion and Conclusion

I suggest retaining the paper's central argument: the middleware provides a
reusable structure for converting selected sensor inputs into shop-floor
information. Case 1 demonstrates the generation of activity timelines and
observed activity durations that can support later cycle-time analysis.

The small wording changes elsewhere should reflect the same scope. The 91.31%
Accuracy is a retrospective validation result, rather than an independent
deployment estimate. Reusing the pipeline structure in another environment still
requires local synchronization, labels, calibration and model training or
validation. Independent generalization, individual-item cycle-time accuracy and
downstream capacity estimates remain to be evaluated. This is consistent with
the existing Conclusion's discussion of training models for each manufacturer.
