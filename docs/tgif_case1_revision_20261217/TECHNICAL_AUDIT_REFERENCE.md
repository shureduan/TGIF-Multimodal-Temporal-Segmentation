# TGIF Case 1: detailed technical audit reference

The final Case 1 system is **video plus vibration with two-round dynamic-window
attention and a shared MS-TCN**. The main results table compares the full-frame
video baseline with this final multimodal system. The single active attention
comparison is **fixed-window, one-pass attention versus dynamic-window, two-pass
attention**, evaluated using the existing frozen checkpoints.

This guide aligns the manuscript, code, figures and saved experimental record.
No model was retrained for this revision. “Revised multimodal system” refers to
the clarified description and reporting of the saved implementation; it must
not imply newly trained weights or a newly validated preprocessing pipeline.
This detailed audit predates the authenticated manuscript review. It is retained
as a technical reference, not a request to expand or replace the paper's Case 1.
The [current manuscript guide](README.md) and
[minimal paragraph edits](paper_handoff/cross_section_and_captions.md) supersede
its editorial scope. The current source was read on December 17, 2026; Overleaf
has not been edited or compiled. Detailed equations and diagnostics belong in
the supplement or repository when needed.

## 1. One consistent account throughout the paper

| Item | Required Case 1 description |
|---|---|
| Final multimodal system | Two cached 768-D VideoMAE streams; learned gated projection 1536→512; six vibration descriptors; video-query attention; 512+6=518-D classifier input; two shared rounds; probe beta=0 |
| Main video baseline | Global/full-frame VideoMAE 768→512 followed by MS-TCN, trained from scratch; a simpler input/fusion pipeline |
| Dynamic first pass | Approximately ±2-second candidate support, then signal-driven resizing and attention |
| Dynamic second pass | Detached first-pass predicted segment supplies the candidate; resize, attend and apply the same MS-TCN again |
| Fixed attention control | One pass with an approximately ±2-second fixed support; no signal-driven resizing, second pass or predicted-segment reselection |
| Control's training status | Existing DWA weights reused at inference; not a separately trained fixed-window model |
| Data units | Four distinct workstations, 11 recording/crop IDs, six 2,247-anchor chunks per ID: 66 approximately five-minute chunks |
| Historical validation | Five repeated 60/6 training/validation draws; split seeds 41/11/43/17/53; model initialization seed always 0; no separate final test |
| Checkpoint choice | Highest mean per-chunk validation F1@0.50 over a 150-epoch training budget; that same validation set provides reported scores |
| Historical preprocessing | Whole-recording Sewing annotations assisted alignment/cache selection before splitting; shared visual normalization; processed sensor statistics fitted from training chunks |
| Missing sensor behavior | Missing cache → all-false mask and zero sensor context; existing caches contain historically filled/interpolated gaps without a trustworthy raw-gap mask |
| Statistical unit | Per-chunk metrics → six-chunk split mean → mean and population SD across five splits |
| Evidence scope | Retrospective system illustration and descriptive historical validation; no independent deployment or isolated component-efficacy claim |

The earlier four-feature, 256-D residual-fusion `handling4` model and the WEAR
v3/v4 studies remain separate configurations. Do not combine their dimensions,
preprocessing, evaluation protocols or component results with this Case 1.

## 2. Main results table: video baseline versus final multimodal system

| Historical configuration | Accuracy (%) | Edit (0–100) | F1@0.50 (%) |
|---|---:|---:|---:|
| Full-frame video baseline | 90.2374 | 90.1332 | 88.2958 |
| Final video + vibration DWA | 91.3132 | 90.2536 | 88.6456 |

Use this two-row table in the main comparison. The corresponding differences
are +1.0757 Accuracy percentage points, +0.1203 Edit units and +0.3498 F1@0.50
percentage points. These are differences between complete historical system
configurations. ROI inputs, gating, vibration, fusion and temporal initialization
change together; the differences cannot be attributed specifically to DWA.

The [main numerical table](reports/main_comparison.csv) includes all six metrics
and population SD. The [supplementary historical record](HISTORICAL_DIAGNOSTICS.md)
preserves the earlier dual-ROI comparator, previous inference diagnostics and
separate stricter protocols. The visually closer dual-ROI comparator already
performs similarly; simplifying the main display does not remove this limitation.

The former homepage's 91.9%/92.5% image annotations are a different, unlinked
historical display, not these saved models' results. Do not mix those figures
with this table. The 91.31% multimodal value is a five-split mean, not a guarantee
that every split exceeds 90% or that unseen-workstation performance exceeds 90%.

## 3. The single attention comparison

| Frozen inference path | Accuracy (%) | Edit (0–100) | F1@0.50 (%) |
|---|---:|---:|---:|
| Fixed-window attention, one pass | 91.4007 | 90.5966 | 88.7764 |
| Dynamic-window attention, two passes | 91.3132 | 90.2536 | 88.6456 |

The fixed path keeps learned attention, the visual projection and the classifier,
but uses a constant 15-anchor radius and executes only one pass. Its window is
never reselected from predictions. The dynamic path is the unchanged saved
model. Both use identical checkpoints, preprocessing and validation chunks.

Fixed-window inference is slightly higher in this comparison. Report that
outcome; it does not demonstrate a dynamic-window advantage. Because no control
was independently trained, call this a **frozen-model fixed-versus-dynamic
attention comparison**, or explicitly qualify it as an **inference-only ablation**.
It changes pass count, predicted-segment reselection and signal resizing together.
It does not isolate one of those mechanisms or establish causal training effects.

The [complete comparison](WINDOW_ATTENTION_ABLATION.md) includes all six metrics,
SD, the exact implementation, verification and a manuscript-ready paragraph.
The earlier two-pass `no_resize` variant is archived and must not be renamed
as this one-pass fixed-window control. No other new ablation was run in this revision.

## 4. Section-by-section changes

### 4.1.1 Data collection

State the four workstations, 11 recording/crop identifiers and 66 computational
chunks. Include the [recording ledger](reports/recording_ledger.csv) and
[chunk ledger](reports/chunk_ledger.csv) in the supplement. Each ID has 13,486
cached anchors; the historical loader uses 6×2,247 and discards four trailing
anchors. The chunks are approximately five minutes, not exactly 300 seconds
and not 66 independently acquired recordings.

The original ROS bags are unavailable. Do not invent acquisition-session,
operator-independence or complete source-video metadata. Describe known
same-source and overlapping crops. Activity labels are the reference for
classification; no independent item-level cycle boundaries or production-capacity
measurements are evaluated in this case.

### 4.1.2 Visual feature extraction

Describe the global/full-frame stream and one fixed operator ROI per video,
each producing 768-D cached VideoMAE embeddings. The operator ROI comes from
saved automatic person-detection aggregation, not frame-by-frame hand tracking.
The separate wrist-derived work-area ROI is not this input.

Describe centered 16-frame clips, four-source-frame sampling interval and
four-frame anchor stride, approximately 7.49 anchors/s. Centered features and
noncausal temporal convolutions make the method offline. The learned multimodal
gated projection maps 1536→512, not PCA or two independent 256-D projections.
The full-frame baseline uses 768→512 without the second ROI.

State that the experiment consumes retained caches. Full homogeneity of all
historical extractor settings has not been established. The fixed visual
mean/std file was reused across splits and its full fitting-data provenance is
unavailable; do not claim split-exclusive normalization or a newly reproduced
end-to-end extraction pipeline.

### 4.1.3 Vibration feature extraction

Describe the implemented historical clock reconstruction: nominal 500 Hz,
CSV filename minute origin and within-file timestamp differences. It is not
verified hardware synchronization. Alignment maximized correlation with
whole-recording Sewing annotations before the later train/validation split,
and cache eligibility also depended on that process. Disclose this directly
in the methods section rather than only in limitations.

Use the equations in the [English replacement](paper_handoff/case1_legacy_replacement.tex):
acceleration magnitude after count scaling, centered two-second baseline
subtraction, a 1,000-sample Hann FFT window, and six descriptors: dynamic RMS,
log 20–40-Hz energy, three band-to-total ratios and normalized dominant frequency.
Preserve the frequency endpoints, normalization, epsilon and units. The power
values are implementation-specific FFT proxies, not calibrated PSD estimates.

Separate the **two-second FFT extraction window** from the **attention support**.
DWA selects and weights precomputed sensor-feature rows; it does not recompute
raw-signal FFT features over each predicted activity interval.

Explain historical missing-sample zero filling and feature-row interpolation.
An available cache was marked valid throughout; absent caches were fully masked.
The current runtime can accept explicit per-row masks, but this capability
must not be retrospectively attributed to the saved validation preprocessing.

### 4.1.4 Multimodal fusion and classification

Rewrite this section around the actual two-round model. Video supplies queries;
vibration supplies keys and six-dimensional unprojected values. Q/K have
128 dimensions and cosine-score attention. Concatenate the 512-D visual vector
and 6-D context into 518 dimensions before the shared four-stage MS-TCN.

Round 1 starts from an approximately ±2-second candidate support and performs
signal-driven resizing. Round 2 starts from the detached first-round predicted
segment and repeats resizing, attention and the same classifier. There is no
separate video pre-classifier in this model, and no true activity segment is
fed to these forward passes. Upstream label-assisted synchronization remains
a separate label dependency that must still be stated.

Missing sensor context becomes zero while the visual classification path remains.
This fallback is not the separately trained full-frame baseline. The idle probe
has beta=0 and contributes no logit correction in the saved checkpoints.

Report four stages, eight residual layers per stage, 64 channels, training
dropout 0.1, Adam learning rate 0.0005, 150-epoch budget, 30-epoch step decay,
model seed 0 and the implemented raw-logit temporal smoothing variant. Explain
that multimodal temporal residual layers were initialized from WEAR, whereas
the main full-frame baseline was trained from scratch.

Describe the one-pass fixed control in a separate paragraph or 4.1.5 subsection,
using the exact definition in Section 3 above. Never describe the original
first pass alone as fixed: its signal resizing is enabled.

### 4.1.5 Validation protocol and results

Use **historical repeated segment-level validation**. Explain the Idle-fraction
stratification, five 60/6 draws, validation checkpoint selection and absence of
an independent final test. All 30 validation appearances have other chunks
from the same recording in training; two appearances have identified physical
overlap with training crops. Five split seeds are not five model initialization
seeds, five independent workstations or five disjoint cross-validation folds.

Define Accuracy, fixed-three-class Macro-F1, Edit score and F1 at IoU thresholds
0.10/0.25/0.50. Absent classes receive zero F1 in each chunk; this helps explain
why Macro-F1 is much lower than Accuracy. Edit is a higher-is-better normalized
score. The historical scorer removes unknown-label positions before segment
construction, potentially joining runs across gaps. Do not silently substitute
the later gap-preserving metric definition while retaining old numbers.

Present the two-row main table, followed by the separate fixed-versus-dynamic
inference comparison. Explain the configuration-level nature of the first and
the frozen-weight nature of the second. Include a supplementary link to the
historical comparator record; do not imply that all alternative video results
were absent or that component superiority was established.

Metrics average chunks within each split and then five split means equally;
error bars are population SD. Confusion matrices pool 67,380 labeled prediction
instances from 30 appearances / 27 distinct chunk IDs, retaining repeats.
Those counts are not independent sample sizes.

### Case 1 method figure

Use [the implemented historical pipeline](figures/case1_legacy_method.svg).
It shows the shared classifier, both rounds, dimensions, missing-cache behavior
and annotation-assisted upstream alignment. Keep the preprocessing dependency
visible. The figure contains no placeholder text.

Use [the attention comparison figure](figures/window_attention_comparison.svg)
only for the frozen one-pass fixed versus two-pass dynamic comparison. It does
not replace the main system diagram or Figure 5.

### Figures 5–6

Use the revised [Figure 5](figures/historical_fig5_corrected.svg) and
[Figure 6](figures/historical_fig6_corrected.svg). Their original values/counts
are unchanged. Figure 5 uses a zero-based vertical axis and population SD across
five split means, not confidence intervals. Figure 6 uses a shared color scale,
reference rows, prediction columns and row-normalized percentages.

Both captions must identify historical validation and its dependencies. The
old station3 split-43 30-minute timeline includes training chunks; only seg02
was validation. Label those intervals or show only the verified validation chunk.
Do not describe the full 30-minute view as held-out inference.

### Abstract, Discussion and Conclusion

Frame the contribution as a reproducible integration of video and vibration
into activity timelines. If the abstract gives 90.24%/91.31%, include the
retrospective, label-assisted validation scope in the same passage. Prefer an
abstract without those numbers as the main efficacy claim.

The main configuration difference does not isolate DWA. The active fixed-window
comparison does not demonstrate a dynamic-window advantage. Discuss this outcome
without switching the final model or retroactively describing a new training
experiment. Supplementary earlier comparisons and lower stricter-protocol
scores remain available with their distinct scopes.

Do not claim verified unseen-workstation generalization, isolated DWA gains,
item-level cycle-time accuracy, throughput or production-capacity improvement.
Aggregated activity duration is a possible middleware output. The optional
[duration reconstruction](paper_handoff/exploratory_duration_note.md) is a
post-hoc descriptive analysis, not independent downstream validation.

Keep Case 2 and its evidence separate. Avoid statements that assign Case 2's
protocol to both cases. This handoff has not independently audited Case 2.

## 5. Ready-to-merge files

- [Sections 4.1.1–4.1.5 in English TeX](paper_handoff/case1_legacy_replacement.tex)
- [Abstract, Discussion, Conclusion, captions and replacement checklist](paper_handoff/cross_section_and_captions.md)
- [Single attention comparison and manuscript-ready paragraph](WINDOW_ATTENTION_ABLATION.md)
- [Supplementary historical evidence](HISTORICAL_DIAGNOSTICS.md)
- [Source evidence and hashes](reports/section_evidence.csv)

The TeX fragments assume Case 1 is subsection 4.1 and use subsubsections;
preserve the shared main file's actual hierarchy, labels and bibliography keys.
The shared Overleaf project is unchanged. Integration and compilation of the
latest shared manuscript remain the collaborator's task.

## 6. Reproduce the active comparison

```bash
python scripts/evaluate_tgif_window_attention.py \
  --feature-root /path/to/extracted_features \
  --vibration-root /path/to/data_vib_ts \
  --reference-predictions /path/to/paired_frame_predictions.csv \
  --output outputs/tgif_window_attention

python scripts/plot_tgif_window_attention.py \
  --output outputs/tgif_window_attention_figures
```

Private historical arrays are needed for inference; plotting uses committed
summaries only. The evaluation checks the reference-file hash, replays the
original dynamic path, guards against fixed-path reselection, checks every fixed
support, and verifies that model tensors and checkpoint files remain unchanged.
The original dynamic output reproduces all 67,410 archived predictions exactly.
[Publication checks](reports/window_attention_publication_validation.json) also
record the English-text scan, link checks, numerical recount, and 20 passing
handling-pipeline tests.

The only prior training-entry fix removed an unsupported `roi_weights=None`
argument from `VideoMSTCN`. It did not change the architecture, weights or
historical scores. The current revision adds a separate evaluation script;
it does not modify the final DWA forward implementation or its training.

## 7. Final consistency check before submission

1. Match model identity, dimensions, window definitions and metrics across the
   abstract, methods, results, figures and conclusions.
2. Keep the main table to the video baseline and final multimodal configuration;
   present the one attention comparison separately and retain supplementary history.
3. Label the fixed control as one-pass frozen inference, not independent training
   or the earlier two-pass no-resizing diagnostic.
4. Disclose alignment, normalization, split dependence and checkpoint selection
   in the relevant methods/results passages, not only a hidden appendix.
5. Link every numerical claim to its CSV and maintain the stated aggregation.
6. Keep capability, historical preprocessing and new-runtime behavior distinct.
7. Report that fixed attention is slightly higher in this comparison; remove
   any unsupported claim that the comparison proves dynamic attention superior.
8. Compile the merged shared manuscript and check figure numbering, citations
   and consistency with Case 2 before submission.

These changes address the identified reporting contradictions. They do not
remove historical experimental dependencies or guarantee audit or publication
acceptance. If independent predictive efficacy is central to the paper, this
no-retraining record cannot provide that missing evidence.
