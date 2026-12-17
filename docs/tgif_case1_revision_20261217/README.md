# Case 1 manuscript handoff: minimal corrections to the existing paper

The paper's contribution is a reusable middleware framework for turning sensor
data into shop-floor information. Keep that framing, the current Case 1 headings,
the hardware description, and the compact presentation of feature extraction.
Case 1 illustrates how this framework produces workstation activity information;
it does not need to become a separate attention-method paper.

This guide follows a read-only review of the actual Overleaf source downloaded
on December 17, 2026. **Overleaf was not edited or compiled.** The unpublished
source remains local; only the editorial guidance and derived figures are here.
No training, model changes, or changes to saved numerical results accompany this
editorial update. See the [review record](reports/manuscript_review.json).

## What the collaborator should use

- [Minimal paragraph edits and captions](paper_handoff/cross_section_and_captions.md): specific corrections matched to the current source, with short English replacement passages.
- [Ready-to-send English message](MESSAGE_TO_COLLABORATOR.md): explains the proposed revision without an algorithm inventory.
- [Prediction timeline](timeline/): GT, pure-video baseline and final multimodal predictions on one identical historical validation chunk.
- [Paper figures](figures/manuscript/): the corrected original-style method diagram, the existing two-metric Figure 5 format, and a single multimodal confusion matrix for Figure 6.

The [detailed technical audit](TECHNICAL_AUDIT_REFERENCE.md) and
[long technical LaTeX reference](paper_handoff/case1_legacy_replacement.tex)
remain supporting material. **Do not paste the long reference into the main
paper.** Use the targeted edits below while preserving the existing narrative.

## Minimum changes by section

| Current section | Keep | Correct or add |
|---|---|---|
| 4.1 opening / method figure | Activity information as an input to cycle-time analysis | Show two fusion/classification passes and the final activity timeline; distinguish observed activity duration from validated item-level cycle time |
| 4.1.1 Data collection | Four distinct workstations, camera/accelerometer setup and complementary observations | Add the mapping from 11 retained video/crop IDs to 66 analysis chunks; keep the detailed mapping in the supplement |
| 4.1.2 Visual features | Manual annotation, global/operator streams, 768+768 to 512 gated projection | Replace six recordings/36 segments; clarify the fixed operator ROI's saved detection-based origin; use a supported encoder description |
| 4.1.3 Vibration features | Existing six-feature table and short extraction paragraph | Correct RMS, energy notation and the frequency-band explanation; add the actual annotation-assisted alignment and historical gap handling |
| 4.1.4 Fusion and classification | Brief MS-TCN explanation | Replace only the obsolete pre-classifier/256-D fusion paragraph with the actual two-round flow; correct input dimension and training/validation paragraph |
| 4.1.5 Results | Pure-video versus final multimodal comparison; Accuracy and Edit in Figure 5 | Describe repeated segment-level validation, correct Edit terminology and the 0.12-unit difference; correct Figure 6's pooling and one mistyped count |
| Abstract / Discussion / Conclusion | Reusable middleware, targeted information extraction, potential capacity-evaluation use | Qualify Case 1 accuracy and transfer claims; retain a short boundary on independent generalization and downstream validation |

Necessary limitations can be stated briefly. They cannot be resolved merely by
renaming a test set: historical synchronization used activity annotations before
splitting; training and validation share source recordings and include overlapping
crops; checkpoint choice uses the same validation data as reporting. The proposed
wording discloses these facts without making them the paper's central narrative.

## Main comparison: unchanged historical results

| Configuration | Accuracy (%) | Edit (0–100) | F1@0.50 (%) |
|---|---:|---:|---:|
| Full-frame video baseline | 90.2374 | 90.1332 | 88.2958 |
| Final video + vibration DWA | 91.3132 | 90.2536 | 88.6456 |

These are means of five historical validation splits, each averaging six chunks.
The Accuracy difference is **1.08 percentage points** and the Edit difference is
**0.12 score units**. The original Figure 5 can continue to show only these two
metrics; F1@0.50 and the full statistics remain in the
[numerical record](reports/main_comparison.csv). Differences concern complete
configurations, including visual inputs and initialization, so they do not
establish a specific gain from vibration or DWA.

The [supplementary historical record](HISTORICAL_DIAGNOSTICS.md) retains the
dual-ROI video comparator and other previously completed diagnostics. It is not
necessary to turn those records into additional main-text experiments.

## One attention comparison, kept separate

| Frozen inference configuration | Accuracy (%) | Edit (0–100) | F1@0.50 (%) |
|---|---:|---:|---:|
| Fixed window, one pass | 91.4007 | 90.5966 | 88.7764 |
| Dynamic window, two passes | 91.3132 | 90.2536 | 88.6456 |

The fixed path has no signal-driven resizing or second-pass window reselection.
Both paths reuse the same saved weights; this is an inference-only comparison,
not a separately trained ablation. Fixed inference is slightly higher, so no
dynamic-window advantage is established. Keep the
[complete comparison](WINDOW_ATTENTION_ABLATION.md) in the supplement, with at
most one sentence referring to it in the main results. No additional component
ablations are proposed for this revision.

## What this revision establishes

The proposed edits align the paper's description with the saved implementation
and evidence while preserving the framework contribution. They do not create
independent synchronization, an independent test set, or new training evidence.
Editorial consistency is checkable; acceptance by a future reviewer cannot be
guaranteed. Further validation can remain future work rather than being implied
by the historical near-90% results.
