# Supplementary historical comparisons and diagnostic archive

This record preserves results obtained before the active fixed-versus-dynamic
comparison was defined. The main manuscript table presents the full-frame video
baseline and final multimodal system. The single active attention comparison is
documented in [WINDOW_ATTENTION_ABLATION.md](WINDOW_ATTENTION_ABLATION.md).
The records below are supplementary history, not additional newly run ablations.

## Earlier dual-ROI video comparator

| Historical configuration | Accuracy (%) | Edit | F1@0.50 (%) |
|---|---:|---:|---:|
| Full-frame video baseline | 90.2374 | 90.1332 | 88.2958 |
| Dual-ROI gated video | 91.2454 | 91.4634 | 88.5635 |
| Final video + vibration DWA | 91.3132 | 90.2536 | 88.6456 |

[All six metrics and population SD](reports/three_model_summary.csv) are retained.
The dual-ROI video configuration is visually closer to the final system and
already achieves similar Accuracy, with a higher Edit score. Initialization
still differs. The main two-configuration table is a comparison of complete
systems; its +1.08-point Accuracy difference cannot isolate a DWA or fusion
effect. The supplementary result is not removed when simplifying the main table.

## Earlier frozen-weight interventions

All five archived DWA checkpoints and all 30 validation chunk appearances were
evaluated with no optimization. Each row below shares the same learned weights.

| Frozen output / intervention | Accuracy (%) | Macro-F1 (%) | Edit | F1@0.50 (%) |
|---|---:|---:|---:|---:|
| Original dynamic two-pass output | 91.3132 | 64.4947 | 90.2536 | 88.6456 |
| Read first-pass output, with signal resizing | 91.3458 | 64.5083 | 90.2275 | 88.3314 |
| Mask all sensor inputs | 91.2776 | 64.4346 | 89.7069 | 87.4672 |
| Disable resizing, retain two passes and predicted-segment reselection | 91.3280 | 64.5081 | 91.0706 | 89.0263 |

The last row is **not fixed-window single-pass attention**. Its second support
still comes from predicted activity segments. Similarly, reading the original
first-pass output does not disable that pass's signal resizing.

### Cache-available subset of the earlier diagnostic

This subset contains 16 chunk appearances. Within each split, eligible chunks
are averaged; the five split means are then averaged equally. Cache existence
does not establish continuous raw coverage or independent synchronization.

| Frozen output / intervention | Accuracy (%) | Macro-F1 (%) | Edit | F1@0.50 (%) |
|---|---:|---:|---:|---:|
| Original dynamic two-pass output | 90.1706 | 63.1662 | 89.9520 | 89.3763 |
| Read first-pass output, with signal resizing | 90.2099 | 63.1755 | 90.0066 | 88.8920 |
| Mask all sensor inputs | 90.0134 | 62.9833 | 88.9107 | 86.9738 |
| Disable resizing, retain two passes and predicted-segment reselection | 90.1736 | 63.1722 | 91.3767 | 90.1036 |

Masking sensor inputs lowered F1@0.50, whereas disabling resizing increased it.
These interventions do not establish independently trained component effects.
The no-sensor row is the multimodal classifier with zero sensor context, not a
separately trained video baseline. All historical preprocessing, selection and
dependence limitations remain. No significance test treats anchors as independent.

The original numerical files, execution plan and verification hashes remain:

- [Original plan](reports/frozen_diagnostic_plan.json)
- [Per-chunk results](frozen_diagnostics/by_chunk.csv)
- [Per-split results](frozen_diagnostics/by_split.csv)
- [Complete summary](frozen_diagnostics/summary.csv)
- [Verification](frozen_diagnostics/verification.json)
- [Original diagnostic figure](figures/frozen_diagnostic_differences.svg)

## Separate stricter protocols

The [separate-protocol ledger](reports/separate_protocol_audits.csv) preserves
the lower workstation-held-out video results, including the 72.30% dual-ROI
mean. They use different exclusions and validation rules and cannot be paired
with historical 91.31% multimodal Accuracy. Preserving the original model as the
final implementation does not turn its historical scores into generalization
evidence for unseen workstations.
