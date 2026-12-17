# Compact figures for the current manuscript

These figures preserve the framework-oriented presentation of the source reviewed
on December 17, 2026. They were generated from saved result tables, without
retraining or changing predictions. Overleaf has not been modified.

| Manuscript figure | Files | Change |
|---|---|---|
| Case 1 method | [PDF](case1_method.pdf), [SVG](case1_method.svg), [PNG](case1_method.png) | Show the actual two passes, shared classifier and activity-information output |
| Figure 5 | [PDF](fig5_case1_evaluation.pdf), [SVG](fig5_case1_evaluation.svg), [PNG](fig5_case1_evaluation.png) | Keep Accuracy and Edit only; correct terminology, show zero-based axes and population SD |
| Figure 6 | [PDF](fig6_confusion_matrix.pdf), [SVG](fig6_confusion_matrix.svg), [PNG](fig6_confusion_matrix.png) | Keep one multimodal confusion matrix; correct Handling/Handling from the source image's 23,372 to 23,322 |

Use the [proposed captions](../../paper_handoff/cross_section_and_captions.md).
PDF files are vector graphics suitable for LaTeX. Existing figure labels can be
kept; the collaborator can replace the image paths when merging. No source
manuscript or original unpublished figure is included in this folder.

Reproduce the figures from the repository root:

```bash
python scripts/plot_tgif_manuscript_figures.py --output outputs/tgif_manuscript_figures
```

The command requires NumPy, Matplotlib and Graphviz (`dot`). The
[verification record](figure_verification.json) records the exact plotted data.
The larger technical figures in the parent directory remain supplementary assets.
