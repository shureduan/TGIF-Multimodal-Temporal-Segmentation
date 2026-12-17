# Compact figures for the current manuscript

These figures preserve the framework-oriented presentation of the source reviewed
on December 17, 2026. They were generated from saved result tables, without
retraining or changing predictions. Overleaf has not been modified.

| Manuscript figure | Files | Change |
|---|---|---|
| Case 1 method, preferred original style | [PNG](case1_method_original_style.png) | Preserve the original panels and window artwork; correct dimensions, two passes, concatenation and feedback |
| Case 1 method, compact alternative | [PDF](case1_method.pdf), [SVG](case1_method.svg), [PNG](case1_method.png) | Earlier simplified vector rendering, retained as an alternative |
| Figure 5 | [PDF](fig5_case1_evaluation.pdf), [SVG](fig5_case1_evaluation.svg), [PNG](fig5_case1_evaluation.png) | Keep Accuracy and Edit only; correct terminology, show 80–100 vertical axes and population SD, with axis truncation disclosed |
| Figure 6 | [PDF](fig6_confusion_matrix.pdf), [SVG](fig6_confusion_matrix.svg), [PNG](fig6_confusion_matrix.png) | Keep one multimodal confusion matrix; correct Handling/Handling from the source image's 23,372 to 23,322 |

Use the [proposed captions](../../paper_handoff/cross_section_and_captions.md).
PDF files are vector graphics suitable for LaTeX. Existing figure labels can be
kept; the collaborator can replace the image paths when merging. No source
manuscript or original unpublished figure is included in this folder.

The preferred method figure is an imagegen edit of the supplied diagram, visually
checked against the saved implementation. Its labels state two 768-D visual
streams gated to 512-D, six precomputed vibration descriptors, initial support
of approximately ±2 seconds, signal-driven resizing in both rounds, and 518-D
concatenation before the shared MS-TCN. The context arrow enters fusion before
the classifier; the feedback carries predicted intervals into round 2. The
feature window and attention support are different operations. The blue panel shows staggered, translucent windows with overlapping shadows
and vertical dashed center-anchor guides. The first-row 4-second spans illustrate
the initial ±2-second candidates; the second-row 2-, 6- and 3-second spans are
illustrative candidate durations, not measured data or controller limits.
[Editing prompt and interpretation](WINDOW_PANEL_EDIT.md) are recorded separately.
The original unpublished image remains outside this repository.

The [GT/video/multimodal timeline](../../timeline/) is provided separately.

Reproduce Figure 5, Figure 6 and the compact vector alternative from the repository root:

```bash
python scripts/plot_tgif_manuscript_figures.py --output outputs/tgif_manuscript_figures
```

The command requires NumPy, Matplotlib and Graphviz (`dot`). The
[verification record](figure_verification.json) records the exact plotted data.
The larger technical figures in the parent directory remain supplementary assets.

The command does not regenerate or overwrite the preferred imagegen-edited diagram.
