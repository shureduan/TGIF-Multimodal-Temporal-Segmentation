# TGIF Multimodal Temporal Segmentation

This repository implements video–vibration activity segmentation and maintains
separate TGIF and WEAR experiment records. The final **TGIF Case 1 system** is
**dual-ROI VideoMAE + six vibration descriptors + two-round signal-driven DWA
with a shared MS-TCN**. The earlier full-frame video system is a simpler
reference configuration. Additional historical comparators remain in the supplement.

**December 17 reporting revision:** start with the
[Chapter 4 revision comments](docs/tgif_case1_revision_20261217/README.md),
[minimal edits to the current Overleaf source](docs/tgif_case1_revision_20261217/paper_handoff/cross_section_and_captions.md),
and [English collaborator message](docs/tgif_case1_revision_20261217/MESSAGE_TO_COLLABORATOR.md).
No model was trained in this revision. Historical weights and data values are
preserved. The current Overleaf source was read on December 17; it has not been
edited or compiled. The guidance preserves the paper's framework focus and
keeps detailed technical material in the supplement.

## Final TGIF Case 1 model

<p align="center">
  <img src="docs/tgif_case1_revision_20261217/figures/manuscript/case1_method_original_style.png" width="100%" alt="Corrected original-style Case 1 diagram: two dynamic attention rounds, six vibration features, and 518-dimensional concatenation before a shared MS-TCN">
</p>

A gated projection maps the global and fixed operator-ROI embeddings from
1536 to 512 dimensions. Video queries read six-dimensional vibration values
within selected supports. Each round concatenates the 512-D visual vector and
6-D context and applies the same four-stage MS-TCN. The first round starts
from approximately ±2 seconds; the second starts from detached predicted
segments. The signal controller adjusts support in **both** rounds. The idle
probe has beta=0 in these checkpoints.

An unavailable sensor cache gives zero sensor context while retaining the
multimodal classifier. Available historical caches contain interpolated gaps;
their file-level masks do not establish genuine per-anchor raw coverage. The
zero-context path is not the separately trained video baseline.

- [Saved DWA inference code and five checkpoints](tgif_dwa_reproducibility/)
- [Visual, vibration and fusion runtime entry points](handling_time_analysis/)
  — select `--feature-set dwa6` and `--model tgif-dwa` for this model.
- [Single fixed-versus-dynamic attention comparison](docs/tgif_case1_revision_20261217/WINDOW_ATTENTION_ABLATION.md)
- [Supplementary historical comparisons](docs/tgif_case1_revision_20261217/HISTORICAL_DIAGNOSTICS.md)

The older `handling4` runtime uses four sensor features and 256-D residual
fusion; it is retained separately. WEAR v3/v4 below use different data,
controllers and evaluation protocols. Their results are not TGIF ablations.

## TGIF historical results and scope

| Historical configuration | Accuracy (%) | Edit (0–100) | F1@0.50 (%) |
|---|---:|---:|---:|
| Full-frame video reference | 90.2374 | 90.1332 | 88.2958 |
| Final video + vibration DWA | 91.3132 | 90.2536 | 88.6456 |

These are **retrospective, label-assisted, repeated segment-level validation**
means. Each of five split seeds selects six validation chunks from 66; model
initialization seed is always 0. The same validation data select checkpoints
and provide reported scores. Sensor alignment used activity annotations before
splitting, video normalization was shared, and same-recording/overlapping crops
crossed partitions. These numbers are not independent deployment tests.

The complete configurations also differ in ROI, gating and WEAR temporal-layer
initialization. The +1.08-point Accuracy difference from full-frame video
cannot be attributed to DWA. Neither statistical significance nor isolated
component improvement is established. Earlier comparator results remain in the
[supplementary historical record](docs/tgif_case1_revision_20261217/HISTORICAL_DIAGNOSTICS.md).

<p align="center">
  <img src="docs/tgif_case1_revision_20261217/figures/manuscript/fig5_case1_evaluation.svg" width="100%" alt="Figure 5: Accuracy and Edit for full-frame video and multimodal configurations; vertical axes 80–100, with five-split means and population SD">
</p>

*Bars average six chunks within each split, then five splits equally; error bars
are population SD across those splits, not confidence intervals. Both vertical
axes are truncated to 80–100. All original values are retained. Supplementary
comparator results are preserved separately.*

<p align="center">
  <img src="docs/tgif_case1_revision_20261217/figures/historical_fig6_corrected.svg" width="100%" alt="Pooled historical confusion counts with repeated validation appearances and shared color scale">
</p>

*Each matrix has 67,380 labeled prediction instances from 30 chunk appearances
(27 distinct chunk IDs), retaining repeats. Rows are references and columns
predictions; percentages are row-normalized. Counts do not denote independent
observations. The historical preprocessing and selection limitations above apply.*

[All six metrics, numerical inputs and revised captions](docs/results.md#tgif-sewing-dataset)
are available. The former homepage's 91.9%/92.5% image annotations are
[archived separately](docs/archive_tgif_original_display.md), not reused as this
final model's results. Separate stricter workstation-held-out audits are retained
in the [protocol ledger](docs/tgif_case1_revision_20261217/reports/separate_protocol_audits.csv);
their lower video scores cannot be paired with historical 91.31% as fusion gains.

## GT, video-baseline and multimodal timelines

<p align="center">
  <img src="docs/tgif_case1_revision_20261217/timeline/gt_video_multimodal_timeline.png" width="100%" alt="GT, full-frame video baseline and final multimodal predictions aligned on the same five-minute station3 validation chunk, split 43">
</p>

The three rows use the same 2,247 anchors from `station3_seg02`, split 43, with
no smoothing or relabeling. This is the validation chunk from the previously
shown station3 timeline; training portions of that longer display are excluded.
Accuracy is **88.25% for video and 87.98% for multimodal on this example**.
These example scores are distinct from the overall means above and do not show
a multimodal advantage on every chunk. Historical preprocessing, checkpoint
selection and source-dependence limitations still apply.

[Download the figure and its exact plotted data](docs/tgif_case1_revision_20261217/timeline/)
(PDF, SVG and PNG; source checksum and reproduction script included).

## TGIF fixed-versus-dynamic attention comparison

The single active comparison uses the same saved weights without retraining.
Fixed attention has one approximately ±2-second window, no sensor-driven resizing
and no second-pass prediction-based window selection. Dynamic attention retains
the original two passes. Both retain learned video-to-vibration attention.

| Frozen inference path | Accuracy (%) | Edit | F1@0.50 (%) |
|---|---:|---:|---:|
| Fixed-window attention, one pass | 91.4007 | 90.5966 | 88.7764 |
| Dynamic-window attention, two passes | 91.3132 | 90.2536 | 88.6456 |

Fixed inference is slightly higher; this comparison does not demonstrate a dynamic
advantage. It changes complete inference paths, not independently trained models.
The [full comparison](docs/tgif_case1_revision_20261217/WINDOW_ATTENTION_ABLATION.md)
reports all six metrics and limits. Earlier diagnostics remain archived rather
than being relabeled as this fixed control.

The dynamic model reproduces all 67,410 saved predictions exactly. The fixed
path passed one-round and fixed-support checks, with no predicted-segment
reselection. No training occurred. This case supports a retrospective system
illustration; independent generalization and cycle-time/capacity improvements
are not established. Reporting consistency does not certify experimental validity.

## WEAR results

The main comparison covers **18 LOSO subjects × 3 seeds (41/47/53)** on the
2 Hz feature grid. All parents use 30 fixed epochs; the two-round models also
use a 15-epoch background probe. Both components save the final epoch.
Normalization and sensor-controller calibration use the 17 training subjects
of each fold; held-out scores do not select checkpoints.

<p align="center">
  <img src="assets/wear_main_results.png" width="100%" alt="WEAR five-model aggregate, paired cross-subject differences, and temporal localization comparison including sensor-driven DWA">
</p>

*Aggregate performance, paired cross-subject changes in mAP@0.5, and temporal
localization performance from tIoU 0.3 to 0.7.*

| Method | Subject Macro-F1 (mean ± SD) | Concatenated Macro-F1 | Accuracy | mAP@0.5 | Avg mAP |
|---|---:|---:|---:|---:|---:|
| Video-only MS-TCN | 0.6419 ± 0.1246 | 0.6903 | 0.7461 | 0.6057 | 0.6061 |
| Early concatenation | 0.7048 ± 0.2110 | 0.7443 | 0.7734 | 0.6811 | 0.6776 |
| Fixed-window attention | 0.7246 ± 0.2071 | 0.7635 | 0.7843 | 0.6880 | 0.6880 |
| Segment-guided Window Attention (SWA) | 0.7500 ± 0.1892 | 0.7748 | 0.8008 | 0.7154 | **0.7148** |
| **Sensor-driven DWA (final)** | **0.7520 ± 0.1782** | **0.7811** | **0.8040** | **0.7188** | 0.7147 |

**DWA delivers the best overall performance in this comparison, with the highest
mean subject Macro-F1 (0.7520), concatenated Macro-F1 (0.7811), accuracy (0.8040)
and mAP@0.5 (0.7188).** Relative to fixed-window attention, its mean Macro-F1 rises
by **2.74 percentage points** and mAP@0.5 by **3.08 points**. Relative to the
SWA reference, those mean gains are 0.20 and 0.34 points.
These comparisons describe the complete model recipes; the component study
below isolates window resizing with matched retraining.

Bold numbers mark the highest mean in each column. Subject scores average the
three seeds first, then report mean ± sample SD across 18 subjects.
Concatenated Macro-F1 pools the 18 sequences within each seed, then averages
three scores. F1 includes all 19 classes; accuracy and mAP weight subjects and
seeds equally. Complete numerical comparisons, including paired statistics,
are in [results/wear_signal_v3/](results/wear_signal_v3/).

<p align="center">
  <img src="assets/wear_ablation_robustness.png" width="100%" alt="Matched retrained DWA controls on nine subjects, frozen-model outputs on eighteen subjects, and measured window shrinking and expansion">
</p>

*Component study: full DWA, no resizing and no contraction are independently
trained on the same 9 held-out subjects (`sbj_0,2,...,16`) × 3 seeds. Full DWA
reaches 0.7672 Macro-F1 versus 0.7598 without resizing. Frozen Round-0/parent/probe
outputs and window measurements use all 18 subjects. Each panel labels its
cohort; the component subset is not the 18-subject main result.*

<p align="center">
  <img src="assets/wear_temporal_segmentation.png" width="100%" alt="Ground truth and five WEAR models for sbj_1, seed 47, including the new DWA">
</p>

*The original `sbj_1`, seed 47 example and class-color mapping are retained;
the new DWA prediction is added. The second original example (`sbj_9`) and
all 12 metrics, class scores and seed comparisons are in the
[figure gallery](docs/results.md#wear-figures).*

Record metrics use the 2 Hz feature grid; TAL values come from contiguous
MS-TCN predictions. [Results and metric definitions](docs/results.md),
[method](docs/method.md), and [reproduction commands](docs/reproduction.md)
provide the full path from inputs and weights to tables and figures.

## Quick start

```bash
git clone https://github.com/shureduan/TGIF-Multimodal-Temporal-Segmentation.git
cd TGIF-Multimodal-Temporal-Segmentation
conda env create -f environment.yml
conda activate tgif-temporal
python -m unittest discover -s tests -v
```

Download the [sensor-driven DWA weights](https://github.com/shureduan/TGIF-Multimodal-Temporal-Segmentation/releases/tag/wear-signal-v3-20261007),
then infer without training. Prepare I3D/RAW600 inputs as described in
[docs/data.md](docs/data.md).

```bash
# Default: all 18 DWA parent/probe pairs for seed 47 (~88 MiB).
# Archive and individual checkpoint SHA-256 checks run automatically.
python scripts/download_signal_weights.py

python scripts/infer_wear_signal.py \
  --data-root /path/to/WEAR_prepared --subject sbj_0 \
  --parent models/wear_signal_v3/SIGNAL_ADAPTIVE_DWA/seed_47/split_01/parent.pt \
  --probe models/wear_signal_v3/SIGNAL_ADAPTIVE_DWA/seed_47/split_01/background_probe.pt \
  --device cpu --output outputs/wear_signal_split_01.npz

python scripts/evaluate_wear.py \
  outputs/wear_signal_split_01.npz --output outputs/wear_signal_split_01_metrics.json
```

Fold `f` holds out `sbj_{f-1}`. Keep the parent and probe from the same fold,
seed and method. One fold is a quick check; the aggregate uses all 18 folds
and three seeds. [docs/models.md](docs/models.md) covers all weights, including
the matching baselines and nine-subject controls.

Redraw the figures directly from committed numerical inputs, without data,
weights or training:

```bash
python -m pip install -e '.[plot]'
python scripts/plot_signal_results.py --output outputs/wear_signal_figures
```

This creates six PNGs, individual PDFs and `WEAR_sensor_DWA_results.pdf`.
To regenerate scores from pretrained checkpoints or retrain the models, follow
[docs/reproduction.md](docs/reproduction.md).

## Data and models

- TGIF video, labels, ROI metadata, vibration, and derived features are
  laboratory assets and are not distributed by this repository.
- WEAR data and third-party features must be obtained under their own terms
  from the [WEAR project](https://mariusbock.github.io/wear/).
- The [sensor-driven DWA release](https://github.com/shureduan/TGIF-Multimodal-Temporal-Segmentation/releases/tag/wear-signal-v3-20261007)
  provides 54 full-model parent/probe pairs plus 27 pairs for each published
  control. The [v2 release](https://github.com/shureduan/TGIF-Multimodal-Temporal-Segmentation/releases/tag/wear-v2-pretrained-20261006)
  provides the four reference models. Their immutable manifests are under
  `models/`. These are downstream segmentation weights; feature extraction
  weights and dataset files are obtained separately.

## Repository structure

```text
assets/              overall method, DWA, and confirmed result figures
configs/             model, protocol, and label metadata
docs/                method, data, results, models, and reproduction details
models/wear_signal_v3/ current DWA and control checkpoint manifest
models/wear_v2/       reference-model checkpoint manifest
models/wear_final/   historical checkpoint manifest
results/wear_signal_v3/ current WEAR scores, statistics and figure inputs
results/             TGIF tables and archived WEAR v2 inputs
scripts/             WEAR training, inference, evaluation, and plotting
src/tgif_dwa/        self-contained DWA and MS-TCN implementation
tests/               synthetic interfaces plus optional private-weight loading
```

## New DWA: envelope-shape signal features (v4)

The new DWA represents the sensor's local appearance using **AC-RMS envelopes
and ordered slope histograms**. These features capture activity amplitude and
coarse rising/flat/falling structure, helping the controller retain a contiguous
region of similar signal and stop at changes in signal appearance. The selected
window then supplies RAW600 keys/values to one-way video-to-sensor attention.
The descriptor guides window selection; the original signal remains available
for multimodal fusion. The two-round shared MS-TCN and background probe are retained.

**On the matched 18-subject, seed-47 comparison, v4 improves mean Macro-F1 from
0.7405 to 0.7514 (+1.10 percentage points) and mAP@0.5 from 0.6989 to 0.7144
(+1.54 points). CPU forward time falls by 40.2%, corresponding to 1.67x speedup
in the three measured sequences.** This new table uses one seed for every
method; the preceding v3 table retains its separate three-seed evaluation.

<p align="center">
  <img src="assets/wear_shape_v4/wear_main_results.png" width="100%" alt="Envelope-shape DWA compared with five reference methods on 18 subjects and seed 47">
</p>

| Method | Subject Macro-F1 (mean +/- SD) | Concatenated Macro-F1 | Accuracy | mAP@0.5 | Avg mAP |
|---|---:|---:|---:|---:|---:|
| Video-only MS-TCN | 0.6305 +/- 0.1312 | 0.6844 | 0.7420 | 0.5996 | 0.5991 |
| Early concatenation | 0.7085 +/- 0.2230 | 0.7438 | 0.7724 | 0.6922 | 0.6836 |
| Fixed-window attention | 0.7233 +/- 0.2167 | 0.7663 | 0.7860 | 0.6750 | 0.6820 |
| Segment-guided Window Attention (SWA) | 0.7396 +/- 0.1969 | 0.7636 | 0.7918 | 0.7112 | 0.7092 |
| Sensor-driven DWA (v3) | 0.7405 +/- 0.1958 | 0.7739 | 0.7984 | 0.6989 | 0.6955 |
| **Envelope-shape DWA (v4)** | **0.7514 +/- 0.1926** | **0.7782** | **0.7994** | **0.7144** | **0.7105** |

Bold values mark the largest mean among the six complete-model methods. Subject
scores weight the 18 subjects equally; SD is across subjects. All models use
fixed final checkpoints (parent 30 epochs, probe 15 where applicable), with
normalization and controller calibration fitted on the 17 training subjects.

<p align="center">
  <img src="assets/wear_shape_v4/wear_ablation_robustness.png" width="100%" alt="Matched nine-subject seed-47 controller comparison including v4, frozen v4 outputs, window lengths and CPU forward latency">
</p>

The component comparison adds v4 to the same **nine subjects and seed 47** as
the no-resizing, no-contraction and v3-controller models. Frozen round/probe
outputs and window summaries use all 18 subjects and are labeled separately.
The controller comparison replaces the complete controller; it does not isolate
individual envelope or histogram contributions. CPU measurements use one thread,
one warm-up and five repeated forwards per subject (`sbj_0`, `sbj_9`, `sbj_17`),
including both rounds and the probe, after feature extraction and normalization.
They exclude disk I/O and do not measure training or GPU speed.

### Run the new DWA

```bash
# Draw all six updated figures from committed tables; no dataset or weights needed.
python -m pip install -e '.[plot]'
python scripts/plot_shape_results.py --output outputs/wear_shape_figures

# Download all 18 seed-47 parent/probe pairs, with archive and file SHA-256 checks.
python scripts/download_shape_weights.py
python scripts/infer_wear_shape.py \
  --data-root /path/to/WEAR_prepared --subject sbj_0 \
  --parent models/wear_shape_v4/ENVELOPE_SHAPE_DWA/seed_47/split_01/parent.pt \
  --probe models/wear_shape_v4/ENVELOPE_SHAPE_DWA/seed_47/split_01/background_probe.pt \
  --device cpu --output outputs/shape_split_01.npz
python scripts/evaluate_wear.py outputs/shape_split_01.npz \
  --output outputs/shape_split_01_metrics.json
```

To regenerate every comparison from weights, including the matching baselines
and controller controls, run:

```bash
python scripts/reproduce_shape_release.py \
  --data-root /path/to/WEAR_prepared --device cpu \
  --output outputs/shape_reproduction
```

The script downloads/verifies the required seed-47 weights automatically. The
published fold assignment is CPU on odd folds and Apple MPS on even folds;
`--device reference` reproduces that assignment on an MPS host. CPU/CUDA are
also supported; small numerical differences can arise across devices.

The [six-figure gallery and numerical tables](results/wear_shape_v4/README.md),
[algorithm and training/reproduction guide](docs/envelope_shape_pilot.md), and
[pretrained v4 release](https://github.com/shureduan/TGIF-Multimodal-Temporal-Segmentation/releases/tag/wear-shape-v4-20261020)
provide the complete path from prepared features to predictions and figures.
This is the current single-seed v4 evaluation; the earlier three-seed results
remain a separate reference.
