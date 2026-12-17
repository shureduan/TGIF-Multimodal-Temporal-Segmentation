# Numerical result sets

- `wear_signal_v3/`: current sensor-driven DWA, four reference models, matched
  retrained controls, frozen outputs, paired statistics and figure inputs.
- `wear_18fold_metrics.csv`, `wear_summary.csv`, `wear_aggregate.json`, and
  `wear_figure_data/`: unchanged fixed-epoch v2 result record; its `FINAL_MODEL`
  is the SWA reference, not sensor-driven DWA.
- Older TGIF assets remain archived. The final Case 1 historical tables and
  corrected figures are in [the revision handoff](../docs/tgif_case1_revision_20261217/README.md);
  they supersede the earlier homepage display for final-model reporting.

See [metric definitions and cohorts](../docs/results.md) and
[reproduction commands](../docs/reproduction.md). Figures are generated from
numerical inputs; pretrained weights live in versioned GitHub Releases.
