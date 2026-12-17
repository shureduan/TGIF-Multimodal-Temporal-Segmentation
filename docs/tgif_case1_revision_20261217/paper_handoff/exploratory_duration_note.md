# Optional supplement: activity-duration reconstruction

This is a read-only recomputation of archived predictions, with no retraining or
new model selection. It inherits historical label-assisted preprocessing and
dependent validation. It is not independent duration or capacity validation.

| Activity | Full-frame mean absolute error (s / historical chunk) | Multimodal mean absolute error (s / historical chunk) |
|---|---:|---:|
| Idle | 7.46 | 6.28 |
| Sewing | 11.42 | 8.72 |
| Handling | 9.92 | 7.74 |

Full anchor support spans approximately 299.8329–299.8996 s per chunk; after
unknown labels are excluded, common valid coverage spans 295.8956–299.8996 s.
Do not call these complete 300-second-window errors. No incomplete coverage
was extrapolated or rescaled to 300 seconds.

Original timestamps define midpoint boundaries between adjacent anchors.
Predicted and reference durations are integrated over identical valid-label
support. The three class totals each conserve valid duration. Six chunks are
averaged within each split, then the five split means are averaged equally.
Repeated selections remain, consistently with the historical protocol. This is
not an estimate based on independent workstation replications.

The descriptive Handling discrepancy changes from 9.92 to 7.74 s per chunk.
Configuration differences, label-assisted alignment, dependent crops and
checkpoint selection prevent attribution of this difference specifically to DWA.

## Optional manuscript paragraph

> As an exploratory post-hoc reconstruction, we integrated the archived chunk predictions over timestamp-midpoint intervals shared with valid annotations. The mean absolute Handling-duration discrepancy was 9.92 s for the full-frame configuration and 7.74 s for the multimodal configuration per historical approximately-five-minute chunk. Unknown-label intervals were excluded from both prediction and reference totals. These estimates inherit the label-assisted preprocessing, dependent validation selections and model-configuration differences of the historical experiment; they are not an independent duration-validation result or a measurement of per-item cycle time.

Sources: `reports/exploratory_chunk_durations.csv` and
`reports/exploratory_duration_summary.csv`. If included, place this in a supplement
with the same scope qualifications in the main text. It does not replace the
main metrics or the separate stricter video audits.
