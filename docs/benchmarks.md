# Forecast benchmarks

Each window covers the 30 days after a cutoff. All methods see the same account history available at that cutoff. Windows with incomplete target coverage are excluded. Mean absolute error (MAE) is measured in dollars per window. The paired bootstrap resamples consumers so that windows from one person stay together.

## Reading the results

- [Baseline](../results/metrics.csv). In the stress simulation, inferred payer schedules increased MAE by $59.96 relative to the trailing 90-day rate. Substituting true labels reduced MAE by $26.88 in a follow-up diagnostic.
- [Schedule comparison](../results/forecasting/contrasts.csv). The comparison separates calendar changes from the effects of classification. The original test windows informed the calendar fix, so the confirmation runs use fresh seeds.
- [Income detection](../results/detection/summary.json). With the same 90-day rate, behavioral LightGBM reduced stress MAE by $336.34 relative to rules on development data.
- [Payer grouping](../results/grouping/summary.json). Hybrid grouping reduced stress MAE by $114.02 relative to exact matching with calendar forecasts. Its difference from the behavioral 90-day rate was $5.65, with a 95% interval from −$9.90 to $20.69.

## Confirmation runs

| Protocol | Comparison | Results |
|---|---|---|
| [Calendar](calendar-confirmatory-protocol.md) | Calendar correction versus original schedules | [Summary](../results/confirmation/calendar/summary.json) |
| [Monthly anchors](calendar-v2-confirmatory-protocol.md) | Revised tie handling versus calendar correction | [Summary](../results/confirmation/calendar_v2/summary.json) |

The archived summaries retain the filenames and hashes recorded at execution. The linked protocols use the current project paths and terminology. Their seeds, comparisons and decision rules are unchanged.

## Data limitations

The generator uses a small vocabulary. The Plaid Sandbox fixtures have model-assisted labels from one annotator, with no documented independent review. The [development audit](../dev_corpus/audit.md) checks data integrity and overlap. Neither source measures performance on real accounts.
