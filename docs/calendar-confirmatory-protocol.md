# Calendar confirmation protocol (recorded 2026-12-22)

The calendar run in `results/forecasting/` is exploratory. The calendar defect was found by inspecting the standard test suite, and the stress suite's failures have been inspected, so neither suite can confirm the result. The analysis plan was set before running the fresh simulation.

## Data

- Generator: the frozen `data.py` (SHA-256 `e4dfc415…c3ea`), unmodified. Fresh seeds are applied at runtime by overriding `CONFIG['seed']` and `CONFIG['stress_seed']` in the confirmatory runner's process. `data.py` is never edited.
- Fresh held-out seeds: **standard `1200683`**, **stress `1370483`**. Both were drawn with `secrets.randbelow` and were unused when selected.
- Consumers 8000–9999, test cutoffs 456, 486 and 516, and eligible windows only (status `ok`). The standard configuration is confirmatory. The stress configuration stays descriptive.
- No parameter may be refit on these data. The calendar variant has no tuned parameters. Calibration offsets are not part of this contrast.

## Hypothesis and analysis

- **Primary contrast:** MAE(true-label `calendar`) − MAE(true-label `original`) over all eligible windows. Deltas are paired per window and resampled by consumer, with 2,000 bootstrap draws using `evaluate.bootstrap` (seed 481).
- **Success:** the upper 95% endpoint is below **$0**.
- **Gig non-inferiority:** in gig-only windows, the upper 95% endpoint of the same contrast must be below **+$25 per window** (about 2.7% of the baseline gig MAE of $934).
- **Secondary, reported regardless of the primary result:**
  - unflagged salaried windows (original-rule, visibility-corrected tags), with the same threshold;
  - interruption windows, reported descriptively because the interruption tag is a retrospective proxy;
  - the inferred-label contrast with the unchanged baseline classifier;
  - the contrast against true-label `rate90`.
- **Inconclusive:** if the primary interval includes zero, report it as inconclusive and keep `original`.
- The variants `tolerant` and `decay` are not part of this confirmation. Neither passed the development gate.

## Outputs required

Report MAE, bias, window and consumer counts, the paired difference with its interval, and migrations between original-rule and revised-rule tags. Verify `checksums/benchmark.sha256` and the baseline manifest before and after the run.
