# calendar-v2 · Confirmatory protocol (recorded 2026-12-22 before any held-out calendar-v2 run)

`calendar-v2` ([calendar2.py](../src/income_stream_forecaster/forecasting/calendar2.py)) changes only how the `calendar` candidate breaks ties between monthly anchors. It ranks anchors by matched deposits, then exact-date matches, then smallest total timing residual, then lowest anchor. The calendar confirmation data (seeds 1200683 and 1370483) has already been inspected, so it cannot support an independent claim. This protocol uses new data.

## Evidence before this run (development data only)

- Unit tests: across anchors 1–31 and 500 cutoffs from 2023 to 2029, `calendar` is wrong at 296 of 15,500 cutoffs (every anchor except the 1st). `calendar-v2` is wrong at none.
- Development consumers 0–5999 (development cutoffs, standard seed): 2 of 15,843 windows change. The MAE difference is $0.00 (95% CI −$0.12 to +$0.12).
- The frozen generator produces monthly pay only on the 1st, and `calendar` already handles that anchor correctly. **Predicted outcome: no detectable difference.** A null result here would not show that the fix is useless. It would show that this generator cannot measure it.

## Data

- Frozen `data.py` with seeds overridden in the runner's process: **standard `2787855`**, **stress `2468733`**. Both were drawn with `secrets.randbelow` and were unused when selected.
- Consumers 8000–9999, test cutoffs 456, 486 and 516, eligible windows only. Standard is confirmatory; stress is descriptive.
- `calendar-v2` has no fitted parameters, and nothing may be tuned on these data.

## Hypothesis and analysis

- **Primary contrast:** MAE(true-label `calendar_v2`) − MAE(true-label `calendar`) over all eligible windows. Paired per window and resampled by consumer, with 2,000 draws (`evaluate.bootstrap`, seed 481).
- **Success:** the upper 95% endpoint is below **$0**. If the interval includes zero, the result is **inconclusive**, and `calendar` remains the candidate.
- **Gig non-inferiority:** in gig-only windows, the upper 95% endpoint must be below **+$25 per window**.
- **Secondary, always reported:** the number of changed windows; unflagged salaried and interruption windows (interruption tags are retrospective proxies); the inferred-label contrast with the unchanged classifier; `calendar_v2` − `rate90` and `calendar_v2` − `original`.
- **Champion rule (unchanged from baseline):** the deployable baseline aggregate champion (`rate90` with inferred labels) is replaced only if an inferred-label schedule candidate beats it with a 95% upper endpoint below zero on a confirmatory, deployable comparison. This protocol does not test that.
