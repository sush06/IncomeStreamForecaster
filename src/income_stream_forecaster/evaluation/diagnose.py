"""Evaluation-only error attribution. Reads simulator labels and future events.

Tags each 30-day target window with the income events that hit it, using the
true payer labels. Two views of the data are kept apart:

- history (activity, cadence, typical amount) comes from forecast.snapshot at
  the cutoff, so a row posted on the cutoff but visible later, a pending row,
  or a revision published after the cutoff never shapes history features
- realized outcomes and the retrospective stop label use each row's final
  revision, because they describe what eventually happened

Events:

- interruption: an active payer's final deposit lands before the window ends,
  at least 40 days before the end of the data (so it is a stop, not truncation)
- missed: a scheduled payer delivers fewer deposits than its schedule predicts
- bonus / partial: a scheduled payer's deposit is >1.35x or <0.65x its
  trailing 90-day median amount

`actual_regular` replaces bonus and partial amounts with that median, so the
error against it removes amount shocks while keeping timing and stops.
Nothing here is available to forecasts.
"""
from collections import defaultdict
from statistics import median
from income_stream_forecaster.forecast import schedule, snapshot

LAST_DAY = 547
ORDER = ('interruption','missed','partial','bonus')


def by_payer(rows, labels):
    streams = defaultdict(list)
    for row in rows:
        key = row.account,row.uid
        if key in labels and row.status=='posted' and row.amount>0:
            streams[labels[key]].append(row)
    for rows in streams.values():
        rows.sort(key=lambda r:r.day)
    return streams


def tags(events, labels, cut, days, counter=schedule):
    """counter(days, cut) gives a payer's expected deposits in (cut, cut+30], or None."""
    final = {}
    for row in sorted(events, key=lambda r:r.available):
        final[row.account,row.uid] = row
    outcomes = by_payer(final.values(), labels)
    history = by_payer(snapshot(events, cut, days), labels)
    flags = dict.fromkeys(ORDER, False)
    actual = regular = 0
    for payer,rows in outcomes.items():
        before = history.get(payer, [])
        inside = [r for r in rows if cut < r.day <= cut+30]
        actual += sum(r.amount for r in inside)
        regular += sum(r.amount for r in inside)
        # Same activity rule as forecast.predict.
        if not before or cut-before[-1].day>40:
            continue
        last_day = rows[-1].day
        stopped = last_day < cut+30 and last_day <= LAST_DAY-40
        flags['interruption'] |= stopped
        count = counter([r.day for r in before if r.day>cut-180], cut)
        if count is None:
            continue
        flags['missed'] |= not stopped and len(inside) < count
        recent = [r.amount for r in before if r.day>cut-90] or [before[-1].amount]
        typical = median(recent)
        for r in inside:
            ratio = r.amount/typical
            if ratio>1.35 or ratio<0.65:
                flags['bonus' if ratio>1.35 else 'partial'] = True
                regular += typical-r.amount
    event = next((name for name in ORDER if flags[name]), 'clean')
    return dict(flags, event=event, actual_true=actual, actual_regular=round(regular))
