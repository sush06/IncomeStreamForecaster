"""calendar-v2: a separate candidate. forecast2's 'calendar' candidate is preserved unchanged.

Identical to forecast2 'calendar' (Baseline gating, real-date enumeration,
weekend shifts, one-to-one matching within +-2 days, 40-day cliff), except for
the monthly anchor. Calendar broke ties between anchors 1..31 toward the lowest
day, so pay on the 15th could be read as the 13th, the 28th as the 27th and the
31st as the 29th or the next month's 1st. calendar-v2 ranks anchors by:

1. deposits matched within +-2 days (as before)
2. deposits matched on the exact shifted payday
3. smallest total absolute timing residual of matched deposits
4. lowest anchor (anchors 29-31 can produce identical paydays)
"""
from collections import defaultdict
from functools import lru_cache
from statistics import median
from income_stream_forecaster.forecasting import forecast2
from income_stream_forecaster.forecasting.forecast2 import CAL_TOL, CLIFF, Fit, paydays


def _rank(days, pays, tol=CAL_TOL):
    j = n = exact = residual = 0
    for d in days:
        while j < len(pays) and pays[j] < d-tol:
            j += 1
        if j < len(pays) and pays[j] <= d+tol:
            r = abs(pays[j]-d)
            n, exact, residual, j = n+1, exact+(r==0), residual+r, j+1
    return n, exact, -residual


def choose_anchor(days, candidates):
    return max(sorted(candidates), key=lambda k:(*_rank(days,candidates[k]),-k))


def anchor(days, cut):
    return choose_anchor(days,{k:paydays((k,),days[0]-CAL_TOL,cut+CAL_TOL) for k in range(1,32)})


def fit(days, cut):
    return _fit(tuple(days),cut)


@lru_cache(maxsize=200000)
def _fit(days, cut):
    days = list(days)
    if len(days)<4:
        return None
    gaps = [b-a for a,b in zip(days,days[1:])]
    typical = median(gaps)
    if typical>25 or 12<=typical<=18:
        anchors = (anchor(days,cut),) if typical>25 else (1,15)
        hits = _rank(days,paydays(anchors,days[0]-CAL_TOL,cut+CAL_TOL))[0]
        if hits>=.85*len(days) and typical<=34:
            return forecast2._calendar(days,cut,anchors,'monthly' if typical>25 else 'semi-monthly')
    last = days[-1]
    for period in (7,14):
        if sum(abs(g-period)<=2 for g in gaps)>=.75*len(gaps):
            return Fit((cut+30-last)//period-(cut-last)//period,(cut-last)//period,f'{period}-day')
    return None


def counter(days, cut):
    f = fit(days,cut)
    return None if f is None else f.count


def predict(pairs, cut, days, fitter=fit):
    """(90-day rate, stream) in cents; same structure as forecast2.predict without decay."""
    horizon = min(days,90)
    groups = defaultdict(list)
    total = 0
    for row,payer in pairs:
        if payer and row.day>cut-horizon:
            groups[payer].append(row)
            total += row.amount
    projected = 0
    for payer,rows in groups.items():
        if cut-rows[-1].day>CLIFF:
            continue
        f = fitter([r.day for r,p in pairs if p==payer and r.day>cut-180],cut)
        if f is None:
            projected += sum(r.amount for r in rows)*30/horizon
        else:
            projected += f.count*median(r.amount for r in rows)
    return round(total*30/horizon),round(projected)
