"""Calendar schedule variants. Baseline forecast.py is left untouched as the comparator.

Variants are cumulative and only change the per-payer schedule model. The
classifier, the 90-day aggregate rate and the 90-day median amount are unchanged.

original  Baseline: forecast.schedule plus the 40-day inactivity cliff.

calendar  Baseline rules, except calendar cadences (semi-monthly 1st/15th, monthly
          day k) enumerate real paydays: day k clamped to month end, Saturday and
          Sunday moved back to Friday, optional explicit holidays moved back to
          the previous business day. Deposits match paydays one-to-one within
          +-2 days. The expected count is the number of enumerated paydays in
          (cut, cut+30], including next month's payday if it shifts inside.

tolerant  One candidate search that tolerates missed paydays. Candidates, in
          order of fewest paydays: best monthly anchor, semi-monthly, biweekly
          grid, weekly grid. Grid phase is the one that matches the most
          deposits, ties broken by deposits exactly on the grid. A candidate
          is accepted if it matches >=85% of deposits (calendar, +-2 days) or
          >=75% (grid, +-1 day, with at least half exactly on the grid, which
          separates payroll from payouts spread over several days), and >=60% of its own
          paydays between the first and last deposit have a deposit. Missed
          paydays therefore lower coverage but do not break detection. Missed
          payments are never added to the forecast as back pay: the count is
          only the paydays scheduled inside the horizon.

decay     Tolerant schedules without the 40-day cliff. A scheduled stream
          contributes count x median amount x decay**missed, where missed is
          the number of expected paydays after the last deposit (beyond the
          matching tolerance) up to the cutoff. decay is selected on
          development data only. Sparse-history fallback: streams with fewer
          than four deposits or no accepted schedule keep the Baseline rule
          (90-day rate, dropped after 40 silent days).
"""
from calendar import monthrange
from collections import defaultdict
from datetime import date, timedelta
from functools import lru_cache
from statistics import median
from typing import NamedTuple, Optional
from income_stream_forecaster.data import EPOCH
from income_stream_forecaster import forecast

VARIANTS = ('original','calendar','tolerant','decay')
CAL_TOL, GRID_TOL = 2, 1
CAL_MATCH, GRID_MATCH, GRID_EXACT, COVER = .85, .75, .5, .6
CLIFF = 40


class Fit(NamedTuple):
    count: int                 # expected paydays in (cut, cut+30]
    missed: Optional[int]      # expected paydays after the last deposit, up to cut
    cadence: str


def _day(dt):
    return dt.toordinal()-EPOCH


@lru_cache(maxsize=None)
def _month(y, m, anchors, holidays):
    n = monthrange(y,m)[1]
    out = []
    for k in anchors:
        d = date(y,m,min(k,n))
        while d.weekday()>4 or _day(d) in holidays:
            d -= timedelta(1)
        out.append(_day(d))
    return out


def paydays(anchors, lo, hi, holidays=frozenset()):
    """Shifted calendar paydays in [lo, hi] for day-of-month anchors."""
    anchors, holidays = tuple(anchors), frozenset(holidays)
    y,m = date.fromordinal(EPOCH+lo).year, date.fromordinal(EPOCH+lo).month
    # A payday nominally after hi can shift back into range.
    stop = date.fromordinal(EPOCH+hi)+timedelta(10+len(holidays))
    out = set()
    while (y,m) <= (stop.year,stop.month):
        out.update(d for d in _month(y,m,anchors,holidays) if lo <= d <= hi)
        y,m = (y+1,1) if m==12 else (y,m+1)
    return sorted(out)


def _matches(days, pays, tol):
    """Largest one-to-one matching of sorted deposits to sorted paydays within tol."""
    j = n = 0
    for d in days:
        while j < len(pays) and pays[j] < d-tol:
            j += 1
        if j < len(pays) and pays[j] <= d+tol:
            n += 1
            j += 1
    return n


def _grid(phase, period, lo, hi):
    first = lo+(phase-lo)%period
    return list(range(first, hi+1, period))


def _calendar(days, cut, anchors, cadence):
    last = days[-1]
    return Fit(len(paydays(anchors,cut+1,cut+30)), len(paydays(anchors,last+CAL_TOL+1,cut)), cadence)


def _best_monthly(days, cut):
    pays = {k:paydays((k,),days[0]-CAL_TOL,cut+CAL_TOL) for k in range(1,32)}
    return max(range(1,32), key=lambda k:(_matches(days,pays[k],CAL_TOL),-k))


def _calendar_fit(days, cut):
    """Baseline gating and thresholds, with real calendar enumeration."""
    if len(days)<4:
        return None
    gaps = [b-a for a,b in zip(days,days[1:])]
    typical = median(gaps)
    if typical>25 or 12<=typical<=18:
        anchors = (_best_monthly(days,cut),) if typical>25 else (1,15)
        hits = _matches(days,paydays(anchors,days[0]-CAL_TOL,cut+CAL_TOL),CAL_TOL)
        if hits>=.85*len(days) and typical<=34:
            return _calendar(days,cut,anchors,'monthly' if typical>25 else 'semi-monthly')
    last = days[-1]
    for period in (7,14):
        if sum(abs(g-period)<=2 for g in gaps)>=.75*len(gaps):
            return Fit((cut+30-last)//period-(cut-last)//period, (cut-last)//period, f'{period}-day')
    return None


def _tolerant_fit(days, cut):
    if len(days)<4:
        return None
    first,last = days[0],days[-1]
    for anchors,cadence in (((_best_monthly(days,cut),),'monthly'),((1,15),'semi-monthly')):
        hist = paydays(anchors,first-CAL_TOL,last+CAL_TOL)
        n = _matches(days,hist,CAL_TOL)
        if n>=CAL_MATCH*len(days) and n>=COVER*len(hist):
            return _calendar(days,cut,anchors,cadence)
    for period in (14,7):
        exact = lambda ph:sum((d-ph)%period==0 for d in days)
        phase = max(range(period), key=lambda ph:(_matches(days,_grid(ph,period,first-GRID_TOL,cut),GRID_TOL),exact(ph),-ph))
        hist = _grid(phase,period,first-GRID_TOL,last+GRID_TOL)
        n = _matches(days,hist,GRID_TOL)
        if n>=GRID_MATCH*len(days) and n>=COVER*len(hist) and exact(phase)>=GRID_EXACT*len(days):
            return Fit(len(_grid(phase,period,cut+1,cut+30)),
                       len(_grid(phase,period,last+GRID_TOL+1,cut)), f'{period}-day')
    return None


def fit(days, cut, variant):
    return _fit(tuple(days), cut, variant)


@lru_cache(maxsize=200000)
def _fit(days, cut, variant):
    days = list(days)
    if variant=='original':
        count = forecast.schedule(days,cut)
        return None if count is None else Fit(count,None,'baseline')
    if variant=='calendar':
        return _calendar_fit(days,cut)
    if variant in ('tolerant','decay'):
        return _tolerant_fit(days,cut)
    raise ValueError(variant)


def counter(variant):
    """Adapter for diagnose.tags: expected deposits in the horizon, or None."""
    def count(days, cut):
        f = fit(days,cut,variant)
        return None if f is None else f.count
    return count


def predict(pairs, cut, days, variant, decay=None):
    """Return (90-day rate, stream) totals in cents, as in forecast.predict."""
    if variant=='original':
        return forecast.predict(pairs,cut,days)[1:]
    horizon = min(days,90)
    groups = defaultdict(list)
    total = 0
    for row,payer in pairs:
        if payer and row.day>cut-horizon:
            groups[payer].append(row)
            total += row.amount
    projected = 0
    for payer,rows in groups.items():
        dates = [r.day for r,p in pairs if p==payer and r.day>cut-180]
        f = fit(dates,cut,variant)
        silent = cut-rows[-1].day>CLIFF
        if f is not None and variant=='decay':
            projected += f.count*median(r.amount for r in rows)*decay**f.missed
        elif silent:
            continue
        elif f is None:
            projected += sum(r.amount for r in rows)*30/horizon
        else:
            projected += f.count*median(r.amount for r in rows)
    return round(total*30/horizon),round(projected)
