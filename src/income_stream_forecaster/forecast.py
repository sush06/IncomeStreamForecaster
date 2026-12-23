"""Forecasts use only posted observations. No simulator labels."""
from collections import defaultdict
from statistics import median
from income_stream_forecaster.data import DATES


def snapshot(events, cut, days):
    latest = {}
    for row in events:
        key = row.account,row.uid
        if row.available <= cut and (key not in latest or latest[key].available <= row.available):
            latest[key] = row
    return sorted((r for r in latest.values() if r.status=='posted'
                   and cut-days < r.day <= cut), key=lambda r:r.day)


EXCLUDED = {'REFUND':'refund', 'TRANSFER':'transfer', 'REVERSAL':'reversal',
            'LOAN':'loan proceeds', 'CASHOUT':'wallet cash-out'}
PREFIXES = ('DIRECT DEP ', 'PAYROLL ', 'PAYOUT ')


def identify(row):
    name = row.description.upper().strip()
    if row.amount <= 0 or any(x in name for x in EXCLUDED):
        return None
    for prefix in PREFIXES:
        if name.startswith(prefix):
            return name[len(prefix):].strip() or None
    return None


def explain(row):
    """Say which rule counted or excluded a row. Mirrors identify()."""
    payer = identify(row)
    if payer:
        return 'counted as '+payer
    if row.amount <= 0:
        return 'excluded: outflow'
    name = row.description.upper().strip()
    for word,why in EXCLUDED.items():
        if word in name:
            return f'excluded: {why} (description contains {word})'
    return 'excluded: no recognized income prefix'


def schedule(days, cut):
    """Return expected count, or None for sparse/ambiguous histories."""
    if len(days)<4:
        return None
    gaps = [b-a for a,b in zip(days,days[1:])]
    typical = median(gaps)
    if typical>25 or 12<=typical<=18:
        # Calendar anchors 1/15 and monthly day-of-month, with weekend tolerance.
        anchor = round(median([DATES[d].day for d in days])) if typical>25 else 1
        anchors = (anchor,) if typical>25 else (1,15)
        hits = sum(any(abs(DATES[d].day-a)<=2 for a in anchors) for d in days)
        if hits>=.85*len(days) and typical<=34:
            return sum(dt.day in anchors for dt in DATES[cut+1:cut+31])
    for period in (7,14):
        if sum(abs(g-period)<=2 for g in gaps)>=.75*len(gaps):
            return (cut+30-days[-1])//period - (cut-days[-1])//period
    return None


def predict(pairs,cut,days):
    """Return last 30, adjusted 90 and stream totals in cents."""
    horizon = min(days,90)
    groups = defaultdict(list)
    recent = total = 0
    for row,payer in pairs:
        if payer and row.day>cut-horizon:
            groups[payer].append(row)
            total += row.amount
            if row.day>cut-30:
                recent += row.amount
    projected = 0
    for payer,rows in groups.items():
        # Use up to six months for cadence, 90 days for amounts.
        if cut-rows[-1].day>40:
            continue
        dates = [r.day for r,p in pairs if p==payer and r.day>cut-180]
        count = schedule(dates,cut)
        if count is None:
            projected += sum(r.amount for r in rows)*30/horizon
        else:
            projected += count*median(r.amount for r in rows)
    return recent,round(total*30/horizon),round(projected)
