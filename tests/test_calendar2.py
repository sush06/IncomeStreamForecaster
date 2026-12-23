"""calendar-v2: monthly anchor ties broken by exact-date matches, then timing residuals.

The oracle below is independent of forecast2: nominal day k clamped to month end,
Saturday/Sunday moved back to Friday, built straight from datetime for 2023-2029.
"""
from calendar import monthrange
from datetime import date
import pytest
from income_stream_forecaster.data import EPOCH, CUTS, generate
from income_stream_forecaster.forecasting import forecast2
from income_stream_forecaster.forecasting import calendar2


def oracle(k, years=range(2023,2030)):
    out = []
    for y in years:
        for m in range(1,13):
            d = date(y,m,min(k,monthrange(y,m)[1]))
            out.append(d.toordinal()-EPOCH-max(0,d.weekday()-4))
    return out


def truth(days, cut):
    return sum(cut < d <= cut+30 for d in days)


def history(days, cut):
    return [d for d in days if cut-180 < d <= cut]


def idx(y,m,d):
    return date(y,m,d).toordinal()-EPOCH


CUTOFFS = range(-200, 1800, 4)   # covers Feb 2024 and Feb 2028 (leap) inside the horizon


@pytest.mark.parametrize('k', range(1,32))
def test_every_monthly_anchor_counts_correctly(k):
    days = oracle(k)
    bad = [cut for cut in CUTOFFS
           if (f := calendar2.fit(history(days,cut),cut)) is None or f.count != truth(days,cut)]
    assert bad == []


@pytest.mark.parametrize('k', range(1,32))
def test_every_monthly_anchor_selects_the_true_anchor(k):
    days = oracle(k)
    cut = idx(2025,6,10)
    assert calendar2.anchor(history(days,cut),cut) == k or (k>28 and calendar2.anchor(history(days,cut),cut)>28
                                                            and _same_paydays(k, calendar2.anchor(history(days,cut),cut), cut))


def _same_paydays(a, b, cut):
    # Anchors 29-31 coincide in short months; only paydays that differ matter.
    lo, hi = cut-180, cut+31
    return forecast2.paydays((a,),lo,hi) == forecast2.paydays((b,),lo,hi)


@pytest.mark.xfail(strict=True, reason='Known defect of the preserved calendar candidate: monthly '
                   'anchor ties are broken toward the lowest day, choosing 13/14 for the 15th, '
                   '27 for the 28th and 1/29/30 for the 31st.')
@pytest.mark.parametrize('k', (15,28,31))
def test_original_calendar_candidate_mishandles_anchor_ties(k):
    days = oracle(k)
    bad = [cut for cut in CUTOFFS
           if (f := forecast2.fit(history(days,cut),cut,'calendar')) is None or f.count != truth(days,cut)]
    assert bad == []


def test_leap_day_and_clamping_in_the_horizon():
    for k in (29,30,31):
        days = oracle(k)
        cut = idx(2028,2,10)       # Feb 29 2028 is a Tuesday
        assert idx(2028,2,29) in days
        assert calendar2.fit(history(days,cut),cut).count == truth(days,cut) == 1


def test_weekend_shift_across_month_boundary_for_the_first():
    days = oracle(1)
    cut = idx(2024,5,25)          # June 1 2024 is a Saturday, paid May 31
    assert calendar2.fit(history(days,cut),cut).count == truth(days,cut) == 1


# ---- tie-break ranking ----

def test_exact_matches_break_ties_between_anchors():
    deposits = [10,40,70,100]
    candidates = {13:[8,38,68,98], 14:[9,39,69,99], 15:[10,40,70,100]}
    assert calendar2.choose_anchor(deposits,candidates) == 15


def test_timing_residuals_break_ties_when_exact_matches_tie():
    deposits = [10,41,72,100,131]
    # Both candidates match all deposits within 2 days with two exact hits;
    # anchor 16 is closer on the others (total residual 3 versus 5).
    candidates = {15:[10,40,70,100,129], 16:[10,40,71,100,132]}
    assert calendar2.choose_anchor(deposits,candidates) == 16


def test_more_matches_still_win_first():
    deposits = [10,40,70,100]
    candidates = {14:[9,39,69,99], 20:[10,40,200,300]}
    assert calendar2.choose_anchor(deposits,candidates) == 14


def test_remaining_ties_take_the_lowest_anchor():
    assert calendar2.choose_anchor([10,40],{29:[10,40],30:[10,40]}) == 29


# ---- everything else matches the preserved calendar candidate ----

def test_non_monthly_fits_match_the_calendar_candidate():
    checked = 0
    for p in range(8000,8060):
        _,_,_,events,labels = generate(p,'stress')
        for payer in set(labels.values()):
            days = [r.day for r in events if labels.get((r.account,r.uid))==payer]
            for cut in CUTS['test']:
                old = forecast2.fit(history(days,cut),cut,'calendar')
                if old is None or old.cadence != 'monthly':
                    assert calendar2.fit(history(days,cut),cut) == old
                    checked += 1
    assert checked > 100


def test_predict_matches_calendar_candidate_when_given_its_fit():
    from income_stream_forecaster.forecast import snapshot
    for p in range(8000,8030):
        _,start,_,events,labels = generate(p,'standard')
        for cut in CUTS['test']:
            rows = snapshot(events,cut,cut-start)
            pairs = [(r,labels.get((r.account,r.uid))) for r in rows]
            same = calendar2.predict(pairs,cut,cut-start,fitter=lambda d,c:forecast2.fit(d,c,'calendar'))
            assert same == forecast2.predict(pairs,cut,cut-start,'calendar')


def test_counter_for_tags():
    days = oracle(15)
    cut = idx(2025,1,14)
    assert calendar2.counter(history(days,cut),cut) == truth(days,cut) == 1
