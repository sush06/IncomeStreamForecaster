"""Calendar schedule variants. Expected counts come from the generator's own
weekend rule (day - max(0, weekday-4)) as an independent oracle."""
import random
from statistics import median
from datetime import date
import pytest
from income_stream_forecaster.data import DATES, EPOCH, Event, generate, CUTS
from income_stream_forecaster import forecast
from income_stream_forecaster.forecasting import forecast2
from income_stream_forecaster.forecasting.forecast2 import fit, paydays, predict


def idx(y, m, d):
    return date(y, m, d).toordinal()-EPOCH


def shifted(anchors):
    return [i-max(0,dt.weekday()-4) for i,dt in enumerate(DATES) if i>0 and dt.day in anchors]


def truth(days, cut):
    return sum(cut < d <= cut+30 for d in days)


def history(days, cut):
    return [d for d in days if cut-180 < d <= cut]


# ---- 1. Calendar enumeration (variant 'calendar') ----

def test_same_case_as_baseline_xfail_now_passes():
    days = shifted([1])
    cut = 300
    assert fit(history(days,cut),cut,'calendar').count == truth(days,cut)


def test_feb_29_is_the_last_day_for_late_anchors():
    assert paydays((30,), idx(2024,2,20), idx(2024,3,5)) == [idx(2024,2,29)]
    assert paydays((30,), idx(2025,2,20), idx(2025,3,5)) == [idx(2025,2,28)]


def test_weekend_payday_moves_back_across_month_boundary():
    # June 1 2024 is a Saturday.
    assert paydays((1,), idx(2024,5,25), idx(2024,6,5)) == [idx(2024,5,31)]


def test_year_rollover():
    # Dec 15 2024 is a Sunday, Jan 1 and Jan 15 2025 are Wednesdays.
    assert paydays((1,15), idx(2024,12,10), idx(2025,1,20)) == [
        idx(2024,12,13), idx(2025,1,1), idx(2025,1,15)]


def test_holidays_only_with_an_explicit_calendar():
    assert paydays((1,), idx(2024,12,25), idx(2025,1,5)) == [idx(2025,1,1)]
    assert paydays((1,), idx(2024,12,25), idx(2025,1,5),
                   holidays={idx(2025,1,1)}) == [idx(2024,12,31)]


def test_next_months_first_counts_when_it_shifts_into_the_horizon():
    days = shifted([1])
    cut = idx(2024,5,1)   # horizon May 2..May 31; June 1 (Sat) is paid May 31
    assert truth(days,cut) == 1
    assert forecast.schedule(history(days,cut),cut) != 1
    assert fit(history(days,cut),cut,'calendar').count == 1


@pytest.mark.parametrize('cut', range(200,500,9))
def test_semi_monthly_counts_match_shifted_calendar(cut):
    days = shifted([1,15])
    assert fit(history(days,cut),cut,'calendar').count == truth(days,cut)


def test_three_paycheck_windows():
    semi = shifted([1,15])
    cut = idx(2025,1,30)   # Feb 1, Feb 15 and Mar 1 are Saturdays: paid Jan 31, Feb 14, Feb 28
    assert truth(semi,cut) == 3
    assert fit(history(semi,cut),cut,'calendar').count == 3
    biweekly = list(range(5,548,14))
    cut = 4+14*10
    assert truth(biweekly,cut) == 3
    assert fit(history(biweekly,cut),cut,'calendar').count == 3


def test_biweekly_is_not_mistaken_for_semi_monthly():
    biweekly = list(range(1,548,14))
    for cut in range(200,500,11):
        assert fit(history(biweekly,cut),cut,'calendar').count == truth(biweekly,cut)


def test_each_deposit_matches_a_payday_at_most_once():
    # Two deposits beside every monthly payday cannot both count as hits.
    days = sorted(shifted([1])+[d+1 for d in shifted([1])])
    assert fit(history(days,300),300,'calendar') is None


def test_calendar_variant_keeps_original_period_rules():
    for p in range(8000,8030):
        _,_,_,events,labels = generate(p,'standard')
        for payer in set(labels.values()):
            days = [r.day for r in events if labels.get((r.account,r.uid))==payer]
            for cut in CUTS['test']:
                h = history(days,cut)
                old = forecast.schedule(h,cut)
                new = fit(h,cut,'calendar')
                gaps = [b-a for a,b in zip(h,h[1:])]
                typical = median(gaps) if gaps else 0
                calendar_branch = typical>25 or 12<=typical<=18
                if old is not None and not calendar_branch:
                    assert new is not None and new.count == old


# ---- 2. Missed-payment tolerance (variant 'tolerant') ----

BIWEEKLY = list(range(3,548,14))


def test_one_skipped_cycle_keeps_the_schedule():
    days = [d for d in BIWEEKLY if d != 143]
    for cut in (200,250,300):
        assert fit(history(days,cut),cut,'tolerant').count == truth(BIWEEKLY,cut)


def test_consecutive_misses_keep_the_schedule():
    days = [d for d in BIWEEKLY if d not in (185,199,213,255,269)]
    cut = 300
    assert forecast.schedule(history(days,cut),cut) is None
    assert fit(history(days,cut),cut,'tolerant').count == truth(BIWEEKLY,cut)


def test_resumed_income_projects_normally():
    days = [d for d in BIWEEKLY if not 150 < d < 200]
    f = fit(history(days,280),280,'tolerant')
    assert f.count == truth(BIWEEKLY,280) and f.missed == 0


def test_missed_payments_are_not_back_pay():
    cut = 275   # paydays 255 and 269 never arrive
    days = [d for d in BIWEEKLY if d < 250]
    f = fit(history(days,cut),cut,'tolerant')
    assert f.count == truth(BIWEEKLY,cut) == 2
    assert f.missed == 2


def test_irregular_gig_payouts_get_no_schedule():
    rng = random.Random(4)
    for trial in range(20):
        days = sorted(d+rng.randint(0,5) for d in range(1,548,7) if rng.random() > .2)
        assert fit(history(days,300),300,'tolerant') is None


def test_monthly_is_not_counted_as_semi_monthly():
    days = shifted([1])
    for cut in range(200,500,13):
        assert fit(history(days,cut),cut,'tolerant').count == truth(days,cut)


def test_weekly_and_biweekly_are_distinguished():
    weekly = list(range(2,548,7))
    for cut in (250,300,350):
        assert fit(history(weekly,cut),cut,'tolerant').count == truth(weekly,cut)
        assert fit(history(BIWEEKLY,cut),cut,'tolerant').count == truth(BIWEEKLY,cut)


@pytest.mark.parametrize('cut', range(200,500,9))
def test_tolerant_keeps_calendar_fixes(cut):
    for anchors in ([1],[1,15]):
        days = shifted(anchors)
        assert fit(history(days,cut),cut,'tolerant').count == truth(days,cut)


def test_sparse_history_has_no_schedule():
    assert fit([100,114,128],130,'tolerant') is None


# ---- 3. Gradual reduction (decay) and predict ----

def deposit(day, amount=100000):
    return Event('a',str(day),day,day,amount,'PAYROLL ATLAS')


def test_original_variant_reproduces_baseline_predict():
    for p in range(8000,8040):
        _,start,_,events,labels = generate(p,'stress')
        for cut in CUTS['test']:
            days = cut-start
            rows = forecast.snapshot(events,cut,days)
            pairs = [(r,labels.get((r.account,r.uid))) for r in rows]
            old = forecast.predict(pairs,cut,days)
            assert predict(pairs,cut,days,'original') == old[1:]


def test_decay_scales_by_missed_paydays():
    rows = [deposit(d) for d in BIWEEKLY if d < 250]
    pairs = [(r,'A') for r in rows]
    cut = 275
    # 34 days since the last deposit: inside the 40-day cliff, two missed paydays.
    assert predict(pairs,cut,cut,'tolerant')[1] == 200000
    assert predict(pairs,cut,cut,'decay',decay=.5)[1] == 50000


def test_decay_replaces_cliff_for_scheduled_streams():
    rows = [deposit(d) for d in BIWEEKLY if d < 240]
    pairs = [(r,'A') for r in rows]
    cut = 271    # 44 days silent, three missed paydays: the cliff drops it, decay keeps a reduced amount
    assert predict(pairs,cut,cut,'tolerant')[1] == 0
    assert predict(pairs,cut,cut,'decay',decay=.5)[1] == round(truth(BIWEEKLY,cut)*100000*.5**3)


def test_sparse_streams_keep_the_original_cliff():
    rows = [deposit(d) for d in (200,214,228)]
    pairs = [(r,'A') for r in rows]
    assert predict(pairs,260,260,'decay',decay=.5)[1] == predict(pairs,260,260,'original')[1] > 0
    assert predict(pairs,270,270,'decay',decay=.5)[1] == 0


def test_no_decay_without_misses():
    pairs = [(deposit(d),'A') for d in BIWEEKLY if d <= 283]
    assert predict(pairs,283,283,'decay',decay=.5) == predict(pairs,283,283,'tolerant')


def test_counter_feeds_revised_tags():
    days = shifted([1])
    assert forecast2.counter('tolerant')(history(days,300),300) == truth(days,300)
    assert forecast2.counter('tolerant')([1,2],300) is None
