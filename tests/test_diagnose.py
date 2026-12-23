from income_stream_forecaster.data import Event
from income_stream_forecaster.evaluation.diagnose import tags


def pay(day, amount=100000, uid=None):
    return Event('a', uid or str(day), day, day, amount, 'PAYROLL ATLAS')


def run(events, cut=100, days=100):
    labels = {(r.account,r.uid):'Atlas' for r in events}
    return tags(events, labels, cut, days)


BIWEEKLY = range(2, 548, 14)
LATER = [pay(d) for d in BIWEEKLY if d > 128]  # keeps streams active past the window


def test_clean_window():
    t = run([pay(d) for d in BIWEEKLY])
    assert t['event'] == 'clean' and t['actual_regular'] == t['actual_true'] == 200000


def test_interruption():
    t = run([pay(d) for d in BIWEEKLY if d < 110])
    assert t['event'] == 'interruption' and t['interruption']


def test_missed_deposit():
    t = run([pay(d) for d in BIWEEKLY if d != 114])
    assert t['event'] == 'missed' and not t['interruption']


def test_bonus_and_partial_are_regularized():
    events = [pay(d, 160000 if d == 114 else 50000 if d == 128 else 100000) for d in BIWEEKLY]
    t = run(events)
    assert t['bonus'] and t['partial'] and t['event'] == 'partial'
    assert t['actual_true'] == 210000 and t['actual_regular'] == 200000


def test_end_of_data_is_not_interruption():
    t = run([pay(d) for d in BIWEEKLY], cut=520, days=520)
    assert not t['interruption']


def test_unobserved_history_is_ignored():
    # History before the observation start cannot define a schedule.
    t = run([pay(d) for d in BIWEEKLY if d != 114], days=20)
    assert not t['missed'] and t['event'] == 'clean'


# Visibility: history features come from what the forecaster could see at the cutoff.

def test_deposit_posted_on_cutoff_but_visible_next_day_is_not_history():
    events = [pay(d) for d in (58,72,86)] + [pay(100)._replace(available=101)]
    events += [pay(d) for d in BIWEEKLY if d >= 128]  # 114 never arrives
    t = run(events, cut=100, days=50)
    # Only three deposits were visible at day 100, too few for a schedule.
    assert not t['missed'] and t['event'] == 'clean'


def test_revision_after_cutoff_does_not_change_typical_amount():
    events = [pay(d) for d in BIWEEKLY if d <= 100]
    events += [pay(d)._replace(available=105, amount=300000) for d in (30,58,72,86)]
    events += [pay(114), pay(128)] + LATER
    t = run(events, cut=100, days=90)
    assert t['event'] == 'clean' and not t['partial']


def test_realized_outcome_uses_final_revision():
    events = [pay(d) for d in BIWEEKLY if d <= 100]
    events += [pay(114), pay(114)._replace(available=120, amount=50000), pay(128)] + LATER
    t = run(events, cut=100, days=90)
    assert t['actual_true'] == 150000 and t['partial']


def test_pending_history_row_is_not_visible_until_posted():
    events = [pay(d) for d in (58,72,86)]
    events += [pay(100)._replace(status='pending'), pay(100)._replace(available=102)]
    events += [pay(d) for d in BIWEEKLY if d >= 128]  # 114 never arrives
    t = run(events, cut=100, days=50)
    assert not t['missed'] and t['event'] == 'clean'


def test_pending_target_row_counts_once_posted():
    events = [pay(d) for d in BIWEEKLY if d <= 100]
    events += [pay(114)._replace(status='pending'), pay(114)._replace(available=116), pay(128)] + LATER
    t = run(events, cut=100, days=90)
    assert t['actual_true'] == 200000 and t['event'] == 'clean'


def test_later_revisions_of_history_rows_do_not_change_tags():
    from income_stream_forecaster.data import CUTS, generate
    _,start,gaps,events,labels = generate(8000,'standard')
    for cut in CUTS['test']:
        days = cut-start
        revised = events+[r._replace(available=cut+1, amount=r.amount*3)
                          for r in events if r.day<=cut and r.available<=cut and r.amount>0]
        assert tags(revised,labels,cut,days) == tags(events,labels,cut,days)


def test_schedule_rule_is_pluggable_for_revised_tags():
    events = [pay(d) for d in BIWEEKLY]
    labels = {(r.account,r.uid):'Atlas' for r in events}
    assert tags(events,labels,100,100)['event'] == 'clean'
    assert tags(events,labels,100,100,counter=lambda days,cut:3)['event'] == 'missed'
