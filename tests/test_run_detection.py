import json
import numpy as np
import pytest
from income_stream_forecaster.experiments import run_detection as r


def test_split_is_deterministic_disjoint_and_below_6000():
    a, b = r.split_people(500), r.split_people(500)
    assert a == b
    sets = [set(v) for v in a.values()]
    assert sum(map(len, sets)) == 500 and not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert max(max(v) for v in a.values()) < 6000 and [len(v) for v in a.values()] == [300, 100, 100]
    with pytest.raises(ValueError):
        r.split_people(6001)


def test_periods_are_ordered_and_disjoint():
    p = [r.PERIODS[k] for k in ('train', 'validation', 'test')]
    assert all(a[1] < b[0] for a, b in zip(p, p[1:])) and all(lo <= hi for lo, hi in p)
    # Forecast targets (cut, cut + 30] fall inside the test period (day 366 = 2024-12-31).
    assert min(r.FORECAST_CUTS) >= 366 and max(r.FORECAST_CUTS) + 30 <= 547


def test_protected_files_verify():
    assert r.verify_protected() == []


def test_scores_by_transaction_and_dollar():
    s = r.scores([1, 1, 0, 0], [0.9, 0.2, 0.8, 0.1], [True, False, True, False], [100, 300, 50, 10])
    assert s['transaction']['precision'] == 0.5 and s['transaction']['recall'] == 0.5
    assert s['dollar']['precision'] == pytest.approx(100 / 150) and s['dollar']['recall'] == pytest.approx(0.25)
    assert s['brier'] == pytest.approx((0.01 + 0.64 + 0.64 + 0.01) / 4)


def test_bootstrap_resamples_people_and_pairs_against_the_rule():
    persons = np.repeat(np.arange(20), 5)
    y = np.tile([1, 1, 0, 0, 1], 20)
    rule = y.astype(bool).copy()
    rule[::5] = False                                       # one miss per person
    b = r.bootstrap_f1(persons, y, {'rule': rule, 'perfect': y.astype(bool)}, np.ones(100), draws=200)
    assert b['perfect']['transaction_f1_ci'] == [1.0, 1.0]
    lo, hi = b['perfect']['transaction_f1_minus_rule_ci']
    assert lo == pytest.approx(hi) and lo > 0                # identical per-person structure: no spread


def test_each_person_has_one_split_in_both_suites():
    splits = r.split_people(10)
    d, _ = r.build_generator(splits)
    by = {}
    for p, sp, su in zip(d['person'], d['split'], d['suite']):
        by.setdefault(int(p), set()).add(str(sp))
    assert all(len(v) == 1 for v in by.values()) and set(d['suite'].tolist()) == {'standard', 'stress'}


def _txn(uid, posted, available=None, cents=100000, desc='PAYROLL ACME'):
    from income_stream_forecaster import data
    from income_stream_forecaster.classification import schema
    iso = lambda d: data.date.fromordinal(data.EPOCH + d).isoformat()
    return schema.Txn('generator:test', 'gen-test-1', 'gen-test-1:checking', uid, 0, iso(available or posted),
                      iso(posted), iso(posted), cents, 'USD', desc, 'posted', 'depository', 'checking')


def test_pre_observation_inflows_are_not_visible():
    rows = [_txn('a', 10), _txn('b', 20), _txn('c', 21), _txn('d', 35)]
    segs = r.segments(rows, 20, [])
    assert [[t.transaction_id for t in s] for s in segs] == [['c', 'd']]   # day <= start excluded
    assert set(r.visible_features(rows, 20, [])) == {r.im.rkey(t) for t in rows[2:]}


def test_gap_day_rows_are_excluded_and_history_splits_at_the_gap():
    rows = [_txn('a', 5), _txn('b', 19), _txn('gap', 50), _txn('c', 51), _txn('d', 65)]
    segs = r.segments(rows, 0, [50])
    assert [[t.transaction_id for t in s] for s in segs] == [['a', 'b'], ['c', 'd']]
    assert r.im.rkey(rows[2]) not in r.visible_features(rows, 0, [50])


def test_features_reset_after_a_gap_and_late_pre_gap_revisions_stay_before_it():
    i = r.im.FEATURES.index('prior_same')
    h = r.im.FEATURES.index('history_days')
    # 'late' is posted the day before the gap but only becomes available after it.
    rows = [_txn('a', 10), _txn('b', 24), _txn('late', 49, available=52), _txn('c', 60), _txn('d', 74)]
    f = r.visible_features(rows, 0, [50])
    full = r.im.features(rows)
    key = lambda u: r.im.rkey(next(t for t in rows if t.transaction_id == u))
    assert full[key('c')][i] == 3                           # unsegmented: pre-gap history leaks in
    assert f[key('c')][i] == 0 and f[key('c')][h] == 0      # first post-gap row starts from nothing
    assert f[key('d')][i] == 1                              # only 'c' is prior; 'late' never enters
    assert f[key('late')][i] == 2                           # still featured, in the pre-gap segment


def test_build_generator_has_zero_ineligible_targets():
    splits = r.split_people(60)
    d, _ = r.build_generator(splits)
    audit = r.audit_visibility(d)
    assert audit['featured_rows_ineligible'] == 0 and all(v == 0 for v in audit.values())
    assert d.excluded['pre_observation_inflows'] > 0                 # the fix actually removed rows
    # Row identity unchanged: every featured row is a generator_rows Txn with the same uid and account.
    p, su = int(d['person'][0]), d['suite'][0]
    full = {(t.account_subtype, t.transaction_id) for t in r.devcorpus.generator_rows(p, su)[0]}
    m = (d['person'] == p) & (d['suite'] == su)
    assert {(a, u) for a, u in zip(d['account'][m], d['uid'][m])} <= full


@pytest.fixture(scope='module')
def smoke(tmp_path_factory):
    out = tmp_path_factory.mktemp('s2a3')
    s = r.main(['--persons', '40', '--out', str(out)])
    return s, out


def test_end_to_end_run_writes_reports_and_passes_its_checks(smoke):
    s, out = smoke
    assert {p.name for p in out.iterdir()} == {'summary.json', 'report.md', 'metrics.csv', 'windows.csv'}
    assert s['protection'] is True and s['forecast_rule_mismatches'] == 0
    assert s['invariance']['persons_with_changes'] == 0 and s['invariance']['rows_checked'] > 0
    assert s['visibility']['featured_rows_ineligible'] == 0 and s['visibility']['forecast_inflows_without_lookup'] == 0
    assert set(s['overlap']['persons'].values()) == {0} and set(s['overlap']['consumers'].values()) == {0}
    assert s['selected_by_validation'] in r.LEARNED
    assert json.loads((out / 'summary.json').read_text(encoding='utf8'))['design']['persons'] == 40


def test_forecast_windows_are_matched_across_labellings(smoke):
    s, out = smoke
    header = (out / 'windows.csv').read_text(encoding='utf8').splitlines()[0].split(',')
    for name in ('true',) + r.NAMES:
        assert f'{name}_rate90' in header and f'{name}_calendar' in header


def test_report_names_no_reserved_source(smoke):
    _, out = smoke
    text = (out / 'report.md').read_text(encoding='utf8').lower()
    assert 'moneydata' not in text and 'dodatathings' not in text
