import math
import numpy as np
import pytest
from income_stream_forecaster.classification import devcorpus
from income_stream_forecaster import forecast
from income_stream_forecaster.classification import income_models as im
from income_stream_forecaster.classification import schema


def T(tid, day, cents, desc, acct='c1:chk', cons='c1', rev=0, avail=None, status='posted', src='s', sub='checking'):
    return schema.Txn(src, cons, acct, tid, rev, avail or day, day, day, cents, 'USD', desc, status, 'depository', sub)


def biweekly(n=8, start=1, cents=150000, desc='ACME PAYROLL'):
    from datetime import date, timedelta
    d0 = date(2025, 1, start)
    return [T(f'p{i}', (d0 + timedelta(14 * i)).isoformat(), cents, desc) for i in range(n)]


def same(a, b):
    return all((math.isnan(x) and math.isnan(y)) or x == y for x, y in zip(a, b))


def test_regression_behavior_fits_in_a_fresh_process_without_text_first():
    # LightGBM crashed (access violation) when loaded before scikit-learn in a new interpreter.
    import subprocess
    import sys
    code = ('import numpy as np; from income_stream_forecaster.classification import income_models as im\n'
            'X = np.random.default_rng(0).random((400, len(im.FEATURES))); y = (X[:, 0] > .5).astype(int)\n'
            'print(im.Behavior().fit(None, X, y).proba(None, X, None).shape)\n')
    r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and r.stdout.strip() == '(400,)', r.stderr[-500:]


def test_feature_names_hold_no_identifier_or_label_field():
    assert not set(im.FEATURES) & set(im.FORBIDDEN)
    assert not set(im.Hybrid.columns) & set(im.FORBIDDEN)
    assert not set(im.Stacked.columns) & set(im.FORBIDDEN)


def test_recurrence_features_on_a_biweekly_series():
    rows = biweekly()
    f = dict(zip(im.FEATURES, im.features(rows)[im.rkey(rows[-1])]))
    assert f['prior_same'] == 7 and f['median_gap'] == 14 and f['share_gap_14'] == 1.0
    assert f['days_since_same'] == 14 and f['exact_amount_share'] == 1.0 and f['amount_ratio'] == 1.0
    first = dict(zip(im.FEATURES, im.features(rows)[im.rkey(rows[0])]))
    assert first['prior_same'] == 0 and math.isnan(first['median_gap'])


def test_regression_features_are_invariant_to_any_future_change():
    rows = biweekly() + [T('x1', '2025-02-03', 4000, 'ZELLE FROM AL'), T('o1', '2025-02-10', -21000, 'TO SAVINGS')]
    cutoff = '2025-02-20'
    future = []
    for t in rows:
        if t.available_on > cutoff:
            t = t._replace(description='SOMETHING ELSE', amount_cents=t.amount_cents * 3)
        future.append(t)
    future += [T('n1', '2025-03-01', 999900, 'NEW PAYER'), T('n2', '2025-02-21', -150000, 'MIRROR', acct='c1:sav'),
               T('p1', '2025-01-15', 1, 'REVISED LATER', rev=1, avail='2025-03-05')]
    a, b = im.features(rows), im.features(future)
    early = [k for k, t in zip(map(im.rkey, rows), rows) if t.available_on <= cutoff and t.amount_cents > 0]
    assert early and all(same(a[k], b[k]) for k in early)


def test_features_ignore_identifier_values():
    rows = biweekly() + [T('o1', '2025-01-15', -150000, 'MOVE', acct='c1:sav')]
    renamed = [t._replace(source_id='zz', consumer_id='qq', account_id={'c1:chk': 'A', 'c1:sav': 'B'}[t.account_id],
                          transaction_id='t' + t.transaction_id[::-1]) for t in rows]
    fa, fb = im.features(rows), im.features(renamed)
    assert all(same(fa[im.rkey(x)], fb[im.rkey(y)]) for x, y in zip(rows, renamed) if x.amount_cents > 0)


def test_mirror_outflow_must_be_in_another_account_and_visible():
    inflow = T('i', '2025-01-10', 21000, 'TRANSFER IN')
    col = im.FEATURES.index('mirror_outflow')
    other = im.features([inflow, T('o', '2025-01-10', -21000, 'TRANSFER OUT', acct='c1:sav')])
    same_acct = im.features([inflow, T('o', '2025-01-10', -21000, 'CARD', acct='c1:chk')])
    late = im.features([inflow, T('o', '2025-01-10', -21000, 'TRANSFER OUT', acct='c1:sav', avail='2025-01-12')])
    assert other[im.rkey(inflow)][col] == 1.0
    assert same_acct[im.rkey(inflow)][col] == 0.0 and late[im.rkey(inflow)][col] == 0.0


def test_pending_rows_are_neither_targets_nor_history():
    rows = biweekly(3) + [T('pend', '2025-02-20', 150000, 'ACME PAYROLL', status='pending')]
    f = im.features(rows)
    assert im.rkey(rows[-1]) not in f
    later = T('late', '2025-03-01', 150000, 'ACME PAYROLL')
    g = im.features(rows + [later])
    assert dict(zip(im.FEATURES, g[im.rkey(later)]))['prior_same'] == 3


def test_each_revision_gets_features_as_of_its_own_date():
    rows = biweekly(4)
    rev = rows[1]._replace(revision=1, amount_cents=170000, available_on='2025-03-01')
    f = im.features(rows + [rev])
    assert im.rkey(rows[1]) in f and im.rkey(rev) in f
    r = dict(zip(im.FEATURES, f[im.rkey(rev)]))
    assert r['prior_same'] == 1                      # only p0 is posted on or before its posting date
    # The earlier revision is unaffected by the later one.
    assert same(f[im.rkey(rows[1])], im.features(rows)[im.rkey(rows[1])])


def test_rule_candidate_is_the_unchanged_identify_rule():
    descs = ['PAYROLL Atlas Health', 'Direct Dep Atlas Health', 'PAYOUT WALLET', 'ACH CREDIT RideNow',
             'REFUND PAYROLL ATLAS', 'PAYOUT RideNow']
    p = im.Rule().proba(descs, None, [100] * len(descs))
    expect = [float(forecast.identify(im._Row(d, 100)) is not None) for d in descs]
    assert p.tolist() == expect == [1.0, 1.0, 1.0, 0.0, 0.0, 1.0]


def test_threshold_maximizes_dollar_f1_on_development_rows():
    p = [0.9, 0.6, 0.4, 0.2]
    y = [1, 0, 1, 0]
    cents = [100, 1, 1000, 1]
    # Every threshold in (0.20, 0.40] is optimal; the one nearest 0.5 is kept.
    assert im.select_threshold(p, y, cents) == pytest.approx(0.40)


def test_threshold_ties_on_a_flat_optimum_go_to_the_middle_not_the_edge():
    assert im.select_threshold([0.99, 0.98, 0.01, 0.02], [1, 1, 0, 0], [5, 5, 5, 5]) == pytest.approx(0.5)


def test_clusters_are_namespaced_by_consumer_and_use_visible_descriptions():
    rows = [T('a', '2025-01-01', 100, 'ACME PAY 123', cons='c1'), T('b', '2025-01-01', 100, 'ACME PAY 456', cons='c2'),
            T('c', '2025-01-01', 100, 'PAYROLL ACME', cons='c1')]
    assert im.clusters(rows, [1, 1, 0], 'text') == ['c1|acme pay #', 'c2|acme pay #', None]
    assert im.clusters(rows, [0, 0, 1], 'rule') == [None, None, 'c1|ACME']


def _toy():
    rows, labels = [], []
    for person in range(12):
        r, l = devcorpus.generator_rows(person, 'stress')
        rows += r
        labels += l
    gold = {(a.source_id, a.account_id, a.transaction_id): a.label for a in labels}
    f = im.features(rows)
    keep = [t for t in rows if im.rkey(t) in f]
    groups = [int(t.consumer_id.rsplit('-', 1)[1]) for t in keep]
    y = np.array([im.earned_label(gold[im.key(t)]) for t in keep])
    return keep, [f[im.rkey(t)] for t in keep], y, groups


@pytest.mark.parametrize('name', ['text', 'behavior', 'hybrid', 'hybrid_stacked'])
def test_learned_candidates_fit_and_are_deterministic(name):
    rows, X, y, groups = _toy()
    descs, amounts = [t.description for t in rows], [t.amount_cents for t in rows]
    a, _ = im.fit_timed(name, descs, X, y, groups, amounts)
    b, _ = im.fit_timed(name, descs, X, y, groups, amounts)
    pa, pb = a.proba(descs, X, amounts), b.proba(descs, X, amounts)
    assert np.array_equal(pa, pb) and ((pa >= 0) & (pa <= 1)).all()
    assert ((pa >= 0.5) == y).mean() > 0.8 and a.size() > 0 and a.importance()


def test_hybrid_is_the_fixed_mean_of_text_and_behavior():
    rows, X, y, groups = _toy()
    descs, amounts = [t.description for t in rows], [t.amount_cents for t in rows]
    h = im.Hybrid().fit(descs, X, y, groups, amounts)
    t, b = im.Text().fit(descs, X, y), im.Behavior().fit(descs, X, y)
    assert np.allclose(h.proba(descs, X, amounts), (t.proba(descs) + b.proba(descs, X, amounts)) / 2)


def test_stacked_hybrid_cross_fits_text_by_consumer():
    rows, X, y, groups = _toy()
    descs, amounts = [t.description for t in rows], [t.amount_cents for t in rows]
    h = im.Stacked().fit(descs, X, y, groups, amounts)
    assert h.model.n_features_in_ == len(im.FEATURES) + 2 and h.columns[-1] == 'text_probability'
    folds = im.consumer_folds(groups)
    assert all(len({f for f, g in zip(folds, groups) if g == p}) == 1 for p in set(groups))
