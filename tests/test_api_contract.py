"""Local contract tests (docs/api-contract.md). Synthetic fixtures only."""
import copy
import hashlib
import itertools
import json
import logging
import os
import random
import re
import tempfile
from datetime import date, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import income_stream_forecaster.api.service as service
from income_stream_forecaster.api import create_app
from income_stream_forecaster.api.adapters import plaid_transactions_amount_to_cents
from income_stream_forecaster.data import CUTS, EPOCH, coverage, generate
from income_stream_forecaster.forecast import identify, predict, snapshot

from income_stream_forecaster.api.registry import PROJECT_ROOT as ROOT
REGISTRY = ROOT/'api'/'registry.json'
SNAPSHOT = ROOT/'api'/'openapi.snapshot.json'
CANARY = 'ZQXCANARY7731'
CUT = date(2025, 3, 14)
PAY = 241250
CLASSIFY, GROUP, FORECAST = '/v1/deposits/classify', '/v1/streams/group', '/v1/forecasts/earned-income-30d'
VOCAB = {'matched income prefix', 'no recognized income prefix', 'refund', 'transfer', 'reversal',
         'loan proceeds', 'wallet cash-out', 'business account', 'empty description'}


# ---- synthetic fixtures ----

def iso(k, base=CUT):
    return (base+timedelta(days=k)).isoformat()


def account(ref='chk-1', start=-119, population='consumer', gaps=(), subtype='checking'):
    return {'account_ref': ref, 'account_type': 'depository', 'account_subtype': subtype,
            'population': population, 'observed_from': iso(start),
            'gaps': [{'from': iso(a), 'to': iso(b)} for a, b in gaps]}


def tx(ref, k, amount, desc, acct='chk-1', rev=0, status='posted', avail=None):
    avail = k if avail is None else avail
    return {'account_ref': acct, 'transaction_ref': ref, 'revision': rev, 'available_on': iso(avail),
            'posted_on': iso(k) if status == 'posted' else None, 'transacted_on': None,
            'amount_cents': amount, 'description': desc, 'status': status}


def body(accounts, txs, **options):
    req = {'cutoff': CUT.isoformat(), 'sign_convention': 'inflow_positive', 'currency': 'USD',
           'consumer': {'consumer_ref': 'syn-c-0001', 'accounts': accounts}, 'transactions': txs}
    if options:
        req['options'] = options
    return req


def payroll(start=-112, acct='chk-1', prefix='p'):
    return [tx(f'{prefix}-{i}', k, PAY, 'PAYROLL BLUEFIN LOGISTICS', acct) for i, k in enumerate(range(start, 1, 14))]


def salaried(**options):
    txs = payroll() + [
        tx('x-1', -10, 50000, 'TRANSFER FROM SAV-1'),
        tx('x-2', -10, -50000, 'TRANSFER TO CHK-1', 'sav-1'),
        tx('c-1', -9, -4200, 'CARD PURCHASE'),
        tx('g-1', -11, 18640, 'GIGRIDE PAYOUT 0303'),
        tx('f-1', 7, 99999, 'SYNTHETIC FUTURE ROW'),
        tx('n-1', -1, PAY, 'PAYROLL BLUEFIN LOGISTICS', status='pending'),
    ]
    return body([account(), account('sav-1', subtype='savings')], txs, **options)


def earned_in(req, lo=-89):
    """Visible posted PAYROLL inflows dated in [cut+lo, cut]."""
    return sum(t['amount_cents'] for t in req['transactions'] if t['status'] == 'posted'
               and t['description'].startswith('PAYROLL') and t['amount_cents'] > 0
               and iso(lo) <= t['posted_on'] <= CUT.isoformat() and t['available_on'] <= CUT.isoformat())


def short(**options):
    return body([account(start=-20)], payroll(start=-14), **options)


def no_income():
    txs = []
    for i, k in enumerate(range(-115, 1, 9)):
        txs += [tx(f'x-{i}', k, 30000, 'TRANSFER FROM SAV-1'), tx(f'r-{i}', k, 1599, 'REFUND STORE 22'),
                tx(f'y-{i}', k, -30000, 'TRANSFER TO CHK-1', 'sav-1')]
    return body([account(), account('sav-1', subtype='savings')], txs)


def business():
    return body([account('biz-1', population='business')],
                [tx(f'b-{i}', k, 77000, 'PAYROLL CLIENT CO', 'biz-1') for i, k in enumerate(range(-80, 1, 10))])


def worked_example(gap=True, **options):
    """docs/api-contract.md."""
    def row(acct, ref, day, amount, desc, status='posted', avail=None):
        return {'account_ref': acct, 'transaction_ref': ref, 'revision': 0, 'available_on': avail or day,
                'posted_on': day if status == 'posted' else None,
                'transacted_on': day if status == 'pending' else None,
                'amount_cents': amount, 'description': desc, 'status': status}
    return {
        'request_id': 'syn-req-000123', 'cutoff': '2025-03-14', 'sign_convention': 'inflow_positive',
        'currency': 'USD',
        'models': {'classifier': 'rule-identify@1', 'grouper': 'template@1', 'forecaster': 'rate90@1'},
        'consumer': {'consumer_ref': 'syn-c-0001', 'accounts': [
            {'account_ref': 'chk-1', 'account_type': 'depository', 'account_subtype': 'checking',
             'population': 'consumer', 'observed_from': '2024-09-01', 'gaps': []},
            {'account_ref': 'sav-1', 'account_type': 'depository', 'account_subtype': 'savings',
             'population': 'consumer', 'observed_from': '2024-09-01',
             'gaps': [{'from': '2024-12-20', 'to': '2025-01-03'}] if gap else []}]},
        'transactions': [
            row('chk-1', 't-001', '2025-02-14', 241250, 'PAYROLL BLUEFIN LOGISTICS'),
            row('chk-1', 't-002', '2025-02-28', 241250, 'PAYROLL BLUEFIN LOGISTICS'),
            row('chk-1', 't-003', '2025-03-03', 18640, 'GIGRIDE PAYOUT 0303'),
            row('chk-1', 't-004', '2025-03-05', 50000, 'TRANSFER FROM SAV-1'),
            row('sav-1', 't-005', '2025-03-05', -50000, 'TRANSFER TO CHK-1'),
            row('chk-1', 't-006', '2025-03-13', 241250, 'PAYROLL BLUEFIN LOGISTICS', status='pending'),
            row('chk-1', 't-007', '2025-03-21', 99999, 'SYNTHETIC FUTURE ROW')],
        'options': {'include_explanations': True, 'allow_short_history': False, **options}}


FIXTURES = {'salaried': salaried, 'short': short, 'no_income': no_income, 'business': business,
            'worked': worked_example}


# ---- helpers ----

@pytest.fixture(scope='module')
def client():
    return TestClient(create_app(), raise_server_exceptions=False)


def make_client(**kw):
    return TestClient(create_app(**kw), raise_server_exceptions=False)


def post(client, req, path=FORECAST):
    return client.post(path, json=req)


def strip(resp):
    out = resp.json()
    out.pop('trace_id', None)
    return out


def fc(client, req):
    r = post(client, req)
    assert r.status_code == 200, r.text
    return r.json()['forecast']


def codes(resp):
    return [d['code'] for d in resp.json()['error'].get('details', [])]


def ref_row(req, ref):
    return next(t for t in req['transactions'] if t['transaction_ref'] == ref)


def server_log(caplog):
    """Log text written by the service (the test client's own httpx loggers are excluded)."""
    return '\n'.join(r.getMessage()+(r.exc_text or '') for r in caplog.records
                     if not r.name.startswith(('httpx', 'httpcore')))


def stable(resp):
    """Fields that must not depend on future rows."""
    out = strip(resp)
    vis = out['visibility']
    vis.pop('transactions_received')
    vis['excluded'].pop('available_after_cutoff')
    return out


def registry_copy(tmp_path, edit):
    reg = json.loads(REGISTRY.read_text(encoding='utf-8'))
    edit(reg)
    path = tmp_path/'registry.json'
    path.write_text(json.dumps(reg), encoding='utf-8')
    return path


# ---- signs and amounts ----

def test_sign_convention_required(client):
    req = salaried()
    del req['sign_convention']
    r = post(client, req)
    assert r.status_code == 422
    assert r.json()['error']['code'] == 'validation_failed'
    assert codes(r) == ['missing_field']
    assert r.json()['error']['details'][0]['path'] == '/sign_convention'


def test_plaid_sign_equivalent(client):
    plain = salaried()
    plaid = copy.deepcopy(plain)
    plaid['sign_convention'] = 'plaid_transactions_outflow_positive'
    for t in plaid['transactions']:
        t['amount_cents'] = -t['amount_cents']
    for path in (CLASSIFY, GROUP, FORECAST):
        a, b = post(client, plain, path), post(client, plaid, path)
        assert a.status_code == b.status_code == 200
        assert strip(a) == strip(b)
    assert strip(b)['sign_convention'] == 'inflow_positive'


def test_old_plaid_name_rejected(client):
    req = salaried()
    req['sign_convention'] = 'plaid_outflow_positive'
    r = post(client, req)
    assert r.status_code == 422 and codes(r) == ['invalid_sign_convention']


@pytest.mark.parametrize('value', [2412.5, '241250', 241250.0])
def test_float_amount_rejected(client, value):
    req = salaried()
    req['transactions'][3]['amount_cents'] = value
    r = post(client, req)
    assert r.status_code == 422
    assert r.json()['error']['details'] == [{'path': '/transactions/3/amount_cents', 'code': 'invalid_amount'}]


@pytest.mark.parametrize('value', [True, False])
def test_bool_amount_rejected(client, value):
    req = salaried()
    req['transactions'][0]['amount_cents'] = value
    r = post(client, req)
    assert r.status_code == 422 and codes(r) == ['invalid_amount']


def test_zero_amount_rejected(client):
    req = salaried()
    req['transactions'][2]['amount_cents'] = 0
    r = post(client, req)
    assert r.status_code == 422 and codes(r) == ['zero_amount']


def test_huge_amount_rejected(client):
    req = salaried()
    req['transactions'][2]['amount_cents'] = 10**13+1
    assert codes(post(client, req)) == ['invalid_amount']


def test_outflows_not_classified(client):
    req = salaried()
    negative = {(t['account_ref'], t['transaction_ref']) for t in req['transactions'] if t['amount_cents'] < 0}
    deposits = post(client, req, CLASSIFY).json()['deposits']
    assert deposits and not negative & {(d['account_ref'], d['transaction_ref']) for d in deposits}


def test_plaid_adapter_converts_dollars_to_cents():
    assert plaid_transactions_amount_to_cents(-2500.00) == -250000
    assert plaid_transactions_amount_to_cents(12.34) == 1234
    assert plaid_transactions_amount_to_cents('0.1') == 10
    for bad in (True, 0.001, 'x', None):
        with pytest.raises(ValueError):
            plaid_transactions_amount_to_cents(bad)


# ---- cutoffs and visibility ----

def test_cutoff_required(client):
    req = salaried()
    del req['cutoff']
    r = post(client, req)
    assert r.status_code == 422 and codes(r) == ['missing_field']


@pytest.mark.parametrize('value', ['2025-3-14', '2025-02-30', 20250314, '2025-03-14T00:00:00'])
def test_invalid_date_rejected(client, value):
    req = salaried()
    req['cutoff'] = value
    r = post(client, req)
    assert r.status_code == 422 and codes(r) == ['invalid_date']


def test_future_rows_ignored(client):
    base = salaried(include_explanations=True)
    ref = post(client, base)
    assert ref.status_code == 200
    for seed in range(50):
        rng = random.Random(seed)
        req = copy.deepcopy(base)
        txs = req['transactions']
        future = [t for t in txs if t['available_on'] > CUT.isoformat()]
        if future and rng.random() < .5:
            txs.remove(rng.choice(future))
        for t in [t for t in txs if t['available_on'] > CUT.isoformat()]:
            t['amount_cents'] = rng.choice([1, -1])*rng.randint(1, 10**7)
            t['description'] = rng.choice(['PAYROLL NEW CO', 'TRANSFER', CANARY])
        for i in range(rng.randint(0, 6)):
            avail = rng.randint(1, 60)
            posted = avail-rng.randint(0, 120)
            kind = rng.random()
            if kind < .4:   # a later revision of a visible row
                target = rng.choice([t for t in base['transactions'] if t['available_on'] <= CUT.isoformat()])
                new = dict(target, revision=10+i, available_on=iso(avail), status=rng.choice(['posted', 'removed']),
                           amount_cents=rng.randint(1, 10**6))
                new['posted_on'] = min(target['posted_on'] or iso(posted), iso(avail)) if new['status'] == 'posted' else None
                txs.append(new)
            else:
                txs.append(tx(f'new-{seed}-{i}', posted, rng.choice([1, -1])*rng.randint(1, 10**7),
                              rng.choice(['PAYROLL BLUEFIN LOGISTICS', 'PAYOUT RIDE', 'CARD']),
                              rng.choice(['chk-1', 'sav-1']), avail=avail))
        rng.shuffle(txs)
        out = post(client, req)
        assert out.status_code == 200, out.text
        assert stable(out) == stable(ref), seed


def test_later_revision_invisible(client):
    req = salaried()
    point = fc(client, req)['point_cents']
    late = dict(ref_row(req, 'p-7'), revision=1, amount_cents=999999, available_on=iso(3))
    req['transactions'].append(late)
    assert fc(client, req)['point_cents'] == point
    late['available_on'] = iso(0)
    assert fc(client, req)['point_cents'] != point


def test_pending_excluded(client):
    req = salaried()
    deposits = post(client, req, CLASSIFY).json()['deposits']
    assert 'n-1' not in {d['transaction_ref'] for d in deposits}
    without = copy.deepcopy(req)
    without['transactions'] = [t for t in without['transactions'] if t['transaction_ref'] != 'n-1']
    assert fc(client, req)['point_cents'] == fc(client, without)['point_cents']


def test_removed_dropped(client):
    req = salaried()
    target = ref_row(req, 'p-7')
    req['transactions'].append(dict(target, revision=1, status='removed', posted_on=None, available_on=iso(-1)))
    r = post(client, req)
    assert target['transaction_ref'] not in {d['transaction_ref'] for d in r.json()['deposits']}
    assert r.json()['visibility']['excluded']['removed_at_cutoff'] == 1
    assert r.json()['forecast']['basis']['earned_cents_in_observed_days'] == earned_in(salaried())-PAY


def test_window_excludes_cutoff_day(client):
    req = body([account()], payroll(start=-84)+[tx('same-day', 0, 111111, 'PAYROLL OTHER CO')])
    f = fc(client, req)
    assert f['window'] == {'from_exclusive': '2025-03-14', 'to_inclusive': '2025-04-13', 'days': 30}
    assert f['basis']['to'] == '2025-03-14'
    assert f['basis']['earned_cents_in_observed_days'] == earned_in(req) == PAY*7+111111


def test_visibility_counts(client):
    txs = [tx('a', -10, PAY, 'PAYROLL BLUEFIN LOGISTICS'),
           tx('b', -9, 5000, 'TRANSFER IN'),
           tx('b', -9, 6000, 'TRANSFER IN', rev=1, avail=-8),         # supersedes b@0
           tx('c', -5, 7000, 'REFUND X'),
           tx('c', -5, 7000, 'REFUND X', rev=1, status='removed', avail=-4),
           tx('d', -2, PAY, 'PAYROLL BLUEFIN LOGISTICS', status='pending'),
           tx('e', 3, PAY, 'PAYROLL BLUEFIN LOGISTICS'),
           tx('o', -200, PAY, 'PAYROLL BLUEFIN LOGISTICS'),             # before observed_from
           tx('z', -6, -900, 'CARD')]
    r = post(client, body([account()], txs), CLASSIFY)
    vis = r.json()['visibility']
    assert vis['cutoff'] == '2025-03-14'
    assert vis['transactions_received'] == 9
    assert vis['excluded'] == {'available_after_cutoff': 1, 'pending_at_cutoff': 1, 'removed_at_cutoff': 1,
                               'superseded_revisions': 2, 'outside_observed_history': 1}
    assert vis['visible_posted'] == 3
    assert vis['transactions_received'] == vis['visible_posted']+sum(vis['excluded'].values())
    assert [(d['transaction_ref'], d['revision']) for d in r.json()['deposits']] == [('a', 0), ('b', 1)]


# ---- revisions ----

def test_shuffled_same_day_revisions(client):
    revs = [tx('s', -20, (r+1)*100000, 'PAYROLL BLUEFIN LOGISTICS', rev=r, avail=-19) for r in range(3)]
    outs = []
    for perm in itertools.permutations(revs):
        r = post(client, body([account()], list(perm)))
        deps = r.json()['deposits']
        assert [(d['transaction_ref'], d['revision']) for d in deps] == [('s', 2)]
        assert r.json()['forecast']['basis']['earned_cents_in_observed_days'] == 300000
        outs.append(strip(r))
    assert all(o == outs[0] for o in outs)


def test_removal_then_late_correction(client):
    rows = [tx('m', -30, PAY, 'PAYROLL BLUEFIN LOGISTICS'),
            tx('m', -30, PAY, 'PAYROLL BLUEFIN LOGISTICS', rev=1, status='removed', avail=-29),
            tx('m', -30, PAY+5, 'PAYROLL BLUEFIN LOGISTICS', rev=2, avail=2)]
    r = post(client, body([account()], rows))
    assert r.json()['deposits'] == []
    rows[2]['available_on'] = iso(0)
    r = post(client, body([account()], rows))
    assert [(d['transaction_ref'], d['revision']) for d in r.json()['deposits']] == [('m', 2)]
    assert r.json()['forecast']['basis']['earned_cents_in_observed_days'] == PAY+5


def test_posted_after_available_rejected(client):
    req = body([account()], [tx('a', -10, PAY, 'PAYROLL X', avail=-11)])
    r = post(client, req)
    assert r.status_code == 422
    assert r.json()['error']['details'] == [{'path': '/transactions/0/posted_on', 'code': 'inconsistent_dates'}]
    req['transactions'][0].update(available_on=iso(-10), posted_on=None)
    assert codes(post(client, req)) == ['inconsistent_dates']


def test_repeated_ref_with_distinct_revisions_valid(client):
    rows = [tx('a', -10, PAY, 'PAYROLL X'), tx('a', -10, PAY, 'PAYROLL X', rev=1, avail=-9),
            tx('a', -10, PAY, 'PAYROLL X', acct='sav-1')]
    r = post(client, body([account(), account('sav-1')], rows))
    assert r.status_code == 200


@pytest.mark.parametrize('mutate,code,path', [
    (lambda q: q['transactions'].append(dict(q['transactions'][0])), 'duplicate_revision', '/transactions/1/revision'),
    (lambda q: q['transactions'][0].update(account_ref='nope'), 'unknown_account', '/transactions/0/account_ref'),
    (lambda q: q['consumer']['accounts'].append(dict(q['consumer']['accounts'][0])), 'duplicate_account',
     '/consumer/accounts/1/account_ref'),
    (lambda q: q['consumer']['accounts'][0]['gaps'].append({'from': iso(-3), 'to': iso(-5)}), 'invalid_date',
     '/consumer/accounts/0/gaps/0/to'),
    (lambda q: q.update(currency='EUR'), 'unsupported_currency', '/currency'),
    (lambda q: q['transactions'][0].update(status='settled'), 'invalid_status', '/transactions/0/status'),
    (lambda q: q['consumer']['accounts'][0].update(population='sole_trader'), 'invalid_population',
     '/consumer/accounts/0/population'),
    (lambda q: q.update(extra=1), 'unknown_field', '/extra'),
    (lambda q: q['transactions'][0].update(description=''), 'invalid_value', '/transactions/0/description'),
    (lambda q: q.update(request_id='bad id!'), 'invalid_value', '/request_id'),
    (lambda q: q.update(options={'allow_short_history': 1}), 'invalid_value', '/options/allow_short_history'),
])
def test_validation_codes(client, mutate, code, path):
    req = body([account()], [tx('a', -10, PAY, 'PAYROLL X')])
    mutate(req)
    r = post(client, req)
    assert r.status_code == 422, r.text
    assert r.json()['error']['details'] == [{'path': path, 'code': code}]


def test_validation_all_or_nothing(client):
    # Field checks are reported together; cross-field checks run once field checks pass (§10).
    req = salaried()
    req['transactions'][0]['amount_cents'] = 1.5
    req['transactions'][1]['status'] = 'settled'
    r = post(client, req)
    assert r.status_code == 422
    assert set(r.json()) == {'trace_id', 'error'}
    assert r.json()['error']['message'] == '2 fields failed validation.'
    req = salaried()
    req['transactions'][0]['account_ref'] = 'nope'
    req['transactions'][1]['posted_on'] = iso(5)
    r = post(client, req)
    assert codes(r) == ['unknown_account', 'inconsistent_dates']
    assert 'deposits' not in r.text


# ---- missing history and abstention ----

def test_observed_from_required(client):
    req = salaried()
    del req['consumer']['accounts'][1]['observed_from']
    r = post(client, req)
    assert r.status_code == 422
    assert r.json()['error']['details'] == [{'path': '/consumer/accounts/1/observed_from', 'code': 'missing_field'}]


def test_short_history_abstains(client):
    f = fc(client, short())
    assert f['status'] == 'abstain' and f['abstain_reason'] == 'insufficient_history'
    assert f['point_cents'] is None and f['basis']['observed_days'] == 21


def test_short_history_allowed_with_warning(client):
    r = post(client, short(allow_short_history=True))
    f = r.json()['forecast']
    # 21 days is below the 30-day minimum even with the opt-in.
    assert f['status'] == 'abstain' and f['abstain_reason'] == 'insufficient_history'
    req = body([account(start=-44)], payroll(start=-42), allow_short_history=True)
    r = post(client, req)
    f = r.json()['forecast']
    assert f['status'] == 'ok' and 'short_history' in r.json()['warnings']
    assert f['point_cents'] == round(earned_in(req, -44)*30/45)


@pytest.mark.parametrize('days,default,opt_in', [
    (0, 'abstain', 'abstain'), (29, 'abstain', 'abstain'), (30, 'abstain', 'ok'),
    (89, 'abstain', 'ok'), (90, 'ok', 'ok'), (200, 'ok', 'ok')])
def test_history_lengths(client, days, default, opt_in):
    start = 1-days
    rows = payroll(start=-200)
    for allow, expected in ((False, default), (True, opt_in)):
        req = body([account(start=start)], rows, allow_short_history=allow)
        r = post(client, req)
        f = r.json()['forecast']
        assert f['basis']['observed_days'] == min(days, 90)
        assert f['status'] == expected
        if expected == 'ok':
            n = min(days, 90)
            assert f['point_cents'] == round(earned_in(req, 1-n)*30/n)
            assert ('short_history' in r.json()['warnings']) == (n < 90)
        else:
            assert f['abstain_reason'] == 'insufficient_history' and f['point_cents'] is None


def test_mixed_account_start_dates(client):
    req = body([account(start=-119), account('sav-1', start=-49, subtype='savings')], payroll(),
               allow_short_history=True)
    f = fc(client, req)
    assert f['basis'] == {'from': iso(-49), 'to': iso(0), 'observed_days': 50,
                          'earned_cents_in_observed_days': earned_in(req, -49), 'streams_counted': 1}
    assert f['point_cents'] == round(earned_in(req, -49)*30/50)


def test_gap_worked_example(client):
    f = fc(client, worked_example())
    assert f['basis']['from'] == '2025-01-04' and f['basis']['observed_days'] == 70
    assert f['status'] == 'abstain' and f['abstain_reason'] == 'insufficient_history'
    r = post(client, worked_example(allow_short_history=True))
    assert r.json()['forecast']['point_cents'] == 206786 == round(482500*30/70)
    assert 'short_history' in r.json()['warnings']
    f = fc(client, worked_example(gap=False))
    assert f['status'] == 'ok' and f['point_cents'] == 160833
    assert f['basis'] == {'from': '2024-12-15', 'to': '2025-03-14', 'observed_days': 90,
                          'earned_cents_in_observed_days': 482500, 'streams_counted': 1}
    assert f['abstention'] == {'deposits': 0, 'inflow_cents': 0, 'eligible_inflow_cents': 551140,
                               'share_of_inflow_dollars': 0.0}


def test_examples_match_contract(client):
    folder = ROOT/'examples'/'api'
    gap = json.loads((folder/'short-history-gap.json').read_text(encoding='utf-8'))
    full = json.loads((folder/'forecast-90d.json').read_text(encoding='utf-8'))
    assert gap == worked_example() and full == worked_example(gap=False)
    assert fc(client, full)['point_cents'] == 160833
    for path in folder.glob('*.json'):
        assert client.post(FORECAST, content=path.read_bytes(),
                           headers={'content-type': 'application/json'}).status_code == 200, path.name


def test_gap_containing_cutoff(client):
    req = body([account(), account('sav-1', gaps=[(-5, 5)])], payroll(), allow_short_history=True)
    f = fc(client, req)
    assert f['basis']['observed_days'] == 0 and f['abstain_reason'] == 'insufficient_history'
    req['consumer']['accounts'][1]['gaps'] = [{'from': iso(-5), 'to': iso(0)}]
    assert fc(client, req)['basis']['observed_days'] == 0


def test_future_gap_ignored(client):
    plain = body([account(), account('sav-1')], payroll())
    gapped = body([account(), account('sav-1', gaps=[(2, 10)])], payroll())
    assert strip(post(client, plain)) == strip(post(client, gapped))


def test_zero_income_is_ok(client):
    r = post(client, no_income())
    f = r.json()['forecast']
    assert f['status'] == 'ok' and f['point_cents'] == 0
    assert 'no_earned_income_detected' in r.json()['warnings']
    assert f['abstention']['share_of_inflow_dollars'] == 0.0 and f['abstention']['eligible_inflow_cents'] > 0
    empty = body([account()], [tx('o', -10, -500, 'CARD')])
    f = fc(client, empty)
    assert f['status'] == 'ok' and f['point_cents'] == 0
    assert f['abstention'] == {'deposits': 0, 'inflow_cents': 0, 'eligible_inflow_cents': 0,
                               'share_of_inflow_dollars': None}


def test_rows_before_observed_from_excluded(client):
    req = body([account(start=-89)], payroll(start=-89)+[tx('old', -95, 900000, 'PAYROLL BLUEFIN LOGISTICS')])
    r = post(client, req)
    assert 'old' not in {d['transaction_ref'] for d in r.json()['deposits']}
    assert r.json()['visibility']['excluded']['outside_observed_history'] == 1
    assert r.json()['forecast']['basis']['earned_cents_in_observed_days'] == earned_in(req)-0


def test_gap_resets_history(client):
    rows = payroll()+[tx('in-gap', -45, 777, 'PAYROLL BLUEFIN LOGISTICS')]
    req = body([account(gaps=[(-50, -40)])], rows, allow_short_history=True)
    r = post(client, req)
    f = r.json()['forecast']
    assert f['basis']['from'] == iso(-39) and f['basis']['observed_days'] == 40
    assert f['basis']['earned_cents_in_observed_days'] == earned_in(req, -39)
    assert f['point_cents'] == round(earned_in(req, -39)*30/40)
    assert r.json()['visibility']['excluded']['outside_observed_history'] == 2   # in-gap and p-5 (day -42)
    refs = {d['transaction_ref'] for d in r.json()['deposits']}
    assert 'in-gap' not in refs and 'p-5' not in refs and 'p-0' in refs     # before the gap: classified, not forecast


def test_business_account_abstains(client):
    r = post(client, business())
    assert r.status_code == 200
    deps = r.json()['deposits']
    assert deps and all(d['decision'] == 'abstain' and d['abstain_reason'] == 'business_population' for d in deps)
    f = r.json()['forecast']
    assert f['status'] == 'abstain' and f['abstain_reason'] == 'no_consumer_accounts' and f['point_cents'] is None
    assert r.json()['streams'] == []


def test_business_account_cannot_change_consumer_forecast(client):
    base = salaried()
    biz = copy.deepcopy(base)
    biz['consumer']['accounts'].append(account('biz-1', start=-10, population='business', gaps=[(-3, 3)]))
    biz['transactions'] += [tx(f'b-{i}', k, 77000, 'PAYROLL CLIENT CO', 'biz-1') for i, k in enumerate(range(-9, 1, 3))]
    a, b = post(client, base), post(client, biz)
    assert a.json()['forecast'] == b.json()['forecast']
    assert a.json()['streams'] == b.json()['streams']
    assert {d['decision'] for d in b.json()['deposits'] if d['account_ref'] == 'biz-1'} == {'abstain'}


def test_abstained_dollars_not_counted(client):
    base = salaried()
    blank = copy.deepcopy(base)
    blank['transactions'].append(tx('blank', -3, 30000, '   '))
    a, b = post(client, base).json(), post(client, blank).json()
    assert a['forecast']['point_cents'] == b['forecast']['point_cents']
    ab = b['forecast']['abstention']
    assert ab['deposits'] == 1 and ab['inflow_cents'] == 30000
    assert ab['eligible_inflow_cents'] == a['forecast']['abstention']['eligible_inflow_cents']+30000
    assert ab['share_of_inflow_dollars'] == round(30000/ab['eligible_inflow_cents'], 4)
    assert 'abstained_inflows' in b['warnings'] and 'abstained_inflows' not in a['warnings']
    dep = [d for d in b['deposits'] if d['transaction_ref'] == 'blank'][0]
    assert dep['decision'] == 'abstain' and dep['abstain_reason'] == 'unsupported_description'
    only = body([account()], [tx('blank', -3, 30000, '  '), tx('o', -2, -10, 'CARD')])
    f = fc(client, only)
    assert f['status'] == 'abstain' and f['abstain_reason'] == 'no_resolved_inflows'


# ---- models ----

def test_default_models_are_champion(client):
    r = post(client, salaried())
    assert r.json()['models'] == {'classifier': 'rule-identify@1', 'grouper': 'template@1', 'forecaster': 'rate90@1',
                                  'taxonomy_version': 'v1', 'contract_version': 'v1'}
    assert set(post(client, salaried(), CLASSIFY).json()['models']) == {'classifier', 'taxonomy_version',
                                                                        'contract_version'}


@pytest.mark.parametrize('profile', ['default', 'research'])
@pytest.mark.parametrize('model', ['behavior-lgbm-2a3@99', 'behavior-lgbm-2a3@1', 'rate90@1'])
def test_unknown_model_409(profile, model):
    c = make_client(profile=profile)
    req = salaried()
    req['models'] = {'classifier': model}
    r = post(c, req)
    assert r.status_code == 409
    err = r.json()['error']
    assert err['code'] == 'model_version_unavailable'
    assert err['details'] == [{'path': '/models/classifier', 'code': 'unknown_model_version'}]
    assert err['registered'] == {'classifier': ['rule-identify@1']}
    assert model not in r.text


def _research_entry(reg):
    reg['models'].append({'id': 'behavior-lgbm-2a3@1', 'role': 'classifier', 'kind': 'behavior-lgbm',
                          'default': False, 'status': 'candidate_unconfirmed', 'profiles': ['research'],
                          'code': [{'path': 'income_models.py', 'module': 'income_models', 'sha256': '0'*64}],
                          'artifact': {'path': 'results/detection/no-such-model.txt', 'sha256': '0'*64},
                          'warnings': ['not_evaluated_on_independent_corpus']})


def test_research_only_model_hidden(tmp_path):
    path = registry_copy(tmp_path, _research_entry)
    req = salaried()
    req['models'] = {'classifier': 'behavior-lgbm-2a3@1'}
    default = make_client(registry_path=path)
    assert 'behavior-lgbm-2a3@1' not in default.get('/v1/models').text
    assert post(default, req).status_code == 409
    research = make_client(registry_path=path, profile='research')
    listed = {m['id']: m for m in research.get('/v1/models').json()['models']}
    assert listed['behavior-lgbm-2a3@1']['availability'] == 'unavailable'
    r = post(research, req)
    assert r.status_code == 503 and r.json()['error']['code'] == 'model_unavailable'
    health = {m['id']: m for m in research.get('/v1/health').json()['models']}
    assert health['behavior-lgbm-2a3@1']['reason'] == 'artifact_missing'
    assert post(research, salaried()).status_code == 200       # the default is unaffected


def test_unknown_profile_refused():
    with pytest.raises(ValueError):
        create_app(profile='production')


def test_candidate_warnings(client):
    assert 'template_may_split_payers' in post(client, salaried(), GROUP).json()['warnings']
    assert 'template_may_split_payers' in post(client, salaried()).json()['warnings']
    assert 'template_may_split_payers' not in post(client, salaried(), CLASSIFY).json()['warnings']


def test_tampered_artifact_unavailable(tmp_path):
    flipped = bytearray((ROOT/'data.py').read_bytes())
    flipped[100] ^= 1

    def tamper(reg):
        for m in reg['models']:
            for f in m['code']:
                if m['id'] == 'rate90@1' and f['path'] == 'data.py':
                    f['sha256'] = hashlib.sha256(bytes(flipped)).hexdigest()
    c = make_client(registry_path=registry_copy(tmp_path, tamper))
    health = c.get('/v1/health').json()
    assert health['status'] == 'degraded'
    by_id = {m['id']: m for m in health['models']}
    assert by_id['rate90@1']['status'] == 'unavailable' and by_id['rate90@1']['reason'] == 'hash_mismatch'
    assert by_id['rule-identify@1']['status'] == 'available'
    for pinned in (None, 'rate90@1'):
        req = salaried()
        if pinned:
            req['models'] = {'forecaster': pinned}
        r = post(c, req)
        assert r.status_code == 503 and r.json()['error']['code'] == 'model_unavailable'
    assert post(c, salaried(), CLASSIFY).status_code == 200
    assert post(c, salaried(), GROUP).status_code == 200


def test_health_and_models(client):
    h = client.get('/v1/health').json()
    assert h['status'] == 'ok' and h['profile'] == 'default'
    assert {m['id'] for m in h['models']} == {'rule-identify@1', 'template@1', 'rate90@1'}
    m = client.get('/v1/models').json()
    assert m['contract_version'] == 'v1' and m['profile'] == 'default'
    reg = json.loads(REGISTRY.read_text(encoding='utf-8'))
    expected = {e['id']: e['code'] for e in reg['models']}
    for entry in m['models']:
        assert [{'path': c['path'], 'sha256': c['sha256']} for c in expected[entry['id']]] == entry['code']
        assert entry['availability'] == 'available'
    rate = [e for e in m['models'] if e['id'] == 'rate90@1'][0]
    assert rate['interval'] == {'status': 'pending_calibration'}
    sha = hashlib.sha256((ROOT/'forecast.py').read_bytes()).hexdigest()
    assert rate['code'][0] == {'path': 'forecast.py', 'sha256': sha}


def _generator_request(person, cut):
    _, start, gaps, events, _ = generate(person, 'standard')
    day = lambda k: date.fromordinal(EPOCH+k).isoformat()
    accounts = [{'account_ref': a, 'account_type': 'depository', 'account_subtype': a, 'population': 'consumer',
                 'observed_from': day(start+1), 'gaps': [{'from': day(g), 'to': day(g)} for g in gaps]}
                for a in ('checking', 'savings')]
    txs = [{'account_ref': e.account, 'transaction_ref': e.uid, 'revision': 0, 'available_on': day(e.available),
            'posted_on': day(e.day), 'transacted_on': None, 'amount_cents': e.amount,
            'description': e.description, 'status': e.status} for e in events]
    req = {'cutoff': day(cut), 'sign_convention': 'inflow_positive', 'currency': 'USD',
           'consumer': {'consumer_ref': f'gen-{person}', 'accounts': accounts}, 'transactions': txs}
    return req, start, gaps, events


def test_rate90_matches_forecast_predict(client):
    checked = 0
    for person in range(40):
        for cut in CUTS['dev']:
            req, start, gaps, events = _generator_request(person, cut)
            days, status = coverage(cut, start, gaps)
            if status != 'ok' or days < 90:
                continue
            expected = predict([(r, identify(r)) for r in snapshot(events, cut, days)], cut, days)[1]
            f = fc(client, req)
            assert f['basis']['observed_days'] == 90
            assert f['point_cents'] == expected, (person, cut)
            checked += 1
    assert checked >= 50


def test_grouping_cannot_change_rate90_total(client, monkeypatch):
    req = salaried()
    req['transactions'].append(tx('dd', -20, 123456, 'Direct Dep Bluefin Logistics'))
    ref = post(client, req).json()
    counter = itertools.count()
    for key in (lambda d: 'all', lambda d: f'row-{next(counter)}'):
        monkeypatch.setitem(service.GROUPER_KEYS, 'template', key)
        out = post(client, req).json()
        assert out['streams'] != ref['streams']
        assert out['forecast']['point_cents'] == ref['forecast']['point_cents']
        assert out['forecast']['basis']['earned_cents_in_observed_days'] == \
            ref['forecast']['basis']['earned_cents_in_observed_days']


# ---- prediction intervals ----

@pytest.mark.parametrize('name', sorted(FIXTURES))
def test_interval_pending(client, name):
    for allow in (False, True):
        req = FIXTURES[name]()
        req.setdefault('options', {})['allow_short_history'] = allow
        f = fc(client, req)
        assert f['interval']['status'] == 'pending_calibration'
        assert f['interval']['lower_cents'] is None and f['interval']['upper_cents'] is None


# ---- errors and privacy ----

def test_validation_error_no_echo(client):
    req = salaried()
    req['transactions'][0].update(description=CANARY, amount_cents=7654321.5)
    req['transactions'][1].update(description=CANARY*30)          # too long
    req['transactions'][2].update(posted_on=CANARY)
    r = post(client, req)
    assert r.status_code == 422
    assert CANARY not in r.text and '7654321' not in r.text and 'input' not in r.text
    assert set(codes(r)) == {'invalid_amount', 'invalid_value', 'invalid_date'}


def test_request_id_canary(client, caplog):
    caplog.set_level(logging.DEBUG)
    ok = salaried()
    ok['request_id'] = CANARY
    r = post(client, ok)
    assert r.status_code == 200 and r.json()['request_id'] == CANARY
    bad = copy.deepcopy(ok)
    bad['transactions'][0]['amount_cents'] = 'x'
    assert CANARY not in post(client, bad).text
    pinned = copy.deepcopy(ok)
    pinned['models'] = {'classifier': 'nope@1'}
    r = post(client, pinned)
    assert r.status_code == 409 and CANARY not in r.text
    bad_id = copy.deepcopy(ok)
    bad_id['request_id'] = CANARY+' !'
    r = post(client, bad_id)
    assert r.status_code == 422 and CANARY not in r.text
    r = client.get(f'/v1/{CANARY}')
    assert r.status_code == 404 and CANARY not in r.text
    assert CANARY not in server_log(caplog)
    assert any(r.name == 'income_api' for r in caplog.records), 'expected request log lines'


def test_internal_error_sanitized(client, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)

    def boom(rows):
        secret = CANARY  # noqa: F841  (in scope of the traceback)
        raise RuntimeError('failed on '+CANARY)
    monkeypatch.setitem(service.CLASSIFIERS, 'rule-identify', boom)
    req = salaried()
    req['request_id'] = 'syn-req-1'
    r = post(client, req)
    assert r.status_code == 500
    assert set(r.json()) == {'trace_id', 'error'} and r.json()['error'] == {'code': 'internal_error'}
    assert CANARY not in r.text and 'syn-req-1' not in r.text
    text = server_log(caplog)
    assert CANARY not in text and 'Traceback' not in text and 'syn-req-1' not in text
    assert 'RuntimeError' in text


def _request_values(req):
    out = set()

    def walk(v):
        if isinstance(v, dict):
            for k, x in v.items():
                if k not in ('sign_convention', 'currency', 'status', 'population', 'account_type', 'models'):
                    walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)
        elif isinstance(v, bool) or v is None:
            pass
        elif isinstance(v, int):
            if abs(v) >= 1000:
                out.add(str(abs(v)))
        elif isinstance(v, str) and v.strip():
            out.add(v)
    walk(req)
    return out


def test_logs_contain_no_request_data(client, caplog):
    caplog.set_level(logging.DEBUG)
    sent = set()
    for name, make in FIXTURES.items():
        req = make()
        req['request_id'] = f'rid-{name}'
        req['transactions'].append(tx('canary', -4, 4321987, CANARY+' PAYROLL ZED',
                                      req['consumer']['accounts'][0]['account_ref']))
        sent |= _request_values(req)
        for path in (CLASSIFY, GROUP, FORECAST):
            assert post(client, req, path).status_code == 200
        bad = copy.deepcopy(req)
        bad['transactions'][0]['amount_cents'] = 12.75
        bad['cutoff'] = CANARY
        assert post(client, bad).status_code == 422
    client.post(FORECAST+f'?q={CANARY}', json=salaried())
    client.get(f'/v1/health?{CANARY}=1')
    client.get(f'/v1/{CANARY}/x')
    client.post(FORECAST, content=b'{"' + CANARY.encode() + b'": ', headers={'content-type': 'application/json'})
    client.post(FORECAST, content=CANARY.encode(), headers={'content-type': 'text/plain'})
    lines = [r.getMessage() for r in caplog.records if r.name == 'income_api']
    assert len(lines) >= 20
    parts = [r.getMessage() for r in caplog.records
             if r.name != 'income_api' and not r.name.startswith(('httpx', 'httpcore'))]
    for line in lines:
        rec = json.loads(line)
        assert rec['endpoint'] in {'health', 'models', 'classify', 'group', 'forecast', 'unknown'}
        assert 'request_id' not in rec and re.fullmatch(r'[0-9a-f]{32}', rec['trace_id'])
        # The random trace id and timestamp can contain any digit run; check the rest.
        parts.append(json.dumps({k: v for k, v in rec.items() if k not in ('ts', 'trace_id')}))
    text = '\n'.join(parts)
    error_codes = {json.loads(line)['error_code'] for line in lines}
    assert {'query_not_allowed', 'not_found', 'malformed_json', 'unsupported_media_type',
            'validation_failed'} <= error_codes
    for value in sent | {CANARY, '/v1', 'q='}:
        assert value not in text, value


def test_no_query_parameters(client):
    r = client.post(FORECAST+'?cutoff=2025-03-14', json=salaried())
    assert r.status_code == 400 and r.json()['error']['code'] == 'query_not_allowed'
    r = client.get('/v1/health?verbose=1')
    assert r.status_code == 400 and r.json()['error']['code'] == 'query_not_allowed'


def _listing():
    seen = {}
    for base in (ROOT,):
        for dirpath, dirs, files in os.walk(base):
            dirs[:] = [d for d in dirs if d not in ('__pycache__', '.pytest_cache', '.git')]
            for f in files:
                p = os.path.join(dirpath, f)
                try:
                    st = os.stat(p)
                    seen[p] = (st.st_size, st.st_mtime_ns)
                except OSError:
                    pass
    return seen


def test_no_disk_writes(client, tmp_path, monkeypatch):
    post(client, salaried())                     # warm imports
    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
    before = _listing()
    assert post(client, salaried()).status_code == 200
    after = _listing()
    assert {p: v for p, v in after.items() if before.get(p) != v} == {}
    assert list(tmp_path.iterdir()) == []


def test_malformed_json(client):
    for content in (b'{not json', b''):
        r = client.post(FORECAST, content=content, headers={'content-type': 'application/json'})
        assert r.status_code == 400 and r.json()['error']['code'] == 'malformed_json'


def test_unsupported_media_type(client):
    r = client.post(FORECAST, content=json.dumps(salaried()).encode(), headers={'content-type': 'text/plain'})
    assert r.status_code == 415 and r.json()['error']['code'] == 'unsupported_media_type'


def test_payload_too_large(client):
    many = body([account()], [tx(f't{i}', -1, 100, 'X') for i in range(20001)])
    r = post(client, many)
    assert r.status_code == 413 and r.json()['error']['code'] == 'payload_too_large'
    accts = body([account(f'a{i}') for i in range(21)], [])
    assert post(client, accts).status_code == 413
    big = b' '*(8*2**20+1)
    r = client.post(FORECAST, content=big, headers={'content-type': 'application/json'})
    assert r.status_code == 413


def test_unknown_path_and_method(client):
    assert client.get('/v1/nothing').json()['error']['code'] == 'not_found'
    r = client.get(FORECAST)
    assert r.status_code == 405 and r.json()['error']['code'] == 'method_not_allowed'


# ---- determinism and shape ----

def test_transaction_order_invariance(client):
    req = salaried(include_explanations=True)
    ref = [strip(post(client, req, p)) for p in (CLASSIFY, GROUP, FORECAST)]
    rng = random.Random(5)
    for _ in range(5):
        shuffled = copy.deepcopy(req)
        rng.shuffle(shuffled['transactions'])
        rng.shuffle(shuffled['consumer']['accounts'])
        assert [strip(post(client, shuffled, p)) for p in (CLASSIFY, GROUP, FORECAST)] == ref


def test_stream_ids_stable(client):
    req = salaried()
    req['transactions'].append(tx('cz', -6, 5000, 'PAYROLL '+CANARY))
    a, b = post(client, req, GROUP).json(), post(client, req, GROUP).json()
    ids = [s['stream_id'] for s in a['streams']]
    assert ids == [s['stream_id'] for s in b['streams']] and len(ids) == 2
    assert all(re.fullmatch(r's-[0-9a-f]{12}', i) for i in ids)
    assert CANARY.lower() not in json.dumps(a['streams']).lower()
    assert all(s['grouping_basis'] == 'description_template' for s in a['streams'])
    other = copy.deepcopy(req)
    other['consumer']['consumer_ref'] = 'syn-c-0002'
    assert not set(ids) & {s['stream_id'] for s in post(client, other, GROUP).json()['streams']}
    stream = [s for s in a['streams'] if s['deposit_count'] > 1][0]
    assert stream['earned_cents_observed'] == PAY*len(payroll())
    assert stream['first_seen'] == iso(-112) and stream['last_seen'] == iso(0)


def test_explanations_closed_vocabulary(client):
    seen = set()
    for make in FIXTURES.values():
        req = make()
        req['transactions'] += [tx('e1', -3, 100, 'VENMO CASHOUT'), tx('e2', -3, 100, 'LOAN DISBURSEMENT'),
                                tx('e3', -3, 100, 'DIRECT DEP REVERSAL'), tx('e4', -3, 100, ' '),
                                tx('e5', -3, 100, 'REFUND PAYROLL ATLAS'), tx('e6', -3, 100, 'PAYOUT '+CANARY)]
        req['transactions'] = [dict(t, account_ref=req['consumer']['accounts'][0]['account_ref'])
                               if t['transaction_ref'].startswith('e') else t for t in req['transactions']]
        req.setdefault('options', {})['include_explanations'] = True
        deps = post(client, req, CLASSIFY).json()['deposits']
        seen |= {d['explanation'] for d in deps}
        req['options']['include_explanations'] = False
        assert all(d['explanation'] is None for d in post(client, req, CLASSIFY).json()['deposits'])
    assert seen <= VOCAB
    assert seen == VOCAB


def test_openapi_snapshot(client):
    schema = client.get('/openapi.json').json()
    assert schema == json.loads(SNAPSHOT.read_text(encoding='utf-8'))
    for path in (CLASSIFY, GROUP, FORECAST):
        op = schema['paths'][path]['post']
        assert op['summary'] and op['description']
        assert op['requestBody']['content']['application/json']['examples']
    assert CANARY not in json.dumps(schema)


def test_third_party_log_filter(caplog):
    from income_stream_forecaster.api import logs
    caplog.set_level(logging.DEBUG)
    logs.configure_third_party()
    logs.set_descriptions(['PAYROLL BLUEFIN LOGISTICS'])
    try:
        logging.getLogger('uvicorn.error').warning('oops BLUEFIN LOG happened')
        logging.getLogger('uvicorn.error').warning('harmless warning')
        logging.getLogger('uvicorn.error').info('info is below WARNING')
    finally:
        logs.clear_descriptions()
    text = server_log(caplog)
    assert 'BLUEFIN' not in text and 'harmless warning' in text and 'info is below' not in text
