"""Request pipeline. Pure functions over a validated request.

Model code is reused by import only: forecast.identify / forecast.explain (rule),
leakage.template (template grouping, as income_models.stream_key) and forecast.predict
(rate90). Nothing is trained or fitted.
"""
import hashlib
import re
from collections import Counter, defaultdict
from datetime import timedelta
from typing import NamedTuple

from income_stream_forecaster import forecast
from income_stream_forecaster import leakage
from income_stream_forecaster.data import Event

CAP_DAYS, MIN_DAYS, WINDOW_DAYS = 90, 30, 30
ANCHOR = 400   # request-local day ordinal for the cutoff when calling forecast.predict
EXPLANATIONS = ('matched income prefix', 'no recognized income prefix', 'refund', 'transfer', 'reversal',
                'loan proceeds', 'wallet cash-out', 'business account', 'empty description')
_EXCLUDED = re.compile(r'excluded: (.+) \(description contains [A-Z]+\)')
INTERVAL = {'status': 'pending_calibration', 'nominal_coverage': 0.80, 'lower_cents': None, 'upper_cents': None,
            'note': 'Intervals are withheld until a versioned method passes calibration review.'}


class ApiError(Exception):
    def __init__(self, status, code, details=(), extra=None):
        super().__init__(code)
        self.status, self.code, self.details, self.extra = status, code, list(details), extra or {}


class _Row(NamedTuple):
    description: str
    amount: int


def _vocabulary(text):
    """Map forecast.explain() text to the closed list. Never returns payer or description text."""
    if text.startswith('counted as '):
        return 'matched income prefix'
    if text == 'excluded: no recognized income prefix':
        return 'no recognized income prefix'
    m = _EXCLUDED.fullmatch(text)
    if m and m.group(1) in EXPLANATIONS:
        return m.group(1)
    raise RuntimeError('unmapped explanation')


def rule_classify(rows):
    """rule-identify@1: (decision, abstain_reason, explanation) per positive consumer deposit."""
    out = []
    for r in rows:
        if not r.description.upper().strip():
            out.append(('abstain', 'unsupported_description', 'empty description'))
            continue
        row = _Row(r.description, r.amount)
        out.append(('earned' if forecast.identify(row) else 'not_earned', None, _vocabulary(forecast.explain(row))))
    return out


def rate90(basis_rows, cutoff, observed_days):
    """rate90@1: forecast.predict's adjusted-90 value with horizon = observed_days.

    Days are numbered relative to the cutoff (cutoff = ANCHOR) so arbitrary calendar
    dates work; only the adjusted-90 output is used, and it depends on day order alone.
    """
    base = cutoff.toordinal()-ANCHOR
    pairs = sorted(((Event(r.account, r.ref, r.posted.toordinal()-base, r.available.toordinal()-base,
                           r.amount, r.description), 'earned' if r.decision == 'earned' else None)
                    for r in basis_rows), key=lambda p: (p[0].day, p[0].account, p[0].uid))
    return forecast.predict(pairs, ANCHOR, observed_days)[1]


CLASSIFIERS = {'rule-identify': rule_classify}
GROUPER_KEYS = {'template': leakage.template}
FORECASTERS = {'rate90': rate90}
GROUPING_BASIS = {'template': 'description_template'}


class Dep:
    __slots__ = ('account', 'ref', 'revision', 'posted', 'available', 'amount', 'description', 'consumer',
                 'decision', 'reason', 'explanation')

    def __init__(self, t, amount, consumer):
        self.account, self.ref, self.revision = t.account_ref, t.transaction_ref, t.revision
        self.posted, self.available, self.amount = t.posted_on, t.available_on, amount
        self.description, self.consumer = t.description, consumer
        self.decision = self.reason = self.explanation = None


def cross_validate(req):
    """Checks pydantic can't express. Returns [(json_pointer, code)]."""
    errors, seen_accounts = [], set()
    for i, a in enumerate(req.consumer.accounts):
        if a.account_ref in seen_accounts:
            errors.append((f'/consumer/accounts/{i}/account_ref', 'duplicate_account'))
        seen_accounts.add(a.account_ref)
        for j, g in enumerate(a.gaps):
            if g.to < g.from_:
                errors.append((f'/consumer/accounts/{i}/gaps/{j}/to', 'invalid_date'))
    seen = set()
    for i, t in enumerate(req.transactions):
        if t.account_ref not in seen_accounts:
            errors.append((f'/transactions/{i}/account_ref', 'unknown_account'))
        k = (t.account_ref, t.transaction_ref, t.revision)
        if k in seen:
            errors.append((f'/transactions/{i}/revision', 'duplicate_revision'))
        seen.add(k)
        if t.status == 'posted' and (t.posted_on is None or t.posted_on > t.available_on):
            errors.append((f'/transactions/{i}/posted_on', 'inconsistent_dates'))
    return errors


def _in_history(account, day):
    return day >= account.observed_from and not any(g.from_ <= day <= g.to for g in account.gaps)


def basis_range(cutoff, consumer_accounts):
    """Continuous-history basis: (start, observed_days)."""
    if any(g.from_ <= cutoff <= g.to for a in consumer_accounts for g in a.gaps):
        return cutoff+timedelta(days=1), 0
    start = max([cutoff-timedelta(days=CAP_DAYS-1)] + [a.observed_from for a in consumer_accounts]
                + [g.to+timedelta(days=1) for a in consumer_accounts for g in a.gaps if g.to <= cutoff])
    return start, max(0, (cutoff-start).days+1)


def stream_id(grouper_id, consumer_ref, key):
    return 's-'+hashlib.sha256('\x1f'.join((grouper_id, consumer_ref, key)).encode('utf-8')).hexdigest()[:12]


def run(req, models, stage, entries, meta):
    """models: role -> entry used. stage: 'classify' | 'group' | 'forecast'. Returns (body, log)."""
    cutoff = req.cutoff
    sign = 1 if req.sign_convention == 'inflow_positive' else -1
    accounts = {}
    for a in req.consumer.accounts:
        accounts.setdefault(a.account_ref, a)
    consumer_accounts = sorted((a for a in accounts.values() if a.population == 'consumer'),
                               key=lambda a: a.account_ref)

    # As-of view (§5): greatest visible (available_on, revision) per transaction.
    excluded = Counter({k: 0 for k in ('available_after_cutoff', 'pending_at_cutoff', 'removed_at_cutoff',
                                       'superseded_revisions', 'outside_observed_history')})
    latest = {}
    for t in req.transactions:
        if t.available_on > cutoff:
            excluded['available_after_cutoff'] += 1
            continue
        k = (t.account_ref, t.transaction_ref)
        if k in latest:
            excluded['superseded_revisions'] += 1
            if (t.available_on, t.revision) > (latest[k].available_on, latest[k].revision):
                latest[k] = t
        else:
            latest[k] = t
    visible = []
    for t in latest.values():
        if t.status != 'posted':
            excluded['pending_at_cutoff' if t.status == 'pending' else 'removed_at_cutoff'] += 1
        elif not _in_history(accounts[t.account_ref], t.posted_on):
            excluded['outside_observed_history'] += 1
        else:
            visible.append(t)
    deposits = sorted((Dep(t, sign*t.amount_cents, accounts[t.account_ref].population == 'consumer')
                       for t in visible if sign*t.amount_cents > 0),
                      key=lambda d: (d.posted, d.account, d.ref))

    # Classification (§9). Business deposits abstain and are never passed to a model.
    consumer_deps = [d for d in deposits if d.consumer]
    for d, (decision, reason, why) in zip(consumer_deps, CLASSIFIERS[models['classifier']['kind']](consumer_deps)):
        d.decision, d.reason, d.explanation = decision, reason, why
    for d in deposits:
        if not d.consumer:
            d.decision, d.reason, d.explanation = 'abstain', 'business_population', 'business account'
    explain = req.options.include_explanations
    body = {'request_id': req.request_id, 'status': 'ok', 'sign_convention': 'inflow_positive',
            'models': {role: models[role]['id'] for role in ('classifier', 'grouper', 'forecaster') if role in models},
            'visibility': {'cutoff': cutoff.isoformat(), 'transactions_received': len(req.transactions),
                           'visible_posted': len(visible), 'excluded': dict(excluded)},
            'deposits': [{'account_ref': d.account, 'transaction_ref': d.ref, 'revision': d.revision,
                          'posted_on': d.posted.isoformat(), 'decision': d.decision, 'abstain_reason': d.reason,
                          'p_earned': None, 'label': None, 'explanation': d.explanation if explain else None}
                         for d in deposits]}
    body['models'].update(taxonomy_version=meta['taxonomy_version'], contract_version=meta['contract_version'])
    warnings = set()
    for m in models.values():
        if m.get('status') != 'champion':
            warnings.update(m.get('warnings', ()))
    tally = Counter(d.decision for d in deposits)
    log = {'counts': {'accounts': len(req.consumer.accounts), 'transactions': len(req.transactions),
                      'visible_posted': len(visible), 'deposits': len(deposits), 'earned': tally['earned'],
                      'not_earned': tally['not_earned'], 'abstain': tally['abstain']}}

    if stage != 'classify':
        g = models['grouper']
        key_of = GROUPER_KEYS[g['kind']]
        groups = defaultdict(list)
        for d in consumer_deps:
            if d.decision == 'earned':
                groups[stream_id(g['id'], req.consumer.consumer_ref, key_of(d.description))].append(d)
        body['streams'] = [{'stream_id': sid, 'deposit_count': len(ds), 'earned_cents_observed': sum(x.amount for x in ds),
                            'first_seen': ds[0].posted.isoformat(), 'last_seen': ds[-1].posted.isoformat(),
                            'members': [{'account_ref': x.account, 'transaction_ref': x.ref} for x in ds],
                            'grouping_basis': GROUPING_BASIS[g['kind']]} for sid, ds in sorted(groups.items())]
        body['ungrouped_earned'] = []
        log['counts']['streams'] = len(groups)
        member_stream = {id(x): sid for sid, ds in groups.items() for x in ds}

    if stage == 'forecast':
        f = models['forecaster']
        if consumer_accounts:
            start, days = basis_range(cutoff, consumer_accounts)
        else:
            start, days = None, 0
        basis = [d for d in consumer_deps if start is not None and start <= d.posted <= cutoff]
        earned = sum(d.amount for d in basis if d.decision == 'earned')
        eligible = sum(d.amount for d in basis)
        abstained = [d for d in basis if d.decision == 'abstain']
        held = sum(d.amount for d in abstained)
        reason = ('no_consumer_accounts' if not consumer_accounts else
                  'insufficient_history' if days < MIN_DAYS or (days < CAP_DAYS and not req.options.allow_short_history)
                  else 'no_resolved_inflows' if eligible and held == eligible else None)
        point = None if reason else FORECASTERS[f['kind']](basis, cutoff, days)
        if held:
            warnings.add('abstained_inflows')
        if point is not None and days < CAP_DAYS:
            warnings.add('short_history')
        if point == 0:
            warnings.add('no_earned_income_detected')
        body['forecast'] = {
            'status': 'abstain' if reason else 'ok', 'abstain_reason': reason,
            'window': {'from_exclusive': cutoff.isoformat(),
                       'to_inclusive': (cutoff+timedelta(days=WINDOW_DAYS)).isoformat(), 'days': WINDOW_DAYS},
            'method': f['id'], 'point_cents': point,
            'basis': {'from': start.isoformat() if start else None, 'to': cutoff.isoformat(), 'observed_days': days,
                      'earned_cents_in_observed_days': earned,
                      'streams_counted': len({member_stream[id(d)] for d in basis if d.decision == 'earned'})},
            'by_stream': None,
            'abstention': {'deposits': len(abstained), 'inflow_cents': held, 'eligible_inflow_cents': eligible,
                           'share_of_inflow_dollars': round(held/eligible, 4) if eligible else None},
            'interval': dict(INTERVAL)}
        log['forecast_status'] = body['forecast']['status']
        log['abstain_reason'] = reason

    body['warnings'] = sorted(warnings)
    log['models'] = {role: m['id'] for role, m in models.items()}
    return body, log
