"""Normalized transaction schema, data provenance and validation (Development).

Sign convention: amount_cents > 0 is money into the account, matching Baseline
(Plaid's raw API uses the opposite sign; importers convert). Each row is one
revision of a transaction. available_on is the first date the revision could
be seen, so as-of views can be rebuilt exactly as in forecast.snapshot.
"""
import json
import re
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import NamedTuple, Optional
from income_stream_forecaster.data import Event

STATUSES = ('posted','pending','removed')
NATURES = ('synthetic','real','real_consented')
ROLES = ('development','reserved_evaluation')
POPULATIONS = ('consumer','business')


class Txn(NamedTuple):
    source_id: str
    consumer_id: str
    account_id: str
    transaction_id: str
    revision: int
    available_on: str
    posted_on: Optional[str]
    transacted_on: Optional[str]
    amount_cents: int
    currency: str
    description: str
    status: str
    account_type: str = 'depository'
    account_subtype: str = 'checking'
    bank_code: Optional[str] = None      # the bank's own type code, e.g. FPI or BGC


class Source(NamedTuple):
    source_id: str
    name: str
    url: str
    licence: str
    nature: str
    role: str
    retrieved_on: str
    sha256: str
    transform: str
    notes: str = ''
    population: str = 'consumer'     # business accounts are kept out of the primary consumer population


def _iso(value):
    try:
        return date.fromisoformat(value) if isinstance(value,str) and len(value)==10 else None
    except ValueError:
        return None


def load_sources(path):
    return {s['source_id']:Source(**s) for s in json.loads(Path(path).read_text(encoding='utf8'))}


def validate_sources(sources):
    errors = []
    for s in sources:
        if s.nature not in NATURES:
            errors.append(f'{s.source_id}: nature must be one of {", ".join(NATURES)}')
        if s.role not in ROLES:
            errors.append(f'{s.source_id}: role must be one of {", ".join(ROLES)}')
        if s.population not in POPULATIONS:
            errors.append(f'{s.source_id}: population must be one of {", ".join(POPULATIONS)}')
        if not re.fullmatch(r'[0-9a-f]{64}',s.sha256 or ''):
            errors.append(f'{s.source_id}: sha256 must be 64 hex characters')
        if not _iso(s.retrieved_on):
            errors.append(f'{s.source_id}: retrieved_on is not an ISO date')
    return errors


def _row_errors(t, sources):
    e = []
    for field in ('consumer_id','account_id','transaction_id'):
        if not getattr(t,field):
            e.append(f'{field} is required')
    if t.source_id not in sources:
        e.append(f'unknown source {t.source_id}')
    if not isinstance(t.revision,int) or isinstance(t.revision,bool) or t.revision < 0:
        e.append('revision must be a non-negative integer')
    if not isinstance(t.amount_cents,int) or isinstance(t.amount_cents,bool) or t.amount_cents == 0:
        e.append('amount_cents must be a non-zero integer')
    if not re.fullmatch(r'[A-Z]{3}',t.currency or ''):
        e.append('currency must be a 3-letter ISO code')
    if t.status not in STATUSES:
        e.append(f'unknown status {t.status}')
    if not isinstance(t.description,str):
        e.append('description must be text')
    available = _iso(t.available_on)
    if available is None:
        e.append('available_on is not an ISO date')
    for field in ('posted_on','transacted_on'):
        value = getattr(t,field)
        if value is not None and _iso(value) is None:
            e.append(f'{field} is not an ISO date')
    if t.status == 'posted' and t.posted_on is None:
        e.append('posted rows need posted_on')
    posted = _iso(t.posted_on) if t.posted_on else None
    if available and posted and available < posted:
        e.append('available_on is before posted_on')
    return [f'{t.transaction_id}: {x}' for x in e]


def validate_transactions(rows, sources):
    errors, seen, owner, revisions = [], set(), defaultdict(set), defaultdict(list)
    for t in rows:
        errors += _row_errors(t,sources)
        key = (t.source_id,t.account_id,t.transaction_id,t.revision)
        if key in seen:
            errors.append(f'{t.transaction_id}: duplicate (source, account, transaction, revision)')
        seen.add(key)
        owner[t.source_id,t.account_id].add(t.consumer_id)
        revisions[t.source_id,t.account_id,t.transaction_id].append(t)
    for (source,account),consumers in owner.items():
        if len(consumers) > 1:
            errors.append(f'account {account} belongs to more than one consumer')
    for versions in revisions.values():
        versions = sorted(versions,key=lambda t:t.revision if isinstance(t.revision,int) else 0)
        for a,b in zip(versions,versions[1:]):
            if _iso(a.available_on) and _iso(b.available_on) and _iso(b.available_on) < _iso(a.available_on):
                errors.append(f'{b.transaction_id}: revision {b.revision} is available before revision {a.revision}')
    return errors


def check_roles(rows, sources):
    """A development corpus may only contain development sources."""
    return [f'{t.transaction_id}: source {t.source_id} is reserved for evaluation'
            for t in rows if t.source_id in sources and sources[t.source_id].role != 'development']


def to_events(rows, epoch):
    """Convert to Baseline Events (day numbers since epoch) for the forecasting harness."""
    base = date.fromisoformat(epoch)
    day = lambda s:(date.fromisoformat(s)-base).days
    return [Event(f'{t.source_id}:{t.account_id}',t.transaction_id,day(t.posted_on or t.transacted_on or t.available_on),
                  day(t.available_on),t.amount_cents,t.description,t.status,t.currency) for t in rows]
