"""Annotation schemas (Development): retrospective gold labels and as-of labels.

Retrospective labels describe what a deposit turned out to be, judged with the
whole history, including the future. They are the gold standard for scoring.

As-of labels describe what could be known at a cutoff, using only revisions
visible by then (the same rule as forecast.snapshot). A first paycheck from a
new employer can be payroll in hindsight and ambiguous as of its arrival. As-of
labels cite their evidence, and every cited row must be visible at the cutoff.

Gold labels are stored apart from transactions and never enter a candidate's inputs.
"""
from collections import Counter
from typing import NamedTuple, Optional, Tuple
from income_stream_forecaster.classification import taxonomy

EVIDENCE = ('description','description+recurrence','external','generator_truth','fixture_design')
CONFIDENCE = ('high','medium','low')
INCOME_GROUPS = ('earned','non_earned_income')


class Retrospective(NamedTuple):
    source_id: str
    account_id: str
    transaction_id: str
    label: str
    channel: Optional[str]
    ambiguity_reason: Optional[str]
    payer_id: Optional[str]
    stream_id: Optional[str]
    annotator: str
    evidence: str
    confidence: str
    notes: str = ''


class AsOf(NamedTuple):
    source_id: str
    account_id: str
    transaction_id: str
    cutoff: str
    label: str
    channel: Optional[str]
    ambiguity_reason: Optional[str]
    payer_id: Optional[str]
    annotator: str
    evidence_ids: Tuple[str, ...]
    confidence: str
    notes: str = ''


def _key(x):
    return x.source_id,x.account_id,x.transaction_id


def final_view(rows):
    """Latest revision of every transaction."""
    out = {}
    for t in sorted(rows,key=lambda t:(t.available_on,t.revision)):
        out[_key(t)] = t
    return out


def as_of_view(rows, cutoff):
    """Posted revisions visible on the cutoff date, as forecast.snapshot sees them."""
    latest = {}
    for t in sorted(rows,key=lambda t:(t.available_on,t.revision)):
        if t.available_on <= cutoff:
            latest[_key(t)] = t
    return sorted((t for t in latest.values() if t.status=='posted'),key=lambda t:(t.posted_on,t.transaction_id))


def _common(a, row):
    errors = [f'{a.transaction_id}: {e}' for e in taxonomy.validate(a.label,a.channel,a.ambiguity_reason)]
    if a.confidence not in CONFIDENCE:
        errors.append(f'{a.transaction_id}: unknown confidence {a.confidence}')
    if row is not None and row.amount_cents <= 0:
        errors.append(f'{a.transaction_id}: only inflows are labelled')
    is_income = a.label in taxonomy.LABELS and taxonomy.LABELS[a.label].group in INCOME_GROUPS
    if is_income and not a.payer_id:
        errors.append(f'{a.transaction_id}: income labels need payer_id')
    return errors


def validate_retrospective(labels, rows):
    final, errors, seen = final_view(rows), [], set()
    for a in labels:
        row = final.get(_key(a))
        if row is None:
            errors.append(f'{a.transaction_id}: no such transaction')
            continue
        errors += _common(a,row)
        if a.stream_id and not a.payer_id:
            errors.append(f'{a.transaction_id}: stream_id needs payer_id')
        if a.evidence not in EVIDENCE:
            errors.append(f'{a.transaction_id}: unknown evidence {a.evidence}')
        if (_key(a),a.annotator) in seen:
            errors.append(f'{a.transaction_id}: duplicate label by {a.annotator}')
        seen.add((_key(a),a.annotator))
    return errors


def validate_as_of(labels, rows):
    errors, views, seen = [], {}, set()
    for a in labels:
        if a.cutoff not in views:
            views[a.cutoff] = {_key(t):t for t in as_of_view(rows,a.cutoff)}
        visible = views[a.cutoff]
        row = visible.get(_key(a))
        if row is None:
            errors.append(f'{a.transaction_id}: not visible at cutoff {a.cutoff}')
            continue
        errors += _common(a,row)
        for e in a.evidence_ids:
            if (a.source_id,a.account_id,e) not in visible:
                errors.append(f'{a.transaction_id}: evidence {e} is not visible at cutoff {a.cutoff}')
        if (_key(a),a.cutoff,a.annotator) in seen:
            errors.append(f'{a.transaction_id}: duplicate label by {a.annotator} at {a.cutoff}')
        seen.add((_key(a),a.cutoff,a.annotator))
    return errors


def cohen_kappa(a, b):
    keys = sorted(set(a)&set(b))
    if not keys:
        return None
    observed = sum(a[k]==b[k] for k in keys)/len(keys)
    pa, pb = Counter(a[k] for k in keys), Counter(b[k] for k in keys)
    expected = sum(pa[c]*pb[c] for c in pa)/len(keys)**2
    return 1.0 if expected == 1 else (observed-expected)/(1-expected)


def adjudicate(first, second, adjudicator):
    """Agreed labels stand. Disagreements take the adjudicator's label."""
    final, disputed = {}, []
    for k in sorted(set(first)|set(second)):
        if first.get(k) == second.get(k):
            final[k] = first[k]
        elif k in adjudicator:
            final[k] = adjudicator[k]
            disputed.append(k)
        else:
            raise ValueError(f'disagreement on {k} has no adjudication')
    return final, disputed
