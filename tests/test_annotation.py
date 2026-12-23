import pytest
from income_stream_forecaster.classification.schema import Txn
from income_stream_forecaster.classification.annotation import (Retrospective, AsOf, validate_retrospective, validate_as_of, cohen_kappa,
                        adjudicate, as_of_view)


def txn(tid, day, amount=100000, revision=0, available=None, status='posted'):
    d = f'2026-01-{day:02d}'
    return Txn('src','c1','a1',tid,revision,available or d,d if status=='posted' else None,d,amount,'USD','PAYROLL ACME',status)


ROWS = [txn('t1',5),txn('t2',19),txn('t3',20,amount=-4000),txn('t4',25,available='2026-01-27')]


def retro(tid='t1', **kw):
    base = dict(source_id='src',account_id='a1',transaction_id=tid,label='payroll',channel='ach',
                ambiguity_reason=None,payer_id='acme',stream_id='acme-1',annotator='ann1',
                evidence='description+recurrence',confidence='high')
    base.update(kw)
    return Retrospective(**base)


def asof(tid='t2', cutoff='2026-01-20', **kw):
    base = dict(source_id='src',account_id='a1',transaction_id=tid,cutoff=cutoff,label='payroll',channel='ach',
                ambiguity_reason=None,payer_id='acme',annotator='ann1',evidence_ids=('t1',),confidence='medium')
    base.update(kw)
    return AsOf(**base)


def test_retrospective_valid():
    assert validate_retrospective([retro(),retro('t2')],ROWS) == []


@pytest.mark.parametrize('change,error', [
    (dict(label='salary'),'t1: unknown label: salary'),
    (dict(transaction_id='t9'),'t9: no such transaction'),
    (dict(transaction_id='t3'),'t3: only inflows are labelled'),
    (dict(payer_id=None,stream_id=None),'t1: income labels need payer_id'),
    (dict(stream_id='x',payer_id=None,label='refund_return'),'t1: stream_id needs payer_id'),
    (dict(evidence='vibes'),'t1: unknown evidence vibes'),
    (dict(confidence='sure'),'t1: unknown confidence sure'),
    (dict(label='ambiguous'),'t1: ambiguous label needs an ambiguity_reason'),
])
def test_retrospective_errors(change, error):
    assert validate_retrospective([retro(**change)],ROWS) == [error]


def test_one_label_per_annotator_per_transaction():
    assert validate_retrospective([retro(),retro()],ROWS) == ['t1: duplicate label by ann1']


def test_non_income_labels_do_not_need_a_payer():
    assert validate_retrospective([retro(label='refund_return',payer_id=None,stream_id=None)],ROWS) == []


def test_as_of_valid_and_may_disagree_with_hindsight():
    # On its own arrival day the first paycheck is not yet identifiable as payroll.
    early = asof('t1',cutoff='2026-01-05',label='ambiguous',ambiguity_reason='insufficient_history',payer_id=None,evidence_ids=())
    assert validate_as_of([asof(),early],ROWS) == []


def test_as_of_cannot_label_a_transaction_not_yet_visible():
    # t4 posts on the 25th but is visible only on the 27th.
    assert validate_as_of([asof('t4',cutoff='2026-01-26')],ROWS) == ['t4: not visible at cutoff 2026-01-26']
    assert validate_as_of([asof('t4',cutoff='2026-01-27')],ROWS) == []


def test_as_of_evidence_must_be_visible_at_cutoff():
    assert validate_as_of([asof(evidence_ids=('t1','t4'))],ROWS) == ['t2: evidence t4 is not visible at cutoff 2026-01-20']


def test_as_of_uses_the_revision_visible_at_cutoff():
    rows = [txn('t1',5),txn('t1',5,revision=1,amount=-100000,available='2026-01-30')]
    assert validate_as_of([asof('t1',evidence_ids=())],rows) == []          # still an inflow on the 20th
    assert validate_as_of([asof('t1',cutoff='2026-01-31',evidence_ids=())],rows) == ['t1: only inflows are labelled']


def test_as_of_view_matches_baseline_visibility():
    view = as_of_view(ROWS,'2026-01-26')
    assert [t.transaction_id for t in view] == ['t1','t2','t3']


def test_cohen_kappa():
    a = {1:'payroll',2:'payroll',3:'refund_return',4:'refund_return'}
    assert cohen_kappa(a,a) == 1.0
    b = {1:'payroll',2:'refund_return',3:'refund_return',4:'payroll'}
    assert cohen_kappa(a,b) == pytest.approx(0.0)
    assert cohen_kappa(a,{1:'payroll'}) == 1.0     # only shared keys count


def test_adjudication_uses_the_adjudicator_only_on_disagreement():
    a = {1:'payroll',2:'payroll'}
    b = {1:'payroll',2:'gig_payout'}
    final, disputed = adjudicate(a,b,{2:'freelance_payment',1:'refund_return'})
    assert final == {1:'payroll',2:'freelance_payment'} and disputed == [2]
    with pytest.raises(ValueError):
        adjudicate(a,b,{})
