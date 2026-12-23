"""Baseline corrections must not move any number the original benchmark produced."""
import csv
from pathlib import Path
import numpy as np
import pytest
from income_stream_forecaster.data import CUTS, Event, generate
from income_stream_forecaster.evaluation.evaluate import windows
from income_stream_forecaster.forecast import explain, identify

BASELINE = Path(__file__).parents[1]/'baseline'/'original'/'results'
KEPT = ['last30','rate90','stream','oracle_stream']


def baseline_rows(suite, people):
    with (BASELINE/f'{suite}.csv').open(newline='') as f:
        return [r for r in csv.DictReader(f) if int(r['person']) in people]


def value(text):
    return float(text) if text else None


def test_original_predictions_unchanged():
    people = range(8000,8040)
    for suite in ('standard','stress'):
        old = baseline_rows(suite, people)
        new = [w for p in people for w in windows(generate(p,suite),CUTS['test'])]
        assert len(old) == len(new)
        for o,n in zip(old,new):
            assert value(o['actual']) == n.get('actual')
            if 'pred' not in n:
                assert all(value(o[m]) is None for m in KEPT)
                continue
            last30,rate90,stream,_,oracle_stream = n['pred']
            assert [value(o[m]) for m in KEPT] == [last30,rate90,stream,oracle_stream]


def test_oracle_rate90_uses_true_labels():
    labelled = [Event('a',str(d),d,d,10000,'PAYROLL ATLAS') for d in (60,74,88)]
    hidden = Event('a','h',80,80,30000,'ACH ATLS HLT 0')
    labels = {(r.account,r.uid):'Atlas' for r in labelled+[hidden]}
    w = windows(('salary',0,[],labelled+[hidden],labels),[90])[0]
    # Inferred rate90 misses the ACH deposit; true-label rate90 counts it.
    assert w['pred'][1] == 100.0 and w['pred'][3] == 200.0


def test_standard_true_labels_match_inferred():
    for p in range(8000,8020):
        for w in windows(generate(p,'standard'),CUTS['test']):
            if 'pred' in w:
                assert w['pred'][1] == w['pred'][3] and w['pred'][2] == w['pred'][4]


def test_decision_rule_preserved():
    from income_stream_forecaster.experiments.run import decide
    assert decide([45.9,73.7],'rate90') == 'rate90'
    assert decide([-41.2,-14.3],'rate90') == 'stream'
    assert decide([-41.2,0.0],'rate90') == 'rate90'


def test_explanations_agree_with_classifier():
    for p in range(8000,8010):
        for r in generate(p,'stress')[3]:
            reason = explain(r)
            assert reason.startswith('counted as') == bool(identify(r))
    row = Event('a','x',1,1,100,'')
    assert explain(row._replace(description='Transfer from savings')).startswith('excluded: transfer')
    assert explain(row._replace(description='VENMO CASHOUT')).startswith('excluded: wallet cash-out')
    assert explain(row._replace(description='DIRECT DEP REVERSAL')).startswith('excluded: reversal')
    assert explain(row._replace(description='ACH CREDIT RIDENOW')).startswith('excluded: no recognized')
    assert explain(row._replace(amount=-100,description='CARD PURCHASE')) == 'excluded: outflow'


def test_replay_reasons_are_specific(tmp_path,monkeypatch):
    from income_stream_forecaster.experiments import run
    monkeypatch.setattr(run,'OUT',tmp_path)
    run.replay(np.array([-10,10]))
    text = (tmp_path/'replay.md').read_text(encoding='utf8')
    assert 'own transfer' not in text
    assert 'Transfer from savings · $3,900.00 · excluded: transfer' in text


@pytest.mark.xfail(strict=True, reason='Known Baseline defect, deferred to Forecasting: calendar '
                   'anchors ignore month wrap, so a 1st-of-month payday moved back to Friday '
                   'the 30th/31st does not count as a hit.')
def test_weekend_shifted_monthly_payroll_is_scheduled():
    from income_stream_forecaster.data import DATES
    from income_stream_forecaster.forecast import schedule
    days = [d-max(0,dt.weekday()-4) for d,dt in enumerate(DATES[1:],1) if dt.day==1]
    cut = 300
    assert schedule([d for d in days if cut-180<d<=cut],cut) == sum(cut<d<=cut+30 for d in days)
