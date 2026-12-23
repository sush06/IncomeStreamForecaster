import numpy as np
from income_stream_forecaster.data import Event
from income_stream_forecaster.evaluation.evaluate import extraction, scores, bootstrap, calibrate, windows

def test_grouping():
    rows=[Event('a',str(i),i,i,100,'PAYROLL A') for i in range(3)]
    result=extraction(rows,{('a','0'):'x',('a','1'):'y'})
    assert result.tolist()==[2,3,2,200,300,200,0,1,0]

def test_score():
    result=scores(np.array([1,1,2]), np.array([0.,100.,0.]),np.array([20.,80.,0.]),(-10.,10.))
    assert result['zero_total']==1
    assert result['median_wape']==.4
    assert result['coverage']==1/3
    assert result['interval_score']==250/3

def test_calibration():
    assert np.allclose(calibrate([10,20],[20,10]),[-8,8])

def test_cluster():
    assert np.allclose(bootstrap([1,1,2],[-10,-10,-10]),[-10,-10])

def test_future():
    from income_stream_forecaster.data import generate
    c,start,gaps,events,labels=generate(0,'standard')
    a=windows((c,0,[],events,labels),[276])[0]
    b=windows((c,0,[],[r for r in events if r.available<=276],labels),[276])[0]
    assert a['pred']==b['pred']
    assert windows((c,0,[],[],{}),[276])[0]['actual']==0

def test_target_gap_does_not_suppress_prediction():
    a=windows(('gig',0,[105],[],{}),[100])[0]
    assert a['pred']==(0,0,0,0,0) and 'actual' not in a

def test_revised_actual():
    row=Event('a','x',110,110,100,'PAYROLL A')
    revised=row._replace(available=145,amount=500)
    assert windows(('gig',0,[],[row,row,revised],{('a','x'):'A'}),[100])[0]['actual']==5

def test_group_counts():
    from income_stream_forecaster.experiments.run import collect
    _,counts=collect('test','standard',range(8000,8010))
    assert np.array_equal(counts['all'],sum(counts[c] for c in ('salary','gig','mixed')))

def test_replay_distinct_same_day_deposits(tmp_path,monkeypatch):
    from income_stream_forecaster.experiments import run
    monkeypatch.setattr(run,'OUT',tmp_path)
    run.replay(np.array([-10,10]))
    text=(tmp_path/'replay.md').read_text(encoding='utf8')
    assert text.count('Day 173 ')==2
