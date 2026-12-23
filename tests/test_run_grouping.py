from income_stream_forecaster.data import Event
from income_stream_forecaster.experiments.run_grouping import assign, compare, score_groups
import pytest


def test_missing_and_invisible():
    e = Event('a','t',99,101,500,'pay')
    assert assign([e],100,90,{}) == []
    with pytest.raises(KeyError):
        assign([e],101,90,{})
    assert assign([e],101,90,{'a:t':True}) == [e]


def test_local_clusters():
    groups = [(1,'salary','one',100),(1,'gig','two',200),
              (2,'gig','one',500),(2,'gig','one',600)]
    s = score_groups(groups)
    assert s['merge_rate']==0 and s['pair_f1']==1 and s['bcubed_f1']==1
    s = score_groups(groups+[(1,'salary','two',100)])
    assert s['merge_rate']>0 and s['split_rate']>0


def test_difference():
    rows = [dict(person=1,actual=100,exact=200,hybrid=110)]
    result = compare(rows,'hybrid','exact')
    assert result['delta']==-90 and result['ci']==[-90,-90]
