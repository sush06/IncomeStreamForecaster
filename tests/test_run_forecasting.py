import numpy as np


def contrast(hi):
    return dict(delta=hi-10, ci=[hi-20, hi])


def table(overall, salaried, gig, variant='decay'):
    return {('standard','true',g,variant):contrast(v) for g,v in
            (('overall',overall),('unflagged_salaried',salaried),('gig_only',gig))}


def test_decision_requires_overall_and_salaried_gain_and_gig_non_inferiority():
    from income_stream_forecaster.experiments.run_forecasting import decide
    assert decide(table(-1,-1,24)) == 'decay'
    assert decide(table(-1,-1,26)) == 'original'     # gig margin is $25
    assert decide(table(1,-1,0)) == 'original'
    assert decide(table(-1,1,0)) == 'original'


def test_decision_prefers_most_complete_passing_variant():
    from income_stream_forecaster.experiments.run_forecasting import decide
    c = {**table(5,5,0,'decay'), **table(-1,-1,0,'tolerant'), **table(-1,-1,0,'calendar')}
    assert decide(c) == 'tolerant'


def test_groups_use_fixed_original_tags():
    from income_stream_forecaster.experiments.run_forecasting import group_masks
    rows = [dict(event_original='clean',event_revised='missed',cohort='salary'),
            dict(event_original='interruption',event_revised='interruption',cohort='mixed'),
            dict(event_original='clean',event_revised='clean',cohort='gig')]
    m = group_masks(rows)
    assert m['overall'].tolist() == [True,True,True]
    assert m['interruption'].tolist() == [False,True,False]
    assert m['unflagged_salaried'].tolist() == [True,False,False]
    assert m['gig_only'].tolist() == [False,False,True]


def test_migration_counts():
    from income_stream_forecaster.experiments.run_forecasting import migration
    assert migration(['clean','clean','missed'],['clean','missed','missed']) == {
        ('clean','clean'):1, ('clean','missed'):1, ('missed','missed'):1}


def test_dev_gate_keeps_steps_only_while_each_improves_on_development():
    from income_stream_forecaster.experiments.run_forecasting import dev_gate
    assert dev_gate(dict(original=860,calendar=798,tolerant=799,decay=812)) == 'calendar'
    assert dev_gate(dict(original=860,calendar=798,tolerant=790,decay=780)) == 'decay'
    assert dev_gate(dict(original=860,calendar=870,tolerant=700,decay=600)) == 'original'


def test_decision_can_be_restricted_to_the_dev_gated_variant():
    from income_stream_forecaster.experiments.run_forecasting import decide
    c = {**table(-1,-1,0,'decay'), **table(-1,-1,0,'calendar')}
    assert decide(c) == 'decay'
    assert decide(c, allowed='calendar') == 'calendar'
    assert decide(table(-1,-1,0,'decay'), allowed='original') == 'original'
