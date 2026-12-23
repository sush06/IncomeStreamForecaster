import pytest
from income_stream_forecaster.data import CONFIG, generate


def test_seed_override_changes_histories_and_always_restores():
    from income_stream_forecaster.experiments.run_confirm import with_seeds
    before = dict(CONFIG)
    original = generate(8000,'standard')
    with with_seeds(1,2):
        assert CONFIG['seed']==1 and CONFIG['stress_seed']==2
        assert generate(8000,'standard') != original
    assert CONFIG == before and generate(8000,'standard') == original
    with pytest.raises(RuntimeError):
        with with_seeds(1,2):
            raise RuntimeError
    assert CONFIG == before


def test_protocol_must_match_its_frozen_hash(tmp_path):
    from income_stream_forecaster.experiments.run_confirm import verify_document
    doc = tmp_path/'p.md'
    doc.write_text('frozen',encoding='utf8')
    import hashlib
    digest = hashlib.sha256(b'frozen').hexdigest()
    verify_document(doc,digest)
    doc.write_text('edited',encoding='utf8')
    with pytest.raises(SystemExit):
        verify_document(doc,digest)


def test_outcome_rules():
    from income_stream_forecaster.experiments.run_confirm import outcome
    assert outcome([-5,-1],[-1,24],25) == dict(success=True,gig_non_inferior=True,adopt=True,conclusion='confirmed')
    assert outcome([-5,1],[-1,0],25)['conclusion'] == 'inconclusive'
    assert outcome([1,5],[-1,0],25)['conclusion'] == 'candidate worse'
    r = outcome([-5,-1],[0,26],25)
    assert r['success'] and not r['gig_non_inferior'] and not r['adopt']
    assert r['conclusion'] == 'primary met, gig non-inferiority failed'
