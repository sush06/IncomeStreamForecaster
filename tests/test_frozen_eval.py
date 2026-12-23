import hashlib
import io
import json
import logging
import textwrap
import traceback
import warnings
import pytest
from income_stream_forecaster.classification import annotation
from income_stream_forecaster.classification import devcorpus
from income_stream_forecaster.evaluation import frozen_eval
from income_stream_forecaster import leakage
from income_stream_forecaster.classification import schema

CANARY = 'ZQX CANARY PAYROLL CO'
CUTS = ['2027-02-20', '2027-03-15']


def T(tid, day, cents, desc, rev=0, avail=None, src='ev', cons='e1', status='posted'):
    return schema.Txn(src, cons, f'{cons}:chk', tid, rev, avail or day, day, None, cents, 'USD', desc, status)


def L(t, label, payer=None, src=None):
    pid = f'{t.consumer_id}:{payer}' if payer else None
    return annotation.Retrospective(t.source_id, t.account_id, t.transaction_id, label, 'ach', None, pid,
                                    f'{pid}:main' if pid else None, 'h', 'description', 'high')


def base_rows():
    return [T('t1', '2027-02-01', 250000, CANARY),
            T('t2', '2027-02-15', 250000, CANARY),
            T('t3', '2027-02-16', 4000, 'ZELLE FROM QQ'),
            T('t4', '2027-02-17', -900, 'CARD'),
            T('t5', '2027-02-18', 7000, 'PENDING THING', status='pending'),
            T('t1', '2027-02-01', 260000, CANARY + ' ADJ', rev=1, avail='2027-03-10'),
            T('t6', '2027-03-01', 250000, CANARY),
            T('b1', '2027-02-10', 90000, 'SQ SALES', src='evb', cons='b1')]


def base_labels(rows):
    first = {(t.source_id, t.transaction_id): t for t in rows if t.revision == 0}
    g = lambda s, i: first[(s, i)]
    return [L(g('ev', 't1'), 'payroll', 'zqx'), L(g('ev', 't2'), 'payroll', 'zqx'), L(g('ev', 't3'), 'p2p_personal'),
            L(g('ev', 't5'), 'gig_payout', 'qq'), L(g('ev', 't6'), 'payroll', 'zqx'),
            L(g('evb', 'b1'), 'business_revenue', 'sq')]


def SOURCES():
    mk = lambda sid, pop: schema.Source(sid, sid, 'file:x', 'test', 'synthetic', 'reserved_evaluation', '2026-12-22',
                                        '0' * 64, 't', '', pop)
    return [mk('ev', 'consumer'), mk('evb', 'business')]


def make_corpus(tmp_path, rows=None, labels=None, max_accesses=5, name='frozen'):
    d = tmp_path / name
    d.mkdir()
    rows = rows if rows is not None else base_rows()
    labels = labels if labels is not None else base_labels(rows)
    devcorpus.write_jsonl(d / 'transactions.jsonl', rows)
    devcorpus.write_jsonl(d / 'labels_retrospective.jsonl', labels)
    (d / 'sources.json').write_text(json.dumps([s._asdict() for s in SOURCES()]), encoding='utf8')
    frozen_eval.write_manifest(d, 'fake-e2', max_accesses, salt='s1', side=leakage.keys(rows, labels))
    return d


PERFECT = '''
def predict(rows, cutoff):
    out = {}
    for t in rows:
        if t.amount_cents <= 0:
            continue
        k = (t.source_id, t.account_id, t.transaction_id)
        if 'PAYROLL' in t.description:
            out[k] = {'label': 'payroll', 'cluster': 'A', 'confidence': 0.9, 'p_earned': 0.9}
        elif 'SALES' in t.description:
            out[k] = {'label': 'business_revenue', 'cluster': 'B', 'confidence': 0.9, 'p_earned': 0.9}
        else:
            out[k] = {'label': 'p2p_personal', 'cluster': None, 'confidence': 0.8, 'p_earned': 0.1}
    return out
'''


def write(tmp_path, body, name='cand.py'):
    f = tmp_path / name
    f.write_text(textwrap.dedent(body), encoding='utf8')
    return f


def protocol(tmp_path, files, entry='cand.py:predict', cutoffs=CUTS, corpus_id='fake-e2', window=30):
    p = tmp_path / 'protocol.json'
    p.write_text(json.dumps({'protocol_id': 'p1', 'corpus_id': corpus_id, 'entry_point': entry,
                             'candidate_files': sorted(f.name for f in files),
                             'candidate_sha256': frozen_eval.code_hash(files), 'cutoffs': cutoffs,
                             'target_window_days': window, 'primary_metric': 'earned_dollar_f1'}), encoding='utf8')
    return p, hashlib.sha256(p.read_bytes()).hexdigest()


def dev_side():
    rows = [schema.Txn('dv', 'd1', 'd1:x', 'a', 0, '2026-01-01', '2026-01-01', None, 5, 'USD', 'VENMO CASHOUT', 'posted')]
    return leakage.keys(rows, [])


def run(d, tmp_path, body=PERFECT, files=None, side='default', **kw):
    files = files or [write(tmp_path, body)]
    p, sha = protocol(tmp_path, files, **kw)
    return frozen_eval.evaluate(d, p, sha, files, dev_side() if side == 'default' else side)


def log_text(d):
    f = d / 'access_log.jsonl'
    return f.read_text(encoding='utf8') if f.exists() else ''


def no_canary(*texts):
    return all(CANARY.lower() not in str(t).lower() and 'zqx' not in str(t).lower() for t in texts)


# ---- basic scoring ----

def test_scores_a_registered_candidate_and_returns_aggregates(tmp_path):
    d = make_corpus(tmp_path)
    r = run(d, tmp_path)
    assert r['primary']['earned_dollar']['f1'] == 1.0 and r['primary']['earned']['recall'] == 1.0
    assert r['primary']['grouping']['bcubed']['f1'] == 1.0
    assert r['access'] == 1 and set(r['cutoffs']) == set(CUTS)


def test_output_stdout_and_log_never_show_corpus_text(tmp_path, capsys):
    d = make_corpus(tmp_path)
    body = PERFECT + '\nprint("hello " + "x")\n'
    r = run(d, tmp_path, body.replace("out = {}", "out = {}\n    print([t.description for t in rows])"))
    out = capsys.readouterr()
    assert no_canary(json.dumps(r, default=str), out.out, out.err, log_text(d))


def test_manifest_stores_only_hashed_keys(tmp_path):
    d = make_corpus(tmp_path)
    assert 'zqx' not in (d / 'manifest.json').read_text(encoding='utf8').lower()


def test_corpus_hash_mismatch_is_refused_before_any_access(tmp_path):
    d = make_corpus(tmp_path)
    with open(d / 'labels_retrospective.jsonl', 'a', encoding='utf8') as f:
        f.write('\n')
    with pytest.raises(frozen_eval.Refused, match='hash'):
        run(d, tmp_path)
    assert log_text(d) == ''


def test_protocol_hash_must_match(tmp_path):
    d = make_corpus(tmp_path)
    files = [write(tmp_path, PERFECT)]
    p, sha = protocol(tmp_path, files)
    with pytest.raises(frozen_eval.Refused, match='protocol'):
        frozen_eval.evaluate(d, p, '0' * 64, files, dev_side())


def test_protocol_must_name_this_corpus(tmp_path):
    d = make_corpus(tmp_path)
    with pytest.raises(frozen_eval.Refused, match='corpus'):
        run(d, tmp_path, corpus_id='other')


def test_access_limit_is_enforced_and_every_access_is_logged(tmp_path):
    d = make_corpus(tmp_path, max_accesses=2)
    run(d, tmp_path)
    run(d, tmp_path)
    with pytest.raises(frozen_eval.Refused, match='access'):
        run(d, tmp_path)
    starts = [json.loads(l) for l in log_text(d).splitlines() if json.loads(l)['event'] == 'start']
    assert [e['access'] for e in starts] == [1, 2] and all(e['protocol_sha256'] for e in starts)


# ---- 1. mandatory leakage and isolation checks ----

def test_regression_development_metadata_is_mandatory(tmp_path):
    d = make_corpus(tmp_path)
    with pytest.raises(frozen_eval.Refused, match='development metadata'):
        run(d, tmp_path, side=None)
    assert log_text(d) == ''


def test_incomplete_development_metadata_is_refused(tmp_path):
    d = make_corpus(tmp_path)
    incomplete = {k: v for k, v in dev_side().items() if k != 'templates'}
    with pytest.raises(frozen_eval.Refused, match='development metadata'):
        run(d, tmp_path, side=incomplete)
    with pytest.raises(frozen_eval.Refused, match='development metadata'):
        run(d, tmp_path, side=dict(dev_side(), consumers=set()))


def test_incomplete_evaluation_keys_in_the_manifest_are_refused(tmp_path):
    d = make_corpus(tmp_path)
    m = json.loads((d / 'manifest.json').read_text(encoding='utf8'))
    del m['leakage_side']['families']
    (d / 'manifest.json').write_text(json.dumps(m), encoding='utf8')
    with pytest.raises(frozen_eval.Refused, match='evaluation leakage keys'):
        run(d, tmp_path)


def test_overlapping_development_data_is_refused(tmp_path):
    d = make_corpus(tmp_path)
    rows = [schema.Txn('dv', 'e1', 'e1:x', 'a', 0, '2026-01-01', '2026-01-01', None, 5, 'USD', 'OTHER THING', 'posted')]
    with pytest.raises(frozen_eval.Refused, match='leakage') as e:
        run(d, tmp_path, side=leakage.keys(rows, []))
    assert no_canary(str(e.value)) and log_text(d) == ''


def test_regression_candidate_files_containing_evaluation_text_are_refused(tmp_path):
    d = make_corpus(tmp_path)
    with pytest.raises(frozen_eval.Refused, match='isolation') as e:
        run(d, tmp_path, PERFECT + f'\n# keywords: {CANARY.lower()}\n')
    assert no_canary(str(e.value)) and log_text(d) == ''


def test_clean_run_reports_leakage_and_isolation_counts(tmp_path):
    d = make_corpus(tmp_path)
    r = run(d, tmp_path)
    assert r['leakage']['ok'] and r['leakage']['shared_families'] == 0
    assert r['isolation'] == {'files_scanned': 1, 'files_with_hits': 0, 'strings_found': 0}


# ---- 2. family separation ----

def test_regression_template_family_overlap_is_refused(tmp_path):
    d = make_corpus(tmp_path)
    rows = [schema.Txn('dv', 'd9', 'd9:x', 'a', 0, '2026-01-01', '2026-01-01', None, 5, 'USD', CANARY + '.', 'posted')]
    with pytest.raises(frozen_eval.Refused, match='leakage') as e:
        run(d, tmp_path, side=leakage.keys(rows, []))
    assert '"shared_families": 1' in str(e.value) and '"shared_templates": 0' in str(e.value)


# ---- 3. sanitized candidate failures ----

def _assert_sanitized(err, d):
    tb = ''.join(traceback.format_exception(type(err), err, err.__traceback__))
    assert err.__cause__ is None and err.__context__ is None
    assert no_canary(str(err), repr(err), tb, log_text(d))


def test_regression_exception_messages_do_not_leak_descriptions(tmp_path):
    d = make_corpus(tmp_path)
    with pytest.raises(frozen_eval.CandidateFailed) as e:
        run(d, tmp_path, 'def predict(rows, cutoff):\n    raise ValueError(rows[0].description)\n')
    _assert_sanitized(e.value, d)
    assert 'ValueError' in str(e.value)
    outcome = [json.loads(l) for l in log_text(d).splitlines()][-1]
    assert outcome == {'event': 'outcome', 'access': 1, 'status': 'failed', 'error_type': 'ValueError'}


def test_system_exit_with_a_description_is_sanitized(tmp_path):
    d = make_corpus(tmp_path)
    with pytest.raises(frozen_eval.CandidateFailed) as e:
        run(d, tmp_path, 'import sys\ndef predict(rows, cutoff):\n    sys.exit(rows[0].description)\n')
    _assert_sanitized(e.value, d)


def test_logging_and_warnings_from_the_candidate_are_suppressed(tmp_path):
    d = make_corpus(tmp_path)
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    logging.getLogger().addHandler(handler)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            run(d, tmp_path, 'import logging, warnings\n' + PERFECT.replace(
                "out = {}", "out = {}\n    logging.getLogger('c').error(rows[0].description)\n"
                            "    warnings.warn(rows[0].description)"))
    finally:
        logging.getLogger().removeHandler(handler)
    assert no_canary(stream.getvalue(), [str(w.message) for w in caught])


def test_failed_candidate_still_consumes_an_access(tmp_path):
    d = make_corpus(tmp_path, max_accesses=1)
    with pytest.raises(frozen_eval.CandidateFailed):
        run(d, tmp_path, 'def predict(rows, cutoff):\n    raise RuntimeError("bug")\n')
    with pytest.raises(frozen_eval.Refused, match='access'):
        run(d, tmp_path)


# ---- 4. cutoff-specific evaluation ----

SPY = '''
import json
SEEN = {path!r}
def predict(rows, cutoff):
    with open(SEEN, 'a', encoding='utf8') as f:
        f.write(json.dumps([cutoff, sorted([t.source_id, t.transaction_id, t.revision, t.amount_cents, t.status]
                                           for t in rows)]) + '\\n')
    return {{}}
'''


def seen(path):
    return [json.loads(l) for l in path.read_text(encoding='utf8').splitlines()]


def test_regression_candidate_sees_only_rows_visible_at_each_cutoff(tmp_path):
    d = make_corpus(tmp_path)
    log = tmp_path / 'seen.jsonl'
    run(d, tmp_path, SPY.format(path=str(log)))
    (c1, rows1), (c2, rows2) = seen(log)
    assert c1 == '2027-02-20' and c2 == '2027-03-15'
    ids1 = {(s, i, r) for s, i, r, _, _ in rows1}
    assert ('ev', 't6', 0) not in ids1 and ('ev', 't1', 1) not in ids1 and ('ev', 't1', 0) in ids1
    assert all(st == 'posted' for *_, st in rows1) and ('ev', 't5', 0) not in ids1
    ids2 = {(s, i, r) for s, i, r, _, _ in rows2}
    assert ('ev', 't1', 1) in ids2 and ('ev', 't1', 0) not in ids2 and ('ev', 't6', 0) in ids2


def future_variant(rows):
    """Change everything after the first cutoff; leave everything visible at it alone."""
    out = []
    for t in rows:
        if t.available_on > '2027-02-20':
            t = t._replace(description='TOTALLY DIFFERENT', amount_cents=t.amount_cents * 3)
        out.append(t)
    out.append(T('t9', '2027-03-02', 999900, 'NEW FUTURE ROW'))
    return out


def test_future_perturbation_does_not_change_inputs_or_scores_at_a_cutoff(tmp_path):
    a = make_corpus(tmp_path, name='a')
    rows_b = future_variant(base_rows())
    labels_b = [x if x.transaction_id != 't6' else x._replace(label='gig_payout') for x in base_labels(base_rows())]
    labels_b.append(L(rows_b[-1], 'payroll', 'zzz'))
    b = make_corpus(tmp_path, rows_b, labels_b, name='b')
    la, lb = tmp_path / 'sa.jsonl', tmp_path / 'sb.jsonl'
    ra = run(a, tmp_path, SPY.format(path=str(la)).replace('return {{}}', 'return {}'), cutoffs=CUTS[:1])
    rb = run(b, tmp_path, SPY.format(path=str(lb)).replace('return {{}}', 'return {}'), cutoffs=CUTS[:1])
    assert seen(la) == seen(lb)
    assert ra['cutoffs'] == rb['cutoffs'] and ra['primary'] == rb['primary']
    pa, pb = run(a, tmp_path, cutoffs=CUTS[:1]), run(b, tmp_path, cutoffs=CUTS[:1])
    assert pa['primary'] == pb['primary']


def test_scoring_uses_the_revision_visible_at_the_cutoff(tmp_path):
    d = make_corpus(tmp_path)
    r = run(d, tmp_path)
    assert r['cutoffs']['2027-02-20']['earned_dollar']['tp_cents'] == 500000
    assert r['cutoffs']['2027-03-15']['earned_dollar']['tp_cents'] == 250000 + 260000 + 250000


def test_only_targets_inside_the_window_are_scored(tmp_path):
    d = make_corpus(tmp_path)
    r = run(d, tmp_path, window=5)
    assert r['cutoffs']['2027-02-20']['labelled_inflows'] == 1      # (02-15, 02-20]: only t3
    assert r['cutoffs']['2027-03-15']['labelled_inflows'] == 0      # (03-10, 03-15]: the 03-10 revision is outside


# ---- 5. entry point bound to registered files ----

def test_regression_entry_point_must_be_in_a_registered_file(tmp_path):
    d = make_corpus(tmp_path)
    files = [write(tmp_path, PERFECT)]
    with pytest.raises(frozen_eval.Refused, match='entry point'):
        run(d, tmp_path, files=files, entry='other.py:predict')


def test_entry_function_must_be_defined_in_registered_code(tmp_path):
    d = make_corpus(tmp_path)
    with pytest.raises(frozen_eval.Refused, match='entry point'):
        run(d, tmp_path, 'from os.path import join as predict\n')


def test_unregistered_local_module_is_refused(tmp_path):
    d = make_corpus(tmp_path)
    write(tmp_path, PERFECT, name='helper_unreg.py')
    with pytest.raises(frozen_eval.Refused, match='unregistered'):
        run(d, tmp_path, 'from helper_unreg import predict\n')
    assert log_text(d) == ''


def test_registered_helper_module_is_allowed(tmp_path):
    d = make_corpus(tmp_path)
    files = [write(tmp_path, PERFECT, name='helper_reg.py'), write(tmp_path, 'from helper_reg import predict\n')]
    r = run(d, tmp_path, files=files)
    assert r['primary']['earned']['f1'] == 1.0


def test_candidate_changed_after_registration_is_refused(tmp_path):
    d = make_corpus(tmp_path)
    files = [write(tmp_path, PERFECT)]
    p, sha = protocol(tmp_path, files)
    files[0].write_text(PERFECT + '\n# changed\n', encoding='utf8')
    with pytest.raises(frozen_eval.Refused, match='candidate'):
        frozen_eval.evaluate(d, p, sha, files, dev_side())


def test_registered_file_list_must_match_the_protocol(tmp_path):
    d = make_corpus(tmp_path)
    files = [write(tmp_path, PERFECT), write(tmp_path, 'X = 1\n', name='extra.py')]
    p, sha = protocol(tmp_path, files)
    with pytest.raises(frozen_eval.Refused, match='candidate'):
        frozen_eval.evaluate(d, p, sha, files[:1], dev_side())


# ---- 6. prediction validation ----

BAD = {
    'unknown_key': "out[('ev', 'e1:chk', 'nope')] = {'label': 'payroll'}",
    'not_visible_at_cutoff': "out[('ev', 'e1:chk', 't6')] = {'label': 'payroll'}",
    'outflow_key': "out[('ev', 'e1:chk', 't4')] = {'label': 'payroll'}",
    'unknown_label': "out[k] = {'label': 'salary'}",
    'confidence_out_of_range': "out[k] = {'label': 'payroll', 'confidence': 1.5}",
    'p_earned_not_finite': "out[k] = {'label': 'payroll', 'p_earned': float('nan')}",
    'probability_not_a_number': "out[k] = {'label': 'payroll', 'confidence': True}",
    'unknown_field': "out[k] = {'label': 'payroll', 'secret': 1}",
    'bad_cluster': "out[k] = {'label': 'payroll', 'cluster': 7}",
    'bad_value': "out[k] = ('payroll', None, 0.9)",
}


@pytest.mark.parametrize('kind', sorted(BAD))
def test_regression_invalid_predictions_are_rejected_with_counts_only(tmp_path, kind):
    d = make_corpus(tmp_path)
    body = f'''
def predict(rows, cutoff):
    k = ('ev', 'e1:chk', 't3')
    out = {{}}
    {BAD[kind]}
    return out
'''
    with pytest.raises(frozen_eval.CandidateFailed, match=kind) as e:
        run(d, tmp_path, body, cutoffs=CUTS[:1])
    _assert_sanitized(e.value, d)


def test_non_mapping_output_is_rejected(tmp_path):
    d = make_corpus(tmp_path)
    with pytest.raises(frozen_eval.CandidateFailed, match='not_a_mapping'):
        run(d, tmp_path, 'def predict(rows, cutoff):\n    return [1]\n')


def test_missing_predictions_count_as_abstentions(tmp_path):
    d = make_corpus(tmp_path)
    r = run(d, tmp_path, 'def predict(rows, cutoff):\n    return {}\n')
    assert r['primary']['missing_predictions'] == r['primary']['labelled_inflows'] > 0
    assert r['primary']['abstention']['coverage'] == 0.0 and r['primary']['earned']['recall'] == 0.0


# ---- 7. two kinds of calibration ----

def test_regression_label_confidence_and_earned_probability_are_calibrated_separately(tmp_path):
    d = make_corpus(tmp_path)
    # Labels right with confidence 1.0, earned probability exactly wrong.
    body = PERFECT.replace("'cluster': 'A', 'confidence': 0.9, 'p_earned': 0.9", "'cluster': 'A', 'confidence': 1.0, 'p_earned': 0.0") \
                  .replace("'confidence': 0.8, 'p_earned': 0.1", "'confidence': 1.0, 'p_earned': 1.0")
    r = run(d, tmp_path, body)['primary']
    assert r['label_confidence_calibration']['ece'] == pytest.approx(0.0)
    assert r['earned_probability_calibration']['ece'] == pytest.approx(1.0)
    assert r['earned_probability_calibration']['brier'] == pytest.approx(1.0)
    assert 'calibration' not in r


def test_calibration_is_omitted_when_probabilities_are_missing(tmp_path):
    d = make_corpus(tmp_path)
    r = run(d, tmp_path, PERFECT.replace(", 'p_earned': 0.9", '').replace(", 'p_earned': 0.1", ''))['primary']
    assert r['earned_probability_calibration'] is None and r['label_confidence_calibration']['n'] > 0


# ---- 9. business population kept apart ----

def test_regression_business_rows_are_scored_apart_from_the_primary_population(tmp_path):
    d = make_corpus(tmp_path)
    r = run(d, tmp_path)
    assert r['business']['labelled_inflows'] >= 1
    # Each target once, at its first eligible cutoff: t1 (250,000 as first seen), t2, t6.
    assert r['primary']['earned_dollar']['tp_cents'] == 750000
    assert r['population_rows'] == {'business': 1, 'consumer': 7}


# ---- 10. stream ids and clusters are namespaced by consumer and cutoff ----

def two_consumer_rows():
    return [T('a1', '2027-02-01', 100000, 'QQ WAGES ONE', cons='c1'), T('a2', '2027-02-15', 100000, 'QQ WAGES ONE', cons='c1'),
            T('b1', '2027-02-02', 200000, 'RR WAGES TWO', cons='c2'), T('b2', '2027-02-16', 200000, 'RR WAGES TWO', cons='c2')]


def _grouping(tmp_path, stream, cluster):
    rows = two_consumer_rows()
    labels = [annotation.Retrospective(t.source_id, t.account_id, t.transaction_id, 'payroll', 'ach', None,
                                       f'{t.consumer_id}:emp', stream(t), 'h', 'description', 'high') for t in rows]
    d = make_corpus(tmp_path, rows, labels)
    body = f'''
def predict(rows, cutoff):
    return {{(t.source_id, t.account_id, t.transaction_id): {{'label': 'payroll', 'cluster': {cluster}}}
            for t in rows if t.amount_cents > 0}}
'''
    return run(d, tmp_path, body, cutoffs=CUTS[:1])['primary']['grouping']


def _perfect(g):
    assert g['rows'] == 4
    assert g['bcubed'] == {'precision': 1.0, 'recall': 1.0, 'f1': 1.0, 'n': 4}
    assert g['pairwise']['f1'] == 1.0 and g['ari'] == 1.0
    assert g['split_merge']['merge_rate'] == 0.0 and g['split_merge']['split_rate'] == 0.0


def test_regression_local_cluster_ids_do_not_merge_across_consumers(tmp_path):
    # Gold streams are distinct per consumer; both consumers use the local cluster id 'A'.
    _perfect(_grouping(tmp_path, lambda t: f'{t.consumer_id}:emp:main', "'A'"))


def test_regression_local_gold_stream_ids_do_not_merge_across_consumers(tmp_path):
    # Gold uses the local stream id 'main' in both consumers; predictions are distinct per consumer.
    _perfect(_grouping(tmp_path, lambda t: 'main', "t.consumer_id + ':A'"))


# ---- 11. each target scored once in primary; repeated observations kept apart ----

def test_regression_primary_scores_each_target_once_at_its_first_eligible_cutoff(tmp_path):
    d = make_corpus(tmp_path)
    r = run(d, tmp_path)
    p, rep = r['primary'], r['repeated_observations']
    assert p['labelled_inflows'] == 4                       # t1, t2, t3, t6
    assert p['earned_dollar']['tp_cents'] == 750000
    # Repeated observations: t1, t2 and t3 again at the second cutoff (t1 at its revised amount).
    assert rep['labelled_inflows'] == 7
    assert rep['earned_dollar']['tp_cents'] == 1260000
    assert r['targets'] == {'unique': 4, 'observations': 7, 'repeated': 3}
    assert set(r['cutoffs']) == set(CUTS)
    assert r['cutoffs']['2027-03-15']['earned_dollar']['tp_cents'] == 760000


def test_regression_later_revisions_do_not_rewrite_earlier_predictions(tmp_path):
    d = make_corpus(tmp_path)
    # At the second cutoff the candidate calls the revised t1 a transfer; primary keeps the first answer.
    body = PERFECT.replace("if 'PAYROLL' in t.description:",
                           "if t.description.endswith('ADJ'):\n"
                           "            out[k] = {'label': 'transfer_own_account', 'cluster': None}\n"
                           "        elif 'PAYROLL' in t.description:")
    r = run(d, tmp_path, body)
    assert r['primary']['earned_dollar'] == run(d, tmp_path)['primary']['earned_dollar']
    assert r['primary']['earned_dollar']['fn_cents'] == 0
    assert r['repeated_observations']['earned_dollar']['fn_cents'] == 260000
    assert r['cutoffs']['2027-03-15']['earned_dollar']['fn_cents'] == 260000


# ---- 12. gold coverage of eligible targets is checked before any access ----

def _drop(labels, tid):
    return [a for a in labels if a.transaction_id != tid]


def test_regression_missing_gold_for_an_eligible_target_is_refused_before_access(tmp_path):
    rows = base_rows()
    d = make_corpus(tmp_path, rows, _drop(base_labels(rows), 't3'))
    with pytest.raises(frozen_eval.Refused, match='gold coverage') as e:
        run(d, tmp_path, 'raise RuntimeError("must not load")\n')
    assert '1 eligible target(s) without gold' in str(e.value) and no_canary(str(e.value))
    assert 'ZELLE' not in str(e.value) and log_text(d) == ''


def test_regression_duplicate_gold_for_an_eligible_target_is_refused_before_access(tmp_path):
    rows = base_rows()
    labels = base_labels(rows)
    d = make_corpus(tmp_path, rows, labels + [labels[1]._replace(label='gig_payout')])
    with pytest.raises(frozen_eval.Refused, match='gold coverage') as e:
        run(d, tmp_path)
    assert '1 eligible target(s) with duplicate gold' in str(e.value) and no_canary(str(e.value))
    assert log_text(d) == ''


def test_business_targets_need_gold_too(tmp_path):
    rows = base_rows()
    d = make_corpus(tmp_path, rows, _drop(base_labels(rows), 'b1'))
    with pytest.raises(frozen_eval.Refused, match='gold coverage'):
        run(d, tmp_path)


def test_pending_and_future_only_rows_need_no_gold(tmp_path):
    rows = base_rows()
    labels = _drop(_drop(base_labels(rows), 't5'), 't6')       # t5 pending; t6 future-only at the first cutoff
    d = make_corpus(tmp_path, rows, labels)
    r = run(d, tmp_path, cutoffs=CUTS[:1])
    assert r['targets']['unique'] == 3 and r['access'] == 1
    with pytest.raises(frozen_eval.Refused, match='gold coverage'):  # at both cutoffs t6 becomes eligible
        run(d, tmp_path)


def test_rows_outside_every_target_window_need_no_gold(tmp_path):
    rows = base_rows()
    d = make_corpus(tmp_path, rows, _drop(base_labels(rows), 't1'))
    # Window 3 days: (02-17, 02-20] holds only the pending row, so unlabelled t1 is never a target.
    r = run(d, tmp_path, cutoffs=CUTS[:1], window=3)
    assert r['targets']['unique'] == 0
