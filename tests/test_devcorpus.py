import json
from pathlib import Path
import pytest
from income_stream_forecaster.classification import annotation
from income_stream_forecaster.classification import devcorpus
from income_stream_forecaster.classification import schema

COMMIT = '1da4b09a62929bd7b9e603644de64110851f11d4'


def config(*accounts):
    return {'roll_dates_forward': True, 'override_accounts': list(accounts)}


def account(kind='depository', subtype='checking', transactions=()):
    return {'type': kind, 'subtype': subtype, 'transactions': list(transactions)}


def tx(amount, desc, posted='2026-10-02', transacted='2026-10-01'):
    return {'date_transacted': transacted, 'date_posted': posted, 'amount': amount,
            'description': desc, 'currency': 'USD'}


def test_plaid_amounts_flip_sign_and_convert_to_cents_exactly():
    rows = devcorpus.plaid_transactions(config(account(transactions=[tx(-4166.66, 'PAY'), tx(19.99, 'SHOP'), tx(-4.22, 'INT')])),
                                        'plaid:income/x', 'plaid:income/x')
    assert [r.amount_cents for r in rows] == [416666, -1999, 422]


def test_plaid_rows_keep_dates_ids_and_account_types():
    rows = devcorpus.plaid_transactions(config(account(subtype='savings', transactions=[tx(-10, 'A')]),
                                               account('credit', 'credit card', [tx(5, 'B', '2026-07-13', '2026-07-12')])),
                                        'src', 'cons')
    a, b = rows
    assert (a.account_id, a.transaction_id, a.posted_on, a.transacted_on, a.available_on) == \
        ('a0-savings', 'a0-savings-t000', '2026-10-02', '2026-10-01', '2026-10-02')
    assert (a.account_type, a.account_subtype, a.status, a.revision, a.consumer_id) == ('depository', 'savings', 'posted', 0, 'cons')
    assert (b.account_id, b.account_type, b.account_subtype) == ('a1-credit-card', 'credit', 'credit card')


def test_plaid_accounts_without_a_type_are_templates_and_are_skipped():
    assert devcorpus.plaid_transactions(config({'transactions': [tx(-1, 'X')]}), 's', 'c') == []


def test_plaid_source_records_commit_hash_url_and_licence(tmp_path):
    f = tmp_path / 'income' / 'welder.json'
    f.parent.mkdir()
    f.write_bytes(b'{"override_accounts": []}')
    s = devcorpus.plaid_source(tmp_path, f, COMMIT, '2026-12-22')
    assert s.source_id == 'plaid:income/welder'
    assert s.url == f'https://raw.githubusercontent.com/plaid/sandbox-custom-users/{COMMIT}/income/welder.json'
    assert (s.licence, s.nature, s.role) == ('MIT', 'synthetic', 'development')
    assert len(s.sha256) == 64 and schema.validate_sources([s]) == []


LABEL_TABLE = [
    {'description': 'Plaid Direct Dep', 'label': 'payroll', 'channel': 'ach', 'payer': 'plaid-inc',
     'confidence': 'high', 'evidence': 'fixture_design'},
    {'description': 'Transfer from Savings', 'sources': ['s2'], 'label': 'transfer_own_account',
     'channel': 'internal', 'confidence': 'high', 'evidence': 'description'},
    {'description': 'Deposit', 'label': 'ambiguous', 'channel': 'unknown', 'ambiguity_reason': 'generic_description',
     'confidence': 'low', 'evidence': 'description'},
]


def rows_for(source, *descs):
    return [schema.Txn(source, source, 'a0-checking', f'a0-checking-t{i:03d}', 0, '2026-10-02', '2026-10-02', None,
                       cents, 'USD', d, 'posted') for i, (d, cents) in enumerate(descs)]


def test_label_table_assigns_consumer_scoped_payer_and_stream():
    rows = rows_for('s1', ('Plaid Direct Dep', 200000), ('SHOP', -500))
    labels, unmatched = devcorpus.apply_label_table(rows, LABEL_TABLE, annotator='annotator-1')
    assert unmatched == []
    (a,) = labels
    assert (a.label, a.payer_id, a.stream_id, a.annotator) == ('payroll', 's1:plaid-inc', 's1:plaid-inc:main', 'annotator-1')
    assert annotation.validate_retrospective(labels, rows) == []


def test_label_table_respects_source_filters_and_reports_unmatched_inflows():
    rows = rows_for('s1', ('Transfer from Savings', 500))
    labels, unmatched = devcorpus.apply_label_table(rows, LABEL_TABLE, annotator='x')
    assert labels == [] and [u.transaction_id for u in unmatched] == ['a0-checking-t000']


def test_label_table_rejects_a_description_matched_twice():
    table = LABEL_TABLE + [dict(LABEL_TABLE[0], label='gig_payout')]
    with pytest.raises(ValueError, match='Plaid Direct Dep'):
        devcorpus.apply_label_table(rows_for('s1', ('Plaid Direct Dep', 1)), table, annotator='x')


def test_non_income_labels_carry_no_stream_and_ambiguous_keeps_reason():
    rows = rows_for('s2', ('Transfer from Savings', 500), ('Deposit', 900))
    labels, _ = devcorpus.apply_label_table(rows, LABEL_TABLE, annotator='x')
    assert [(a.label, a.stream_id, a.ambiguity_reason) for a in labels] == \
        [('transfer_own_account', None, None), ('ambiguous', None, 'generic_description')]
    assert annotation.validate_retrospective(labels, rows) == []


def test_jsonl_round_trip_preserves_named_tuples(tmp_path):
    rows = rows_for('s1', ('Plaid Direct Dep', 200000))
    p = tmp_path / 'rows.jsonl'
    devcorpus.write_jsonl(p, rows)
    assert devcorpus.read_jsonl(p, schema.Txn) == rows
    labels, _ = devcorpus.apply_label_table(rows, LABEL_TABLE, annotator='x')
    devcorpus.write_jsonl(tmp_path / 'l.jsonl', labels)
    assert devcorpus.read_jsonl(tmp_path / 'l.jsonl', annotation.Retrospective) == labels


def test_reserved_registry_flags_matching_urls():
    reserved = [{'id': 'dodatathings-v2', 'url_patterns': ['huggingface.co/datasets/DoDataThings/us-bank-transaction-categories-v2']}]
    ok = schema.Source('a', 'n', 'https://huggingface.co/datasets/DoDataThings/us-bank-transaction-categories', 'MIT',
                       'synthetic', 'development', '2026-12-22', '0' * 64, 't')
    bad = ok._replace(source_id='b', url='https://huggingface.co/datasets/DoDataThings/us-bank-transaction-categories-v2/raw')
    assert devcorpus.reserved_violations([ok, bad], reserved) == ['b: url matches reserved dataset dodatathings-v2']


# ---- the committed development corpus itself ----

CORPUS = Path(__file__).parents[1] / 'dev_corpus'


@pytest.fixture(scope='module')
def corpus():
    if not (CORPUS / 'transactions.jsonl').exists():
        pytest.skip('development corpus not built')
    return devcorpus.load_corpus(CORPUS)


def test_corpus_files_match_their_recorded_hashes(corpus):
    assert devcorpus.verify_source_files(CORPUS, corpus['sources']) == []


def test_corpus_validates_and_holds_only_development_sources(corpus):
    sources, rows = corpus['sources'], corpus['transactions']
    assert schema.validate_sources(list(sources.values())) == []
    assert schema.validate_transactions(rows, sources) == []
    assert schema.check_roles(rows, sources) == []


def test_every_depository_inflow_has_exactly_one_valid_label(corpus):
    rows, labels = corpus['transactions'], corpus['labels']
    inflows = {(t.source_id, t.account_id, t.transaction_id) for t in rows
               if t.amount_cents > 0 and t.account_type == 'depository'}
    keys = [(a.source_id, a.account_id, a.transaction_id) for a in labels]
    assert set(keys) == inflows and len(keys) == len(set(keys))
    assert annotation.validate_retrospective(labels, rows) == []


def test_rebuilding_the_corpus_is_byte_identical(corpus, tmp_path):
    devcorpus.build(CORPUS / 'sources' / 'plaid', CORPUS / 'labels' / 'plaid_label_table.json', tmp_path,
                    corpus['manifest']['plaid_commit'], corpus['manifest']['retrieved_on'])
    for name in ('transactions.jsonl', 'labels_retrospective.jsonl', 'sources.json', 'import_report.json'):
        assert (tmp_path / name).read_bytes() == (CORPUS / name).read_bytes(), name


def test_baseline_fixture_folder_is_unchanged_copy_of_pinned_files(corpus):
    here = Path(__file__).parents[1]/'src'/'income_stream_forecaster'
    for f in (here / 'fixtures').glob('*.json'):
        assert f.read_bytes() == (CORPUS / 'sources' / 'plaid' / 'income' / f.name).read_bytes()


def test_zero_amount_rows_are_dropped_and_reported():
    dropped = []
    rows = devcorpus.plaid_transactions(config(account(transactions=[tx(0, 'AIRBNB Pending - credit'), tx(-5, 'A')])),
                                        's', 'c', dropped)
    assert [r.transaction_id for r in rows] == ['a0-checking-t001']
    assert dropped == [{'source_id': 's', 'transaction_id': 'a0-checking-t000', 'reason': 'zero amount'}]


def test_corpus_import_report_lists_dropped_rows(corpus):
    report = json.loads((CORPUS / 'import_report.json').read_text(encoding='utf8'))
    assert report['transactions'] == len(corpus['transactions'])
    assert all(d['reason'] == 'zero amount' for d in report['dropped'])


# ---- frozen generator, development consumers only ----

def test_generator_rows_cover_only_baseline_development_consumers():
    with pytest.raises(ValueError, match='development'):
        devcorpus.generator_rows(6000, 'standard')


def test_generator_rows_validate_and_every_inflow_is_labelled():
    sources = {s.source_id: s for s in devcorpus.generator_sources('2026-12-22')}
    rows, labels = [], []
    for person in range(12):
        for suite in ('standard', 'stress'):
            r, l = devcorpus.generator_rows(person, suite)
            rows += r
            labels += l
    assert schema.validate_transactions(rows, sources) == []
    assert annotation.validate_retrospective(labels, rows) == []
    inflows = {(t.source_id, t.account_id, t.transaction_id) for t in rows if t.amount_cents > 0}
    assert {(a.source_id, a.account_id, a.transaction_id) for a in labels} == inflows


def test_generator_labels_follow_generator_truth():
    from income_stream_forecaster import data
    for person in range(40):
        cohort, start, gaps, events, truth = data.generate(person, 'stress')
        rows, labels = devcorpus.generator_rows(person, 'stress')
        by = {(a.account_id.split(':')[-1], a.transaction_id): a for a in labels}
        for e in events:
            if e.amount <= 0:
                continue
            a = by[(e.account, e.uid)]
            payer = truth.get((e.account, e.uid))
            if payer:
                assert a.label == ('payroll' if payer.startswith('Atlas') else 'gig_payout')
                assert a.payer_id.endswith(':' + payer) and a.evidence == 'generator_truth'
            else:
                assert taxonomy_group(a.label) == 'not_income', (e.description, a.label)


def taxonomy_group(name):
    from income_stream_forecaster.classification import taxonomy
    return taxonomy.LABELS[name].group


def test_generator_rows_keep_late_availability():
    from income_stream_forecaster import data
    for person in range(60):
        _, _, _, events, _ = data.generate(person, 'standard')
        late = [e for e in events if e.available > e.day]
        if late:
            rows, _ = devcorpus.generator_rows(person, 'standard')
            row = next(r for r in rows if r.transaction_id == late[0].uid and r.account_id.endswith(':' + late[0].account))
            assert row.available_on > row.posted_on
            return
    pytest.fail('no late-available event found')


# ---- Data audit corrective pass ----

BUSINESS = {'plaid:transactions/business_account', 'plaid:income/SMBCustomUser'}


def test_regression_business_fixtures_are_their_own_population(corpus):
    pops = {s.source_id: s.population for s in corpus['sources'].values()}
    assert {k for k, v in pops.items() if v == 'business'} == BUSINESS


def test_primary_population_excludes_business_rows_and_labels(corpus):
    rows, labels = devcorpus.population(corpus, 'consumer')
    assert rows and not {t.source_id for t in rows} & BUSINESS
    assert not {a.source_id for a in labels} & BUSINESS
    brows, blabels = devcorpus.population(corpus, 'business')
    assert {t.source_id for t in brows} == BUSINESS
    assert len(rows) + len(brows) == len(corpus['transactions'])


def test_regression_unsupported_guesses_are_ambiguous(corpus):
    by_desc = {}
    for a, t in _labelled(corpus):
        by_desc.setdefault(t.description, set()).add((a.label, a.ambiguity_reason))
    for d in ('Albert', 'Transfer from Credit Builder'):
        assert by_desc[d] == {('ambiguous', 'conflicting_signals')}, d
    treasury = [d for d in by_desc if 'TREAS XXX MISC PAY' in d]
    assert treasury and all(by_desc[d] == {('ambiguous', 'conflicting_signals')} for d in treasury)


def test_regression_self_payout_is_an_owner_draw(corpus):
    labels = {a.label for a, t in _labelled(corpus) if t.description == 'Self Payout From Business'}
    assert labels == {'owner_draw'}


def _labelled(corpus):
    rows = {(t.source_id, t.account_id, t.transaction_id): t for t in corpus['transactions']}
    return [(a, rows[(a.source_id, a.account_id, a.transaction_id)]) for a in corpus['labels']]


def test_label_table_has_no_low_confidence_non_ambiguous_entries():
    table = json.loads((CORPUS / 'labels' / 'plaid_label_table.json').read_text(encoding='utf8'))
    assert [e['description'] for e in table if e['confidence'] == 'low' and e['label'] != 'ambiguous'] == []
