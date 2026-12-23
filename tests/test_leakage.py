import pytest
from income_stream_forecaster.classification import annotation
from income_stream_forecaster import leakage
from income_stream_forecaster.classification import schema


def test_template_masks_digits_masked_runs_dates_and_ids_and_casefolds():
    assert leakage.template('PAYROLL 12345 Atlas') == 'payroll # atlas'
    assert leakage.template('ONLINE TRANSFER FROM XXX X SAVINGS XXXXXXXXXX REF #IBXGXQKXXC ON XX/XX/XX') == \
        'online transfer from # x savings # ref #<id> on <date>'
    assert leakage.template('Direct  Dep  ATLAS 03/15') == 'direct dep atlas <date>'
    assert leakage.template('ACH ATLS HLT 0') == leakage.template('ACH ATLS HLT 1')


def test_jaccard_on_character_trigrams():
    assert leakage.jaccard('abcd', 'abcd') == 1.0
    assert leakage.jaccard('abc', 'xyz') == 0.0
    assert 0 < leakage.jaccard('payroll atlas', 'payroll atlas health') < 1


def test_families_merge_near_identical_templates_transitively():
    fam = leakage.families(['payroll atlas health', 'payroll atlas health services', 'payout ridenow', 'venmo cashout'],
                           threshold=0.6)
    assert fam['payroll atlas health'] == fam['payroll atlas health services']
    assert len({fam['payout ridenow'], fam['venmo cashout'], fam['payroll atlas health']}) == 3


def test_family_ids_do_not_depend_on_input_order():
    t = ['payroll atlas health', 'payroll atlas health services', 'venmo cashout']
    a, b = leakage.families(t, 0.6), leakage.families(list(reversed(t)), 0.6)
    assert a == b


def test_minhash_bands_find_near_duplicates_but_not_unrelated_strings():
    a = leakage.band_hashes('direct deposit excelsior welding company')
    b = leakage.band_hashes('direct deposit excelsior welding co')
    c = leakage.band_hashes('venmo cashout')
    assert a & b
    assert not (a & c)


def test_band_hashes_are_deterministic():
    assert leakage.band_hashes('payroll atlas') == leakage.band_hashes('payroll atlas')


def txn(source, consumer, tid, desc, cents=100000, day='2026-01-05'):
    return schema.Txn(source, consumer, f'{consumer}:chk', tid, 0, day, day, day, cents, 'USD', desc, 'posted')


def lab(t, label='payroll', payer=None):
    pid = f'{t.consumer_id}:{payer}' if payer else None
    return annotation.Retrospective(t.source_id, t.account_id, t.transaction_id, label, 'ach', None, pid,
                                    f'{pid}:main' if pid else None, 'a', 'description', 'high')


def side(rows, labels):
    return leakage.keys(rows, labels)


def test_keys_collect_consumers_canonical_payers_templates_and_dates():
    t = [txn('s', 'c1', 't1', 'PAYROLL 123 Atlas Health', day='2026-01-05'),
         txn('s', 'c1', 't2', 'CARD PURCHASE', cents=-500, day='2026-02-01')]
    k = leakage.keys(t, [lab(t[0], payer='Atlas Health')])
    assert k['consumers'] == {'c1'}
    assert k['payers'] == {'atlas health'}
    assert k['templates'] == {'payroll # atlas health'}          # inflows only
    assert (k['first_date'], k['last_date']) == ('2026-01-05', '2026-02-01')


def test_clean_split_passes_every_check():
    d = [txn('s', 'c1', 't1', 'PAYROLL Atlas Health', day='2026-01-05')]
    e = [txn('s', 'c2', 't1', 'ZELLE FROM PERSON', day='2026-03-01')]
    r = leakage.check(side(d, [lab(d[0], payer='Atlas Health')]), side(e, [lab(e[0], 'p2p_personal')]))
    assert r['ok'] and r['shared_consumers'] == r['shared_payers'] == r['shared_templates'] == 0
    assert r['temporal_ok']


def test_each_leak_is_counted_separately():
    d = [txn('s', 'c1', 't1', 'PAYROLL 12 Atlas Health', day='2026-05-05')]
    e = [txn('s', 'c1', 't9', 'PAYROLL 77 Atlas Health', day='2026-03-01')]
    r = leakage.check(side(d, [lab(d[0], payer='Atlas Health')]), side(e, [lab(e[0], payer='ATLAS HEALTH')]))
    assert not r['ok']
    assert (r['shared_consumers'], r['shared_payers'], r['shared_templates'], r['shared_families']) == (1, 1, 1, 1)
    assert not r['temporal_ok'] and r['near_duplicates'] >= 1


def test_template_family_leak_is_caught_even_when_exact_templates_differ():
    d = [txn('s', 'c1', 't1', 'DIRECT DEPOSIT EXCELSIOR WELDING COMPANY')]
    e = [txn('s', 'c2', 't1', 'DIRECT DEPOSIT EXCELSIOR WELDING COMPANY INC', day='2026-06-01')]
    r = leakage.check(side(d, []), side(e, []), threshold=0.85)
    assert r['shared_templates'] == 0 and r['shared_families'] == 1 and not r['ok']


def test_report_contains_only_counts_never_strings():
    d = [txn('s', 'c1', 't1', 'PAYROLL SECRETCO')]
    e = [txn('s', 'c1', 't2', 'PAYROLL SECRETCO', day='2026-09-01')]
    r = leakage.check(side(d, []), side(e, []))
    assert 'secretco' not in repr(r).lower()


def test_hashed_side_gives_same_answer_as_plain_side():
    d = [txn('s', 'c1', 't1', 'PAYROLL 12 Atlas Health', day='2026-05-05')]
    e = [txn('s', 'c1', 't9', 'PAYROLL 77 Atlas Health', day='2026-03-01')]
    ek = side(e, [lab(e[0], payer='Atlas Health')])
    plain = leakage.check(side(d, [lab(d[0], payer='Atlas Health')]), ek)
    hashed = leakage.check(side(d, [lab(d[0], payer='Atlas Health')]), leakage.hashed(ek, salt='s1'))
    assert {k: v for k, v in plain.items() if k != 'shared_families'} == \
        {k: v for k, v in hashed.items() if k != 'shared_families'}
    assert 'atlas' not in repr(leakage.hashed(ek, salt='s1')).lower()


def test_artifact_scan_counts_evaluation_strings_in_candidate_files(tmp_path):
    (tmp_path / 'rules.txt').write_text('keywords: payroll, secretco payments\n', encoding='utf8')
    (tmp_path / 'model.py').write_text('X = 1\n', encoding='utf8')
    hits = leakage.artifact_scan([tmp_path / 'rules.txt', tmp_path / 'model.py'], {'secretco payments', 'other thing'})
    assert hits == {'files_scanned': 2, 'files_with_hits': 1, 'strings_found': 1}


# ---- Data audit corrective pass: regression tests ----

def test_regression_hashed_side_still_counts_shared_template_families():
    """Before the fix a hashed evaluation side reported shared_families=None, so family leaks went unchecked."""
    d = [txn('s', 'c1', 't1', 'DIRECT DEPOSIT EXCELSIOR WELDING COMPANY')]
    e = [txn('s', 'c2', 't1', 'DIRECT DEPOSIT EXCELSIOR WELDING COMPANY INC', day='2026-06-01')]
    r = leakage.check(side(d, []), leakage.hashed(side(e, []), salt='s9'))
    assert r['shared_templates'] == 0 and r['shared_families'] == 1 and not r['ok']


def test_regression_hashed_and_plain_checks_agree_on_every_field():
    d = [txn('s', 'c1', 't1', 'PAYROLL 12 Atlas Health', day='2026-05-05'),
         txn('s', 'c1', 't2', 'DIRECT DEPOSIT EXCELSIOR WELDING COMPANY', day='2026-05-05')]
    e = [txn('s', 'c3', 't9', 'PAYROLL 77 Atlas Health', day='2026-03-01'),
         txn('s', 'c3', 't8', 'DIRECT DEPOSIT EXCELSIOR WELDING COMPANY INC', day='2026-03-01')]
    ds, es = side(d, [lab(d[0], payer='Atlas Health')]), side(e, [lab(e[0], payer='Atlas Health')])
    assert leakage.check(ds, es) == leakage.check(ds, leakage.hashed(es, salt='s1'))


def test_hashed_side_carries_family_identifiers_without_strings():
    e = [txn('s', 'c2', 't1', 'DIRECT DEPOSIT EXCELSIOR WELDING COMPANY INC'),
         txn('s', 'c2', 't2', 'DIRECT DEPOSIT EXCELSIOR WELDING COMPANY')]
    h = leakage.hashed(side(e, []), salt='s1')
    assert len(h['families']) == 2 and len(set(h['families'].values())) == 1
    assert 'excelsior' not in repr(h).lower()


def test_family_identifiers_depend_on_salt():
    e = [txn('s', 'c2', 't1', 'VENMO CASHOUT')]
    a, b = leakage.hashed(side(e, []), salt='s1'), leakage.hashed(side(e, []), salt='s2')
    assert set(a['families'].values()) != set(b['families'].values())


def test_validate_side_rejects_missing_or_empty_metadata():
    good = side([txn('s', 'c1', 't1', 'PAYROLL Atlas')], [])
    assert leakage.validate_side(good) == []
    assert leakage.validate_side(leakage.hashed(good, 's1')) == []
    assert 'missing field templates' in leakage.validate_side({k: v for k, v in good.items() if k != 'templates'})
    assert 'no consumers' in leakage.validate_side(dict(good, consumers=set()))
    assert 'no inflow templates' in leakage.validate_side(dict(good, templates=set(), bands={}, grams={}))
    assert 'no date range' in leakage.validate_side(dict(good, first_date=None))
    assert 'templates without MinHash bands' in leakage.validate_side(dict(good, bands={}))


def test_check_refuses_incomplete_sides():
    good = side([txn('s', 'c1', 't1', 'PAYROLL Atlas')], [])
    with pytest.raises(leakage.IncompleteSide, match='evaluation side'):
        leakage.check(good, dict(good, consumers=set()))
    with pytest.raises(leakage.IncompleteSide, match='development side'):
        leakage.check({}, good)
