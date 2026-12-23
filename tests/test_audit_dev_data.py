import json
import shutil
from pathlib import Path
import pytest
from income_stream_forecaster.experiments import audit_dev_data as audit

ROOT = Path(__file__).parents[1]


def test_manifest_check_reports_changed_and_missing_files(tmp_path):
    (tmp_path / 'a.txt').write_text('a', encoding='utf8')
    (tmp_path / 'b.txt').write_text('b', encoding='utf8')
    m = tmp_path / 'm.sha256'
    m.write_text(audit.sha256_line(tmp_path / 'a.txt', 'a.txt') + audit.sha256_line(tmp_path / 'b.txt', './b.txt'),
                 encoding='utf8')
    assert audit.verify_manifest(m, tmp_path) == []
    (tmp_path / 'a.txt').write_text('changed', encoding='utf8')
    (tmp_path / 'b.txt').unlink()
    assert audit.verify_manifest(m, tmp_path) == ['a.txt: sha256 differs', './b.txt: missing']


def test_manifest_check_accepts_uppercase_bare_hash_files(tmp_path):
    (tmp_path / 'data.py').write_text('x', encoding='utf8')
    (tmp_path / 'generator.sha256').write_text(audit.sha256_line(tmp_path / 'data.py', 'data.py').split()[0].upper(),
                                               encoding='utf8')
    assert audit.verify_bare_hash(tmp_path / 'generator.sha256', tmp_path / 'data.py')


def test_isolation_scan_flags_reserved_files_by_path_and_hash(tmp_path):
    (tmp_path / 'ok.py').write_text('x', encoding='utf8')
    (tmp_path / 'data').mkdir()
    (tmp_path / 'data' / 'us-bank-transaction-categories-v2.parquet').write_bytes(b'p')
    (tmp_path / 'copy.bin').write_bytes(b'secret')
    reserved = [{'id': 'v2', 'url_patterns': ['us-bank-transaction-categories-v2']},
                {'id': 'md', 'url_patterns': ['laramee'], 'sha256': audit.sha256_bytes(b'secret')}]
    found = audit.isolation_scan(tmp_path, reserved)
    assert found == ['copy.bin: content matches reserved dataset md',
                     'data/us-bank-transaction-categories-v2.parquet: path matches reserved dataset v2']


def test_isolation_scan_skips_the_reserved_registry_and_docs(tmp_path):
    (tmp_path / 'docs').mkdir()
    (tmp_path / 'docs' / 'laramee-notes.md').write_text('x', encoding='utf8')
    assert audit.isolation_scan(tmp_path, [{'id': 'md', 'url_patterns': ['laramee']}]) == []


@pytest.fixture(scope='module')
def report():
    return audit.run_audit(ROOT, generator_consumers=30)


def test_audit_of_the_project_passes_every_check(report):
    failed = {k: v for k, v in report['checks'].items() if v['errors']}
    assert failed == {}


def test_audit_counts_corpus_and_labels(report):
    s = report['plaid']
    assert s['sources'] == 15 and s['labelled_inflows'] == sum(s['labels'].values())
    assert report['generator']['consumers_per_suite'] == 30


def test_audit_reports_dev_internal_overlap_as_a_diagnostic(report):
    o = report['overlap']
    assert o['plaid_source_pairs_sharing_templates'] >= 1          # the 5-source and 6-employer users repeat text
    assert 'plaid_vs_generator' in o


def test_audit_is_deterministic(tmp_path):
    a = audit.run_audit(ROOT, generator_consumers=5)
    b = audit.run_audit(ROOT, generator_consumers=5)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert audit.render_md(a) == audit.render_md(b)


def test_audit_detects_a_tampered_corpus(tmp_path):
    root = tmp_path / 'proj'
    shutil.copytree(ROOT / 'dev_corpus', root / 'dev_corpus')
    f = next((root / 'dev_corpus' / 'sources' / 'plaid' / 'income').glob('welder*.json'))
    f.write_bytes(f.read_bytes() + b' ')
    r = audit.run_audit(root, generator_consumers=1, protection=False)
    assert any('sha256' in e for e in r['checks']['source_files']['errors'])


def test_committed_audit_matches_a_fresh_run():
    path = ROOT / 'dev_corpus' / 'audit.json'
    if not path.exists():
        pytest.skip('audit not written yet')
    committed = json.loads(path.read_text(encoding='utf8'))
    fresh = audit.run_audit(ROOT, generator_consumers=committed['generator']['consumers_per_suite'])
    assert json.dumps(fresh, sort_keys=True) == json.dumps(committed, sort_keys=True)


# ---- Data audit corrective pass ----

def test_regression_audit_reports_business_population_separately(report):
    pops = report['plaid']['populations']
    assert set(pops) == {'consumer', 'business'}
    assert pops['business']['sources'] == 2 and pops['consumer']['sources'] == 13
    assert pops['consumer']['labelled_inflows'] + pops['business']['labelled_inflows'] == report['plaid']['labelled_inflows']


def test_regression_incomplete_reserved_registry_fails_isolation(tmp_path):
    reserved = [{'id': 'moneydata', 'url_patterns': ['x'], 'sha256': 'a' * 64}]
    assert audit.registry_errors(reserved) == ['reserved registry lacks dodatathings-v2']
    assert audit.registry_errors([{'id': 'moneydata', 'url_patterns': []},
                                  {'id': 'dodatathings-v2', 'url_patterns': ['y']}]) == \
        ['moneydata has no url patterns', 'moneydata has no sha256']


def test_development_side_is_complete_and_covers_both_parts():
    from income_stream_forecaster.classification import devcorpus
    from income_stream_forecaster import leakage
    side = devcorpus.development_side(ROOT / 'dev_corpus', generator_consumers=3)
    assert leakage.validate_side(side) == []
    assert 'gen-stress-2' in side['consumers'] and 'plaid:income/SSAuser' in side['consumers']
