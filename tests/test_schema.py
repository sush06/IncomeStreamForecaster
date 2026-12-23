import json
import pytest
from income_stream_forecaster.classification import schema
from income_stream_forecaster.classification.schema import Txn, Source, validate_transactions, validate_sources, load_sources, to_events, check_roles

DEV = Source('plaid_fixture','Plaid fixture','https://github.com/plaid/sandbox-custom-users','MIT','synthetic',
             'development','2026-12-22','a'*64,'plaid_custom_user_v1')
RESERVED = Source('moneydata','MoneyData','https://data.mendeley.com/datasets/dnxtg6n4rv/1','CC-BY-4.0','real',
                  'reserved_evaluation','2026-12-22','b'*64,'none')


def txn(**kw):
    base = dict(source_id='plaid_fixture',consumer_id='c1',account_id='a1',transaction_id='t1',revision=0,
                available_on='2026-01-05',posted_on='2026-01-05',transacted_on='2026-01-04',amount_cents=150000,
                currency='USD',description='Plaid Direct Dep',status='posted')
    base.update(kw)
    return Txn(**base)


def test_valid_rows_pass():
    assert validate_transactions([txn(),txn(transaction_id='t2',amount_cents=-500)],{'plaid_fixture':DEV}) == []


@pytest.mark.parametrize('change,error', [
    (dict(amount_cents=0),'t1: amount_cents must be a non-zero integer'),
    (dict(amount_cents=12.5),'t1: amount_cents must be a non-zero integer'),
    (dict(currency='usd'),'t1: currency must be a 3-letter ISO code'),
    (dict(status='cleared'),'t1: unknown status cleared'),
    (dict(posted_on='2026-13-01'),'t1: posted_on is not an ISO date'),
    (dict(posted_on=None),'t1: posted rows need posted_on'),
    (dict(available_on='2026-01-01'),'t1: available_on is before posted_on'),
    (dict(source_id='nowhere'),'t1: unknown source nowhere'),
    (dict(consumer_id=''),'t1: consumer_id is required'),
    (dict(revision=-1),'t1: revision must be a non-negative integer'),
])
def test_invalid_rows_are_reported(change, error):
    assert validate_transactions([txn(**change)],{'plaid_fixture':DEV}) == [error]


def test_pending_rows_may_lack_posted_on():
    assert validate_transactions([txn(status='pending',posted_on=None)],{'plaid_fixture':DEV}) == []


def test_duplicate_revisions_and_shared_accounts_are_rejected():
    rows = [txn(),txn()]
    assert validate_transactions(rows,{'plaid_fixture':DEV}) == ['t1: duplicate (source, account, transaction, revision)']
    rows = [txn(),txn(transaction_id='t2',consumer_id='c2')]
    assert validate_transactions(rows,{'plaid_fixture':DEV}) == ['account a1 belongs to more than one consumer']


def test_revisions_must_become_available_in_order():
    rows = [txn(),txn(revision=1,available_on='2026-01-04',posted_on='2026-01-04')]
    assert validate_transactions(rows,{'plaid_fixture':DEV}) == ['t1: revision 1 is available before revision 0']


def test_source_registry_round_trip_and_validation(tmp_path):
    path = tmp_path/'sources.json'
    path.write_text(json.dumps([DEV._asdict(),RESERVED._asdict()]),encoding='utf8')
    sources = load_sources(path)
    assert sources['moneydata'].role == 'reserved_evaluation'
    assert validate_sources(sources.values()) == []
    bad = DEV._replace(nature='maybe',role='whatever',sha256='xyz')
    assert validate_sources([bad]) == ['plaid_fixture: nature must be one of synthetic, real, real_consented',
                                       'plaid_fixture: role must be one of development, reserved_evaluation',
                                       'plaid_fixture: sha256 must be 64 hex characters']


def test_development_corpus_cannot_contain_reserved_sources():
    sources = {'plaid_fixture':DEV,'moneydata':RESERVED}
    assert check_roles([txn()],sources) == []
    assert check_roles([txn(source_id='moneydata')],sources) == ['t1: source moneydata is reserved for evaluation']


def test_conversion_to_baseline_events_keeps_sign_and_visibility():
    rows = [txn(),txn(transaction_id='t2',status='pending',posted_on=None,transacted_on='2026-01-06',available_on='2026-01-06')]
    events = to_events(rows,epoch='2026-01-01')
    assert events[0].day == 4 and events[0].available == 4 and events[0].amount == 150000
    assert events[1].status == 'pending' and events[1].day == 5
    assert events[0].account == 'plaid_fixture:a1' and events[0].uid == 't1'


def test_regression_sources_declare_a_population():
    s = schema.Source('a', 'n', 'u', 'MIT', 'synthetic', 'development', '2026-12-22', '0' * 64, 't')
    assert s.population == 'consumer'
    assert schema.validate_sources([s._replace(population='business')]) == []
    assert schema.validate_sources([s._replace(population='household')]) == \
        ['a: population must be one of consumer, business']
