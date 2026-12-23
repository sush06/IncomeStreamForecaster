import pytest
from income_stream_forecaster.classification import taxonomy as tx
from income_stream_forecaster.classification import taxonomy


def test_groups_partition_the_labels():
    assert set(tx.LABELS) == {n for g in tx.GROUPS.values() for n in g}
    assert sum(len(g) for g in tx.GROUPS.values()) == len(tx.LABELS)
    assert set(tx.GROUPS) == {'earned','non_earned_income','not_income','undetermined'}


def test_target_flags():
    assert tx.earned('payroll') and tx.total('payroll')
    assert not tx.earned('benefits_unemployment') and tx.total('benefits_unemployment')
    assert not tx.earned('transfer_own_account') and not tx.total('transfer_own_account')
    assert not tx.total('tax_refund')
    for name in tx.GROUPS['earned']:
        assert tx.earned(name) and tx.total(name)


def test_business_receipts_are_earned_but_reported_as_gross():
    assert tx.earned('business_revenue')
    assert tx.LABELS['business_revenue'].gross_receipts
    assert not tx.LABELS['payroll'].gross_receipts
    assert tx.gross_receipt_labels() == {'business_revenue'}


def test_earned_wage_advances_are_not_income_and_offset_payroll():
    label = tx.LABELS['earned_wage_advance']
    assert label.group == 'not_income' and not tx.total('earned_wage_advance')
    assert label.offsets == 'payroll'
    assert 'earned_wage_advance' != 'loan_credit_proceeds'


def test_ambiguous_requires_a_reason():
    assert tx.validate('ambiguous') == ['ambiguous label needs an ambiguity_reason']
    assert tx.validate('ambiguous', ambiguity_reason='generic_description') == []
    assert tx.validate('ambiguous', ambiguity_reason='made_up') == ['unknown ambiguity_reason: made_up']
    assert tx.validate('payroll', ambiguity_reason='generic_description') == [
        'ambiguity_reason is only allowed with the ambiguous label']


def test_p2p_receipts_only_take_labels_a_p2p_payment_can_be():
    assert tx.validate('p2p_personal', channel='p2p') == []
    assert tx.validate('freelance_payment', channel='p2p') == []
    assert tx.validate('ambiguous', channel='p2p', ambiguity_reason='p2p_unknown_relationship') == []
    assert tx.validate('payroll', channel='p2p') == ['label payroll is not possible on channel p2p']
    assert tx.validate('p2p_personal', channel='ach') == ['label p2p_personal requires channel p2p or unknown']


def test_unknown_values_are_rejected():
    assert tx.validate('salary') == ['unknown label: salary']
    assert tx.validate('payroll', channel='pigeon') == ['unknown channel: pigeon']


def test_collapse_levels():
    assert tx.collapse('gig_payout','group') == 'earned'
    assert tx.collapse('gig_payout','binary') == 'earned'
    assert tx.collapse('pension_annuity','binary') == 'not_earned'
    assert tx.collapse('ambiguous','binary') == 'not_earned'
    assert tx.collapse('refund_return','label') == 'refund_return'
    with pytest.raises(ValueError):
        tx.collapse('payroll','galaxy')


def test_every_label_is_documented():
    for label in tx.LABELS.values():
        assert label.description and label.group in tx.GROUPS


# ---- Data audit corrective pass: owner's draw ----

def test_owner_draw_is_earned_and_offsets_business_revenue():
    lab = taxonomy.LABELS['owner_draw']
    assert lab.group == 'earned' and lab.earned and lab.total and not lab.gross_receipts
    assert lab.offsets == 'business_revenue'
    assert taxonomy.validate('owner_draw', 'p2p') == [] and taxonomy.validate('owner_draw', 'ach') == []


def test_draw_and_gross_receipts_of_one_owner_are_not_both_counted():
    """Money counted once as business receipts must not be counted again when the owner draws it."""
    both = [('business_revenue', 500000), ('owner_draw', 160000), ('payroll', 200000)]
    assert taxonomy.counted_earned_cents(both) == 360000
    assert taxonomy.counted_earned_cents([('business_revenue', 500000), ('payroll', 200000)]) == 700000
    assert taxonomy.counted_earned_cents([('owner_draw', 160000)]) == 160000


def test_counted_total_applies_the_same_rule():
    rows = [('business_revenue', 500000), ('owner_draw', 160000), ('benefits_social_security', 90000)]
    assert taxonomy.counted_total_cents(rows) == 250000


def test_double_counting_rule_is_documented_on_the_label():
    assert 'business_revenue' in taxonomy.DOUBLE_COUNTING['owner_draw']
