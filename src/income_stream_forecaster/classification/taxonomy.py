"""Income taxonomy for inflows (Development). See docs/evaluation-design.md, section 4.

Each label says whether it counts toward the earned target (the Baseline target)
and toward a broader total-income target. Special cases:

- business_revenue is earned but marked gross_receipts: merchant settlements
  are revenue before costs, so they are reported apart from wages.
- earned_wage_advance is an advance on wages already earned. It is not
  income, and it offsets the next payroll; counting both would double count.
- P2P is a channel, not a label. A P2P receipt is labelled by what it is
  (personal, freelance, business, own-wallet transfer, ...), never as payroll.
- ambiguous is a valid gold label but needs a reason code.
"""
from typing import NamedTuple, Optional


class Label(NamedTuple):
    name: str
    group: str
    earned: bool
    total: bool
    description: str
    gross_receipts: bool = False
    offsets: Optional[str] = None


_ROWS = [
    ('payroll','earned',True,True,'Employer wages by direct deposit or payroll provider'),
    ('gig_payout','earned',True,True,'Platform payouts for rideshare, delivery or marketplace work'),
    ('freelance_payment','earned',True,True,'Client payment for contract work: B2B ACH, invoice, wire or business P2P'),
    ('business_revenue','earned',True,True,'Sole-trader merchant settlements and sales receipts, gross of costs',True),
    ('owner_draw','earned',True,True,"Owner's draw from the consumer's own business to a personal account",False,'business_revenue'),
    ('benefits_unemployment','non_earned_income',False,True,'State unemployment insurance'),
    ('benefits_social_security','non_earned_income',False,True,'SSA retirement, SSDI or SSI'),
    ('benefits_other_government','non_earned_income',False,True,'VA, tax credits paid as benefits, cash assistance'),
    ('pension_annuity','non_earned_income',False,True,'Retirement plan, pension or annuity payments'),
    ('investment_income','non_earned_income',False,True,'Interest and dividends'),
    ('support_payment','non_earned_income',False,True,'Child support or alimony'),
    ('transfer_own_account','not_income',False,False,"Money between the consumer's own accounts or wallets"),
    ('p2p_personal','not_income',False,False,'P2P money from people, no evidence of a business relationship'),
    ('refund_return','not_income',False,False,'Merchant refunds, returns and chargebacks'),
    ('reimbursement','not_income',False,False,'Expense reimbursement, including from an employer'),
    ('loan_credit_proceeds','not_income',False,False,'Loan disbursements, cash advances, BNPL'),
    ('earned_wage_advance','not_income',False,False,'Advance on earned wages, repaid from the next payroll',False,'payroll'),
    ('reversal_correction','not_income',False,False,'Returned or reversed debits, bank corrections, fee refunds'),
    ('tax_refund','not_income',False,False,'Federal or state tax refunds (non-recurring)'),
    ('insurance_claim','not_income',False,False,'Insurance claim payouts'),
    ('cash_check_deposit','not_income',False,False,'ATM, branch or mobile check deposits with no identifiable source'),
    ('ambiguous','undetermined',False,False,'Source or nature cannot be determined; requires a reason code'),
]
LABELS = {r[0]:Label(*r) for r in _ROWS}
GROUPS = {}
for _label in LABELS.values():
    GROUPS.setdefault(_label.group,[]).append(_label.name)

CHANNELS = ('ach','wire','p2p','card_settlement','check','cash','wallet','internal','other','unknown')
AMBIGUITY_REASONS = ('generic_description','p2p_unknown_relationship','unknown_counterparty',
                     'cash_or_check','conflicting_signals','insufficient_history')
P2P_LABELS = {'p2p_personal','freelance_payment','business_revenue','owner_draw','transfer_own_account','reimbursement',
              'support_payment','refund_return','ambiguous'}
P2P_ONLY = {'p2p_personal'}


DOUBLE_COUNTING = {
    'owner_draw':('A draw moves money the business already received. When the same consumer also has '
                  'business_revenue (gross receipts) in the counted population, the draw is what the owner '
                  'takes home, so business_revenue is excluded and only the draw is counted. Without '
                  'business_revenue, the draw counts as earned income.'),
    'earned_wage_advance':'An advance on wages that the next payroll repays; never counted, payroll counts in full.',
}


def _counted(rows, flag):
    """rows: (label, cents) for one consumer. Applies the offsets rule, then sums labels with the flag."""
    present = {label for label,_ in rows}
    excluded = {LABELS[l].offsets for l in present if l == 'owner_draw'}
    return sum(c for l,c in rows if getattr(LABELS[l],flag) and l not in excluded)


def counted_earned_cents(rows):
    return _counted(rows,'earned')


def counted_total_cents(rows):
    return _counted(rows,'total')


def earned(name):
    return LABELS[name].earned


def total(name):
    return LABELS[name].total


def gross_receipt_labels():
    return {n for n,l in LABELS.items() if l.gross_receipts}


def validate(name, channel=None, ambiguity_reason=None):
    if name not in LABELS:
        return [f'unknown label: {name}']
    errors = []
    if channel is not None and channel not in CHANNELS:
        errors.append(f'unknown channel: {channel}')
    elif channel == 'p2p' and name not in P2P_LABELS:
        errors.append(f'label {name} is not possible on channel p2p')
    elif name in P2P_ONLY and channel not in (None,'p2p','unknown'):
        errors.append(f'label {name} requires channel p2p or unknown')
    if name == 'ambiguous':
        if ambiguity_reason is None:
            errors.append('ambiguous label needs an ambiguity_reason')
        elif ambiguity_reason not in AMBIGUITY_REASONS:
            errors.append(f'unknown ambiguity_reason: {ambiguity_reason}')
    elif ambiguity_reason is not None:
        errors.append('ambiguity_reason is only allowed with the ambiguous label')
    return errors


def collapse(name, level):
    if level == 'label':
        return name
    if level == 'group':
        return LABELS[name].group
    if level == 'binary':
        return 'earned' if LABELS[name].earned else 'not_earned'
    raise ValueError(level)
