"""Caller-side adapters. The server itself accepts integer cents only."""
from decimal import Decimal, InvalidOperation


def plaid_transactions_amount_to_cents(amount):
    """Plaid Transactions `amount` (decimal US dollars, positive = money out) -> integer cents.

    The sign is kept: send the result with sign_convention 'plaid_transactions_outflow_positive'.
    Rejects booleans, non-numbers and sub-cent values. Plaid Transactions only.
    """
    if isinstance(amount, bool) or not isinstance(amount, (int, float, str, Decimal)):
        raise ValueError('amount must be a number')
    try:
        cents = Decimal(str(amount))*100
    except InvalidOperation:
        raise ValueError('amount must be a number') from None
    if not cents.is_finite() or cents != cents.to_integral_value():
        raise ValueError('amount must be a whole number of cents')
    return int(cents)
