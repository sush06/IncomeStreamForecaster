"""Request models (docs/api-contract.md). Strict types; unknown fields rejected.

Dates are strings validated here, not pydantic dates: in Python mode pydantic would
accept numbers and timestamps. Amounts are StrictInt, which rejects floats, strings
and booleans (bool is an int subclass in Python).
"""
import re
from datetime import date
from typing import Annotated, List, Literal, Optional

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StrictBool, StrictInt, StrictStr
from pydantic_core import PydanticCustomError

MAX_TRANSACTIONS, MAX_ACCOUNTS, MAX_BODY_BYTES = 20_000, 20, 8*2**20
MAX_ABS_CENTS = 10**13
_ISO = re.compile(r'\d{4}-\d{2}-\d{2}')


def _date(value):
    if not _ISO.fullmatch(value):
        raise PydanticCustomError('invalid_date', 'invalid date')
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise PydanticCustomError('invalid_date', 'invalid date') from None


def _amount(value):
    if value == 0:
        raise PydanticCustomError('zero_amount', 'zero amount')
    if abs(value) > MAX_ABS_CENTS:
        raise PydanticCustomError('invalid_amount', 'amount out of range')
    return value


IsoDate = Annotated[StrictStr, AfterValidator(_date)]
Ref = Annotated[StrictStr, Field(min_length=1, max_length=64)]
ModelId = Annotated[StrictStr, Field(min_length=1, max_length=64)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra='forbid')


class Gap(_Strict):
    from_: IsoDate = Field(alias='from')
    to: IsoDate


class Account(_Strict):
    account_ref: Ref
    account_type: Annotated[StrictStr, Field(min_length=1, max_length=32)]
    account_subtype: Optional[Annotated[StrictStr, Field(min_length=1, max_length=32)]] = None
    population: Literal['consumer', 'business']
    observed_from: Annotated[IsoDate, Field(description='First date this account\'s history is complete (YYYY-MM-DD).')]
    gaps: Annotated[List[Gap], Field(max_length=366, description='Inclusive date ranges with no data.')] = []


class Consumer(_Strict):
    consumer_ref: Ref
    accounts: Annotated[List[Account], Field(min_length=1, max_length=MAX_ACCOUNTS)]


class Transaction(_Strict):
    account_ref: Ref
    transaction_ref: Ref
    revision: Annotated[StrictInt, Field(ge=0, le=10**6)]
    available_on: Annotated[IsoDate, Field(description='First date this revision could be seen.')]
    posted_on: Optional[Annotated[IsoDate, Field(description='Posting date; required for posted rows, not after available_on.')]] = None
    transacted_on: Optional[IsoDate] = None
    amount_cents: Annotated[StrictInt, AfterValidator(_amount),
                            Field(description='Non-zero integer cents in the declared sign convention.')]
    description: Annotated[StrictStr, Field(min_length=1, max_length=256)]
    status: Literal['posted', 'pending', 'removed']


class Models(_Strict):
    classifier: Optional[ModelId] = None
    grouper: Optional[ModelId] = None
    forecaster: Optional[ModelId] = None


class Options(_Strict):
    include_explanations: StrictBool = False
    allow_short_history: Annotated[StrictBool, Field(description='Forecast on 30-89 observed days, with warning short_history.')] = False


class EarnedIncomeRequest(_Strict):
    request_id: Optional[Annotated[StrictStr, Field(pattern=r'^[A-Za-z0-9._-]{1,64}$',
                                                    description='Echoed on success; never logged.')]] = None
    cutoff: Annotated[IsoDate, Field(description='Moment of prediction (YYYY-MM-DD). Required; no default.')]
    sign_convention: Annotated[Literal['inflow_positive', 'plaid_transactions_outflow_positive'],
                               Field(description='Required. Plaid mode: Plaid Transactions sign, amounts already in cents.')]
    currency: Literal['USD']
    models: Models = Models()
    consumer: Consumer
    transactions: Annotated[List[Transaction], Field(max_length=MAX_TRANSACTIONS)]
    options: Options = Options()


# Field name -> detail code for any non-missing failure.
DATE_FIELDS = {'cutoff', 'observed_from', 'available_on', 'posted_on', 'transacted_on', 'from', 'to'}
FIELD_CODES = {'amount_cents': 'invalid_amount', 'currency': 'unsupported_currency',
               'sign_convention': 'invalid_sign_convention', 'status': 'invalid_status',
               'population': 'invalid_population', **{f: 'invalid_date' for f in DATE_FIELDS}}
SIZE_LIMITED = {('transactions',), ('consumer', 'accounts')}


def detail_code(error):
    """Map one pydantic error to a contract code. Never looks at error['input']."""
    kind, loc = error['type'], error['loc']
    if kind == 'missing':
        return 'missing_field'
    if kind == 'extra_forbidden':
        return 'unknown_field'
    if kind in ('zero_amount', 'invalid_date', 'invalid_amount'):
        return kind
    field = next((p for p in reversed(loc) if isinstance(p, str)), None)
    return FIELD_CODES.get(field, 'invalid_value')
