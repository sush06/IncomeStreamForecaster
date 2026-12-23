"""Privacy-safe logging.

One JSON line per request on the 'income_api' logger, with allow-listed fields only.
Third-party loggers are raised to WARNING and filtered: a record whose message holds 8 or
more consecutive characters of a description in the current request is dropped. This
guards against accidents, not deliberate leaks. Nothing is written to disk here.
"""
import contextvars
import json
import logging
from datetime import datetime, timezone

LOGGER = logging.getLogger('income_api')
THIRD_PARTY = ('uvicorn.error', 'lightgbm', 'sklearn')
_descriptions = contextvars.ContextVar('income_api_descriptions', default=())
WINDOW = 8
ALLOWED = ('ts', 'trace_id', 'endpoint', 'http_status', 'duration_ms', 'models', 'counts', 'forecast_status',
           'abstain_reason', 'error_code', 'error_detail_codes', 'exception_type')


def set_descriptions(descriptions):
    _descriptions.set(tuple(d for d in set(descriptions) if len(d) >= WINDOW))


def clear_descriptions():
    _descriptions.set(())


class DescriptionFilter(logging.Filter):
    def filter(self, record):
        descs = _descriptions.get()
        if not descs:
            return True
        try:
            msg = record.getMessage()
        except Exception:
            return False
        for d in descs:
            for i in range(len(d)-WINDOW+1):
                if d[i:i+WINDOW] in msg:
                    return False
        return True


_FILTER = DescriptionFilter()


def configure_third_party():
    for name in THIRD_PARTY:
        lg = logging.getLogger(name)
        lg.setLevel(logging.WARNING)
        if _FILTER not in lg.filters:
            lg.addFilter(_FILTER)
    # The service writes its own access line; never let uvicorn record raw paths or queries.
    logging.getLogger('uvicorn.access').disabled = True


def emit(record):
    line = {k: record.get(k) for k in ALLOWED if k in record}
    line['ts'] = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    LOGGER.info(json.dumps({k: line[k] for k in ALLOWED if k in line}, sort_keys=False))
