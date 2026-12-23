"""FastAPI app factory for the Local API (docs/api-contract.md).

Local and synthetic only. No persistence, no authentication, no training. Bind to 127.0.0.1.
"""
import json
import time
import uuid
from pathlib import Path

from fastapi import Body, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import logs, service
from .registry import PROJECT_ROOT, ROLES, Registry
from .schemas import MAX_BODY_BYTES, SIZE_LIMITED, EarnedIncomeRequest, detail_code

EXAMPLES = PROJECT_ROOT/'examples'/'api'
POSTS = {'/v1/deposits/classify': 'classify', '/v1/streams/group': 'group',
         '/v1/forecasts/earned-income-30d': 'forecast'}
GETS = {'/v1/health': 'health', '/v1/models': 'models'}
ROLES_FOR = {'classify': ('classifier',), 'group': ('classifier', 'grouper'), 'forecast': ROLES}
MESSAGES = {'malformed_json': 'The body is not valid JSON.', 'query_not_allowed': 'Query strings are not accepted.',
            'not_found': 'Unknown path.', 'method_not_allowed': 'Method not allowed for this path.',
            'payload_too_large': 'The request exceeds the size limits.',
            'unsupported_media_type': 'The content type must be application/json.',
            'model_version_unavailable': 'A requested model version is not registered.',
            'model_unavailable': 'A required model is not available.'}

DESCRIPTION = """Local, synthetic-data-only API for earned-income classification, stream grouping and a
30-day earned-income forecast. Contract: `docs/api-contract.md` (v1).

* Amounts are integer cents; every request declares `sign_convention`.
* Nothing that becomes available after `cutoff` affects a response.
* Prediction intervals are `pending_calibration`; bounds are always null.
* Not for real financial data. No authentication, persistence or deployment."""


def _examples():
    meta = {'forecast-90d.json': ('90-day history', 'The contract example without the gap: 160833 cents.'),
            'short-history-gap.json': ('70-day history after a gap', 'Abstains by default (insufficient_history).'),
            'plaid-transactions-sign.json': ('Plaid Transactions sign', 'Same request, amounts in Plaid sign.'),
            'business-only.json': ('Business account only', 'Deposits abstain; forecast no_consumer_accounts.')}
    out = {}
    for name, (summary, description) in meta.items():
        path = EXAMPLES/name
        if path.is_file():
            out[name[:-5]] = {'summary': summary, 'description': description,
                              'value': json.loads(path.read_text(encoding='utf-8'))}
    return out


def _error(status, trace, code, message=None, details=None, extra=None):
    err = {'code': code}
    if code != 'internal_error':
        err['message'] = message or MESSAGES.get(code, 'Request failed.')
    if details is not None:
        err['details'] = details
    err.update(extra or {})
    return JSONResponse({'trace_id': trace, 'error': err}, status_code=status,
                        headers={'X-Trace-Id': trace, 'X-Error-Code': code})


def _validation(trace, pairs):
    details = [{'path': p, 'code': c} for p, c in sorted(set(pairs))]
    n = len(details)
    return _error(422, trace, 'validation_failed', f'{n} field{"s" if n != 1 else ""} failed validation.', details)


def _pointer(loc):
    return ''.join('/'+str(p).replace('~', '~0').replace('/', '~1') for p in loc)


def create_app(registry_path=None, profile='default', code_root=None):
    """Build the app. Verifies the trusted registry at start-up; never fits a model."""
    registry = Registry(registry_path, profile, code_root)
    logs.configure_third_party()
    app = FastAPI(title='Income Stream Forecaster local API', version=registry.meta['service_version'],
                  description=DESCRIPTION, docs_url='/docs', redoc_url=None)
    app.state.registry = registry

    @app.middleware('http')
    async def guard(request: Request, call_next):
        trace = uuid.uuid4().hex
        request.state.trace_id = trace
        request.state.log = {}
        started = time.perf_counter()
        path = request.url.path
        endpoint = POSTS.get(path) or GETS.get(path) or 'unknown'
        record = {'trace_id': trace, 'endpoint': endpoint}
        try:
            if request.url.query:
                response = _error(400, trace, 'query_not_allowed')
            elif request.method == 'POST' and path in POSTS:
                ctype = request.headers.get('content-type', '').split(';')[0].strip().lower()
                length = request.headers.get('content-length')
                if ctype != 'application/json':
                    response = _error(415, trace, 'unsupported_media_type')
                elif length is not None and (not length.isdigit() or int(length) > MAX_BODY_BYTES):
                    response = _error(413, trace, 'payload_too_large')
                elif length is None and len(await request.body()) > MAX_BODY_BYTES:
                    response = _error(413, trace, 'payload_too_large')
                else:
                    response = await call_next(request)
            else:
                response = await call_next(request)
        except Exception as exc:          # sanitized: type name only, never the message
            record['exception_type'] = type(exc).__name__
            response = _error(500, trace, 'internal_error')
        finally:
            logs.clear_descriptions()
        response.headers['X-Trace-Id'] = trace
        record.update(request.state.log)
        if response.status_code >= 400 and not record.get('error_code'):
            record['error_code'] = response.headers.get('X-Error-Code')
        record['http_status'] = response.status_code
        record['duration_ms'] = round((time.perf_counter()-started)*1000)
        record.setdefault('error_code', None)
        record.setdefault('error_detail_codes', [])
        logs.emit(record)
        return response

    def note_error(request, code, details=()):
        request.state.log.update(error_code=code, error_detail_codes=sorted({d['code'] for d in details}))

    @app.exception_handler(RequestValidationError)
    async def on_validation(request: Request, exc: RequestValidationError):
        trace = request.state.trace_id
        errors = exc.errors()                 # only 'type' and 'loc' are read; 'input' never is
        if any(e['type'] == 'json_invalid' or (e['type'] == 'missing' and tuple(e['loc']) == ('body',))
               for e in errors):
            note_error(request, 'malformed_json')
            return _error(400, trace, 'malformed_json')
        if any(e['type'] == 'too_long' and tuple(e['loc'][1:]) in SIZE_LIMITED for e in errors):
            note_error(request, 'payload_too_large')
            return _error(413, trace, 'payload_too_large')
        pairs = [(_pointer(e['loc'][1:]), detail_code(e)) for e in errors]
        resp = _validation(trace, pairs)
        note_error(request, 'validation_failed', [{'code': c} for _, c in pairs])
        return resp

    @app.exception_handler(service.ApiError)
    async def on_api_error(request: Request, exc: service.ApiError):
        note_error(request, exc.code, exc.details)
        if exc.code == 'validation_failed':
            return _validation(request.state.trace_id, [(d['path'], d['code']) for d in exc.details])
        return _error(exc.status, request.state.trace_id, exc.code, details=exc.details or None, extra=exc.extra)

    @app.exception_handler(StarletteHTTPException)
    async def on_http(request: Request, exc: StarletteHTTPException):
        code = {404: 'not_found', 405: 'method_not_allowed'}.get(exc.status_code, 'http_error')
        note_error(request, code)
        return _error(exc.status_code, request.state.trace_id, code)

    @app.exception_handler(Exception)
    async def on_exception(request: Request, exc: Exception):     # backstop; the middleware normally catches
        return _error(500, getattr(request.state, 'trace_id', uuid.uuid4().hex), 'internal_error')

    def resolve(request, req, stage):
        used, unknown, unavailable = {}, [], False
        for role in ROLES_FOR[stage]:
            entry, status = registry.resolve(role, getattr(req.models, role))
            if status == 409:
                unknown.append(role)
            elif status == 503:
                unavailable = True
            else:
                used[role] = entry
        if unknown:
            raise service.ApiError(409, 'model_version_unavailable',
                                   [{'path': f'/models/{r}', 'code': 'unknown_model_version'} for r in unknown],
                                   {'registered': {r: [m['id'] for m in registry.for_role(r)] for r in unknown}})
        if unavailable:
            raise service.ApiError(503, 'model_unavailable')
        return used

    def handle(request, req, stage):
        errors = service.cross_validate(req)
        if errors:
            raise service.ApiError(422, 'validation_failed', [{'path': p, 'code': c} for p, c in errors])
        models = resolve(request, req, stage)
        logs.set_descriptions(t.description for t in req.transactions)
        body, log = service.run(req, models, stage, registry.entries, registry.meta)
        request.state.log.update(log)
        trace = request.state.trace_id
        return JSONResponse({'request_id': body.pop('request_id'), 'trace_id': trace, **body},
                            headers={'X-Trace-Id': trace})

    examples = _examples()
    request_body = Body(openapi_examples=examples) if examples else Body()
    errors_doc = {400: {'description': 'malformed_json or query_not_allowed'},
                  409: {'description': 'model_version_unavailable: a pinned model id is not registered'},
                  413: {'description': 'payload_too_large'}, 415: {'description': 'unsupported_media_type'},
                  422: {'description': 'validation_failed, with JSON-pointer paths and codes only'},
                  500: {'description': 'internal_error (trace_id only)'},
                  503: {'description': 'model_unavailable: a registered model failed its integrity check'}}

    @app.get('/v1/health', summary='Liveness and model availability', tags=['service'],
             description='Reports each registered model in the active profile as available or unavailable, '
                         'with a reason code (hash_mismatch, artifact_missing, no_loader, ...).')
    def health(request: Request):
        request.state.log['models'] = {}
        return registry.health()

    @app.get('/v1/models', summary='Registered models and trusted hashes', tags=['service'],
             description='Model ids, roles, statuses, warnings and the expected sha256 values from the '
                         'trusted registry. Interval status for forecasters is pending_calibration.')
    def list_models():
        return {**registry.meta, 'profile': registry.profile, 'models': registry.listing()}

    @app.post('/v1/deposits/classify', summary='Classify visible deposits as earned income', tags=['income'],
              responses=errors_doc,
              description='One decision (earned, not_earned or abstain) per visible posted inflow at the cutoff. '
                          'Outflows are not classified. Business-account deposits abstain. Explanations, when '
                          'requested, come from a closed list and never quote the description.')
    def classify(request: Request, req: EarnedIncomeRequest = request_body):
        return handle(request, req, 'classify')

    @app.post('/v1/streams/group', summary='Classify and group earned deposits into streams', tags=['income'],
              responses=errors_doc,
              description='The classification plus income streams from template@1 (exact normalized '
                          'description template). Two streams may be the same payer.')
    def group(request: Request, req: EarnedIncomeRequest = request_body):
        return handle(request, req, 'group')

    @app.post('/v1/forecasts/earned-income-30d', summary='Forecast earned income for the 30 days after the cutoff',
              tags=['income'], responses=errors_doc,
              description='Classification, streams and a rate90@1 point forecast for (cutoff, cutoff + 30 days], '
                          'scaled over the continuous history basis (at most 90 days; 30-89 days only with '
                          'allow_short_history). Zero means zero detected earnings. Interval bounds are null '
                          '(pending_calibration).')
    def forecast(request: Request, req: EarnedIncomeRequest = request_body):
        return handle(request, req, 'forecast')

    return app
