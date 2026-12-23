# Local API

Run `uv run --locked income-api` and open [Swagger UI](http://127.0.0.1:8040/docs) for the request and response schemas. The server listens on localhost without authentication. Use synthetic data only.

| Method | Path | Result |
|---|---|---|
| GET | `/v1/health` | Service and model availability |
| GET | `/v1/models` | Registered versions and expected hashes |
| POST | `/v1/deposits/classify` | Earned-income labels for visible deposits |
| POST | `/v1/streams/group` | Labels and inferred payer streams |
| POST | `/v1/forecasts/earned-income-30d` | Grouped deposits and a 30-day forecast |

## Request

Start with the [90-day example](../src/income_stream_forecaster/examples/api/forecast-90d.json). Supply a request ID, cutoff date, USD currency, sign convention, and consumer accounts with coverage and transactions. Use integer cents. Unknown fields are rejected. The [examples directory](../src/income_stream_forecaster/examples/api/) also covers reversed signs, gaps and business accounts.

## Forecast

The service excludes pending transactions and revisions unavailable at the cutoff. It sums detected earnings over up to 90 consecutive observed days, then scales the total to 30 days. Grouping is returned for inspection and does not change the aggregate.

- With fewer than 30 observed days, the service abstains.
- With 30–89 days, set `allow_short_history` to `true` to receive a forecast.
- With 90 days, the example returns 160833 cents from 482500 cents of detected earnings.

Prediction intervals are null until calibrated. The default classifier uses rules and can miss unfamiliar descriptions.

## Versioning

The contract and taxonomy identifiers are both `v1`. See the [OpenAPI snapshot](../src/income_stream_forecaster/api/openapi.snapshot.json) for field types and error responses.
