# IncomeStreamForecaster

Forecast the next 30 days of earned deposits from the transactions a consumer could see on a given date. This project tests how errors in income detection and payer grouping affect a forecast, then serves a reproducible baseline through a local FastAPI app.

Identifying income reliably mattered more than choosing a sophisticated schedule. On the original synthetic stress benchmark, forecasting each inferred payer separately increased mean absolute error by **$59.96 per 30-day window** compared with a trailing 90-day rate. A later diagnostic using true payer labels reversed the result.

## Run the local API

Use **Python 3.11** and [uv](https://docs.astral.sh/uv/). Run these commands from the repository root.

```sh
uv sync --locked --python 3.11
uv run --locked income-api
```

Open [the local API documentation](http://127.0.0.1:8040/docs), select **POST /v1/forecasts/earned-income-30d**, and run the 90-day example. You can also send the [synthetic request](src/income_stream_forecaster/examples/api/forecast-90d.json) from another terminal.

```sh
curl -X POST http://127.0.0.1:8040/v1/forecasts/earned-income-30d -H "Content-Type: application/json" --data-binary "@src/income_stream_forecaster/examples/api/forecast-90d.json"
```

In Windows PowerShell use `curl.exe`. The example returns **160833 cents ($1,608.33)** from $4,825 of detected earnings over 90 observed days. It also illustrates a missed gig payout. The rule recognizes a limited set of prefixes.

Use synthetic inputs only. The demo binds to localhost and has no authentication. It expects integer USD cents and an explicit sign convention. It excludes pending entries and future revisions. Fewer than 30 consecutive observed days triggers abstention. With 30–89 days the caller must opt in. Prediction intervals stay null pending calibration. See the [API contract](docs/api-contract.md).

## Architecture

```mermaid
flowchart LR
    A[Transactions and account coverage] --> B[As-of snapshot]
    B --> C[Earned deposit detection]
    C --> D[Payer grouping]
    C --> E[90-day rate]
    D --> F[Calendar forecast]
    E --> G[30-day outcome comparison]
    F --> G
```

The API uses rule-based detection and the **90-day rate**. It returns grouped deposits for inspection. The aggregate forecast does not depend on grouping. LightGBM and calendar variants run offline. Each benchmark pairs competing forecasts on the same eligible windows and resamples consumers for uncertainty estimates.

## What the experiments show

The experiments below use different synthetic samples. Compare methods within each row. Negative differences favor the first method.

| Experiment | Change in 30-day dollar MAE | Paired 95% interval |
|---|---:|---:|
| [Original stress test](results/summary.json) · inferred payer schedules versus 90-day rate | +$59.96 | +$45.93 to +$73.70 |
| [Post hoc diagnostic](results/metrics.csv) · same comparison with true labels | −$26.88 | −$41.16 to −$14.30 |
| [Fresh standard simulation](results/confirmation/calendar/summary.json) · calendar correction versus original schedules with true labels | −$149.48 | −$169.78 to −$129.99 |
| [Development stress test](results/detection/summary.json) · behavioral LightGBM versus rules, both using the 90-day rate | −$336.34 | −$394.66 to −$281.54 |
| [Development stress test](results/grouping/summary.json) · hybrid payer grouping versus exact matching, both using calendar forecasts | −$114.02 | −$139.88 to −$87.54 |

Hybrid grouping reduced the share of correctly detected earnings split across clusters from 49.59% to 9.26% in the stress simulation. Its forecast still differed from the behavioral 90-day rate by +$5.65 (95% interval −$9.90 to +$20.69). The comparison did not establish a winner.

The original generator uses 10,000 synthetic consumer IDs. Later classifier experiments use 2,000 development IDs and a small repeated vocabulary. On 181 resolvable Plaid Sandbox fixture inflows, the behavioral model reached **56.7% precision and 97.8% recall**. The labels were model-assisted and have no documented independent review. These figures describe agreement with synthetic labels. Accuracy on real accounts is unknown.

## Reproduce the checks

```sh
uv run --locked python -m pytest -q
uv run --locked income-audit
uv build --wheel
```

The audit rebuilds development counts and checks protected hashes. CI runs on Windows and Linux. The [lockfile](uv.lock) pins the environment. For pip, create a fresh Python 3.11 environment and run `python -m pip install -r requirements.txt -e .`.

To regenerate the development experiments from the repository root.

```sh
uv run --locked python -m income_stream_forecaster.experiments.run_detection --out artifacts/detection
uv run --locked python -m income_stream_forecaster.experiments.run_grouping
```

The grouping experiment checks its classifier against the published detection windows and overwrites the grouping reports. Run it in a disposable checkout to preserve recorded outputs.

## Repository guide

[Benchmark methods and results](docs/benchmarks.md) · [API reference](docs/api-contract.md)

| Location | Purpose |
|---|---|
| [src/income_stream_forecaster](src/income_stream_forecaster/) | Shared generator, baseline forecasting, leakage checks and service launcher |
| [classification](src/income_stream_forecaster/classification/) | Transaction schema, labels, features and payer matching |
| [forecasting](src/income_stream_forecaster/forecasting/) | Calendar and cadence experiments |
| [evaluation](src/income_stream_forecaster/evaluation/) | Backtests, diagnostics, metrics and frozen evaluation interface |
| [experiments](src/income_stream_forecaster/experiments/) | Reproducible research runners and audit |
| [api](src/income_stream_forecaster/api/) | FastAPI, model registry, request validation and OpenAPI snapshot |
| [tests](tests/) | Unit, regression and contract tests |
| [dev_corpus](dev_corpus/) | Synthetic fixtures, annotations and provenance |

Original code and documentation are released under the [MIT license](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for fixture provenance, dependency licenses and data scope. This independent project is not affiliated with Plaid.
