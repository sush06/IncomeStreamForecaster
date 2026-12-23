# Third-party notices

The root MIT license covers original IncomeStreamForecaster code and documentation. It does not grant blanket rights to datasets, imported records or third-party software. Check the source terms for any additional data you supply or redistribute.

## Python dependencies

The [project metadata](pyproject.toml) and [lockfile](uv.lock) list the direct and transitive dependencies. LightGBM, FastAPI, Pydantic and pytest use MIT. Scikit-learn, Starlette, Uvicorn and HTTPX use BSD 3-Clause. NumPy includes BSD-licensed code and additional components under other terms. See each installed distribution for the complete license and bundled notices. The uv build backend uses MIT or Apache 2.0.

The benchmark data created by the project generator are synthetic. MoneyData and DoDataThings are discussed in the research notes. Their source datasets are not included. No rights to external datasets are granted by this repository.

## Plaid Sandbox fixtures

The JSON configurations in `src/income_stream_forecaster/fixtures/`, their copies in `baseline/original/fixtures/` and the development configurations in `dev_corpus/sources/plaid/` originate from [Plaid's sandbox-custom-users repository](https://github.com/plaid/sandbox-custom-users). The development set is pinned to [revision 1da4b09](https://github.com/plaid/sandbox-custom-users/tree/1da4b09). Project annotations are separate from the upstream configurations.

The following notice is reproduced from [fixtures/LICENSE](src/income_stream_forecaster/fixtures/LICENSE).

```text
MIT License

Copyright (c) 2022 Plaid

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
