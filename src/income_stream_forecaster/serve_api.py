"""Launch the Local API (synthetic data only) on 127.0.0.1.

    python serve_api.py [--port 8040] [--profile default|research]

Binds to 127.0.0.1 only. Uvicorn's access log is off; the service writes one privacy-safe
JSON line per request to standard error. Nothing is written to disk and no model is fitted.
"""
import argparse
import logging

import uvicorn

from income_stream_forecaster.api import create_app

HOST = '127.0.0.1'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--port', type=int, default=8040)
    ap.add_argument('--profile', choices=('default', 'research'), default='default')
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    uvicorn.run(create_app(profile=args.profile), host=HOST, port=args.port,
                access_log=False, log_config=None, server_header=False)


if __name__ == '__main__':
    main()
