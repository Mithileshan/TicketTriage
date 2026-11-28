"""Run the TicketTriage Flask app with the Waitress WSGI server."""

import argparse
from pathlib import Path

from waitress import serve

from tickettriage.api import MAX_BODY_BYTES, create_app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()
    serve(
        create_app(args.runtime),
        host=args.host,
        port=args.port,
        threads=4,
        max_request_body_size=2 * MAX_BODY_BYTES,
    )


if __name__ == "__main__":
    main()
