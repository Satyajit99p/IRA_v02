"""Run the IRA v02 API server locally.

Usage::

    python scripts/run_server.py            # dev mode, --reload
    python scripts/run_server.py --no-reload

Replaces v01's ``backend/start_server.py``. Host/port come from settings
(``API_HOST`` / ``API_PORT`` in .env).
"""

from __future__ import annotations

import argparse

import uvicorn

from ira.core.settings import get_settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the IRA v02 API server")
    parser.add_argument(
        "--no-reload", action="store_true", help="Disable auto-reload (dev default: on)"
    )
    args = parser.parse_args()

    settings = get_settings()
    uvicorn.run(
        "ira.api.app:create_app",
        factory=True,
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.is_development and not args.no_reload,
    )


if __name__ == "__main__":
    main()
