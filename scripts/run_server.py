"""Run the IRA v02 API server locally.

Thin delegator to the canonical entrypoint (``ira.api.app:main`` — the same
function behind the ``ira-server`` console script), so there is exactly one
server-startup implementation.

Usage::

    python scripts/run_server.py            # dev mode, --reload
    python scripts/run_server.py --no-reload
"""

from __future__ import annotations

from ira.api.app import main

if __name__ == "__main__":
    main()
