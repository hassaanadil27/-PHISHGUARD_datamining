"""Launch the PhishGuard Streamlit app with a small server-stability shim.

Streamlit 1.57 introduced a Starlette/Uvicorn HTTP server. On Python 3.14 the
HTTP gzip middleware buffers ``http.response.start`` until the first body
chunk. If a browser aborts a response at that moment (Chrome DevTools and
prefetches do this routinely), Uvicorn can receive ``http.response.body``
without having seen ``http.response.start`` and log a fatal-looking ASGI
error.

The application itself is unaffected. We simply bypass HTTP gzip (Streamlit
already excludes static assets from it) so every response is written straight
through to Uvicorn. This keeps the local demo server stable without changing
the app, the model, or any experimental result.

Usage:
    python scripts/serve_app.py --port 8501 --headless
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app" / "streamlit_app.py"


def _bypass_streamlit_http_gzip() -> None:
    """Make Streamlit's selective gzip middleware skip every HTTP response."""
    try:
        from streamlit.web.server.starlette import starlette_gzip_middleware as gz
    except Exception:
        # Older/newer Streamlit versions may not ship this module; in that case
        # there is nothing to patch.
        return

    gz._should_bypass_static_gzip = lambda path: True  # type: ignore[assignment]


def main() -> int:
    parser = argparse.ArgumentParser(description="Serve the PhishGuard app")
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--address", default="0.0.0.0")
    args, extras = parser.parse_known_args()

    if not APP.exists():
        print(f"App entry point not found: {APP}", file=sys.stderr)
        return 1

    _bypass_streamlit_http_gzip()

    from streamlit.web import cli as stcli

    sys.argv = [
        "streamlit",
        "run",
        str(APP),
        "--server.port",
        str(args.port),
        "--server.address",
        args.address,
        "--server.headless",
        "true" if args.headless else "false",
        "--server.fileWatcherType",
        "none",
        "--browser.gatherUsageStats",
        "false",
        *extras,
    ]
    return int(stcli.main() or 0)


if __name__ == "__main__":
    raise SystemExit(main())
