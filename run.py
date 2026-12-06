"""PhishGuard launcher.

Usage:
    python run.py app                 # launch the Streamlit app
    python run.py test                # run the test suite
    python run.py pipeline            # run the full experiment pipeline
    python run.py pipeline --skip-cv  # faster pipeline without cross-validation
    python run.py app --port 8501
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP = ROOT / "app" / "streamlit_app.py"
SERVER = ROOT / "scripts" / "serve_app.py"
PIPELINE = ROOT / "scripts" / "run_pipeline.py"


def run_app(port: int, headless: bool) -> int:
    if not APP.exists():
        print(f"App entry point not found: {APP}", file=sys.stderr)
        return 1
    # Use the project launcher so the Streamlit 1.57 / Python 3.14 HTTP gzip
    # race cannot take the local demo server down. See scripts/serve_app.py.
    cmd = [
        sys.executable,
        str(SERVER),
        "--port",
        str(port),
    ]
    if headless:
        cmd += ["--headless"]
    return subprocess.call(cmd, cwd=str(ROOT))


def run_tests(extra: list[str]) -> int:
    cmd = [sys.executable, "-m", "pytest", "-q", *extra]
    return subprocess.call(cmd, cwd=str(ROOT))


def run_pipeline(extra: list[str]) -> int:
    if not PIPELINE.exists():
        print(f"Pipeline script not found: {PIPELINE}", file=sys.stderr)
        return 1
    cmd = [sys.executable, str(PIPELINE), *extra]
    return subprocess.call(cmd, cwd=str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description="PhishGuard launcher")
    sub = parser.add_subparsers(dest="command")

    app_p = sub.add_parser("app", help="launch the Streamlit app")
    app_p.add_argument("--port", type=int, default=8501)
    app_p.add_argument("--headless", action="store_true")

    sub.add_parser("test", help="run the test suite (extra args are passed to pytest)")

    sub.add_parser(
        "pipeline", help="run the experiment pipeline (extra args are passed through)"
    )

    # ``parse_known_args`` lets us forward flags such as ``--skip-cv`` or a
    # pytest ``-k`` filter without re-declaring every downstream option.
    args, extras = parser.parse_known_args()
    if args.command == "app":
        return run_app(args.port, args.headless)
    if args.command == "test":
        return run_tests(extras)
    if args.command == "pipeline":
        return run_pipeline(extras)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
