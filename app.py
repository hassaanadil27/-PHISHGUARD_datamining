"""Streamlit entry point for PhishGuard.

The canonical application lives in ``app/streamlit_app.py``. This thin wrapper
exists so platforms that expect a root ``app.py`` (including Streamlit Community
Cloud) launch the same application without keeping a second scanner, model or
feature pipeline in the repository.

Run locally with either of:

    python run.py app
    streamlit run app.py
"""
from __future__ import annotations

import runpy
from pathlib import Path

APP = Path(__file__).resolve().parent / "app" / "streamlit_app.py"

if not APP.exists():
    raise SystemExit(f"PhishGuard app entry point not found: {APP}")

# ``run_path`` executes the canonical script with a fresh namespace on every
# Streamlit rerun, which keeps the app reactive while avoiding a duplicate copy
# of the application code.
runpy.run_path(str(APP), run_name="__main__")
