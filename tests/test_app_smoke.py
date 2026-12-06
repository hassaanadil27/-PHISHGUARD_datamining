"""Smoke, safety and Dashboard-consolidation tests for PhishGuard.

These check that the app modules load, that the deployed model still scores a
benign and a phishing example sensibly, that the URL-text-only safety rule is
respected, and that the Dashboard is the only single-URL scanning interface.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

APP_DIR = ROOT / "app"
APP = APP_DIR / "streamlit_app.py"
BUNDLE = ROOT / "models" / "phishguard_bundle.joblib"
PHISHING_URL = "http://www.paypal.com.verify-account.secure-login.tk/session"
LEGITIMATE_URL = "https://www.paypal.com"


def test_artifacts_exist():
    assert APP.exists(), f"missing app entry point: {APP}"
    assert BUNDLE.exists(), f"missing model bundle: {BUNDLE}"
    assert (ROOT / "models" / "threshold.json").exists()


def test_app_modules_import():
    import app.explanations  # noqa: F401
    import app.predictor  # noqa: F401
    import app.theme  # noqa: F401
    import app.utils  # noqa: F401


def test_app_source_is_url_text_only():
    files = [
        APP,
        APP_DIR / "predictor.py",
        APP_DIR / "explanations.py",
        APP_DIR / "url_features.py",
        APP_DIR / "utils.py",
        ROOT / "app.py",
    ]
    forbidden = [
        "import requests",
        "urllib.request",
        "urllib.error",
        "http.client",
        "import webbrowser",
        "import socket",
        "st.link_button",
        "st.markdown(url",
    ]
    for path in files:
        source = path.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in source, f"unsafe token {token!r} in {path.name}"
    assert "never opens" in APP.read_text(encoding="utf-8").lower()


def test_streamlit_app_starts_and_scans(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    history_path = tmp_path / "scan_history.jsonl"
    monkeypatch.setenv("PHISHGUARD_HISTORY_PATH", str(history_path))

    at = AppTest.from_file(str(APP), default_timeout=240)
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]

    button_labels = " ".join(str(button.label) for button in at.button)
    assert "URL Scanner" not in button_labels
    assert "Batch URL Analysis" not in button_labels
    assert any("Scan URL" in str(button.label) for button in at.button)
    assert not any(
        text_input.key == "url_input" for text_input in at.text_input
    )

    # Phishing scan, rendered immediately on the Dashboard.
    next(
        item for item in at.text_input if item.key == "dashboard_url_input"
    ).set_value(PHISHING_URL)
    next(button for button in at.button if "Scan URL" in str(button.label)).click().run()
    assert not at.exception, [str(e.value) for e in at.exception]

    rendered = " ".join(str(markdown.value) for markdown in at.markdown)
    assert "PHISHING DETECTED" in rendered
    # The submitted URL is shown as text, never as an active link.
    assert not any("href" in str(markdown.value) for markdown in at.markdown)

    history = list(at.session_state["history"])
    assert history, "a successful scan should be stored in history"
    latest = history[0]
    assert latest["predicted_label"] == "Phishing"
    assert latest["risk_level"] in {"High", "Medium", "Low"}
    assert latest["host"], "history should record the parsed host"
    assert 0.0 <= float(latest["confidence"]) <= 1.0
    assert latest["confidence"] == pytest.approx(
        float(latest["phishing_probability"]), abs=1e-5
    )

    # A second, consecutive scan updates the same Dashboard.
    next(
        item for item in at.text_input if item.key == "dashboard_url_input"
    ).set_value(LEGITIMATE_URL)
    next(button for button in at.button if "Scan URL" in str(button.label)).click().run()
    assert not at.exception, [str(e.value) for e in at.exception]
    rendered = " ".join(str(markdown.value) for markdown in at.markdown)
    assert "LEGITIMATE URL" in rendered
    assert len(list(at.session_state["history"])) >= 2

    # Empty input is rejected gracefully.
    next(
        item for item in at.text_input if item.key == "dashboard_url_input"
    ).set_value("")
    next(button for button in at.button if "Scan URL" in str(button.label)).click().run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert any(
        "paste a url" in str(warning.value).lower() for warning in at.warning
    )

    # Malformed input is rejected gracefully.
    next(
        item for item in at.text_input if item.key == "dashboard_url_input"
    ).set_value("not a url")
    next(button for button in at.button if "Scan URL" in str(button.label)).click().run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert any(
        "cannot contain spaces" in str(warning.value).lower()
        for warning in at.warning
    )

    # The two successful scans are persisted to the local JSONL store.
    assert history_path.exists()
    assert len(history_path.read_text(encoding="utf-8").splitlines()) >= 2

    # The Dashboard has one URL entry field; record filtering uses a separate
    # categorical control that cannot be mistaken for another scan input.
    assert sum(item.key == "dashboard_url_input" for item in at.text_input) == 1
    history_filter = next(
        item for item in at.selectbox if item.key == "dashboard_history_filter"
    )
    history_filter.set_value("Phishing")
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert any(
        "Phishing" in str(markdown.value) for markdown in at.markdown
    )


def test_navigation_has_no_duplicate_scanners():
    """Every sidebar destination renders; only Dashboard accepts URLs."""
    from streamlit.testing.v1 import AppTest

    pages = [
        "Analytics",
        "Detected Threats",
        "Suspicious Domains",
        "Detection History",
        "Threat Reports",
        "Model Performance",
        "Research Insights",
        "Settings",
        "Profile",
        "Dashboard",
    ]
    at = AppTest.from_file(str(APP), default_timeout=240).run()
    assert not at.exception, [str(e.value) for e in at.exception]

    for page in pages:
        next(button for button in at.button if button.label.endswith(page)).click().run()
        assert not at.exception, f"{page}: {[str(e.value) for e in at.exception]}"
        url_inputs = [
            item for item in at.text_input if item.key == "dashboard_url_input"
        ]
        scan_buttons = [button for button in at.button if "Scan URL" in button.label]
        if page == "Dashboard":
            assert len(url_inputs) == 1
            assert len(scan_buttons) == 1
        else:
            assert not url_inputs, f"URL entry field leaked into {page}"
            assert not scan_buttons, f"scanner button leaked into {page}"
