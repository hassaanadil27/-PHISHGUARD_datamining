"""Tests for model loading and prediction behaviour."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.predictor import (
    PhishGuardPredictor,
    domain_report,
    load_predictor,
    recommendations,
    risk_band,
)


@pytest.fixture(scope="module")
def predictor():
    return load_predictor()


def test_model_artifacts_load(predictor):
    assert predictor.bundle is not None
    assert 0.0 < predictor.threshold < 1.0
    assert len(predictor.bundle["feature_names"]) == 45


def test_benign_url_scores_low(predictor):
    pred = predictor.predict("https://www.paypal.com")
    assert pred.phishing_probability < 0.5
    assert pred.label == "legitimate"
    assert abs(pred.phishing_probability + pred.legitimate_probability - 1.0) < 1e-9


def test_benign_deep_links_do_not_look_phishing(predictor):
    """The dataset's homepage-only bias must not flag ordinary deep links."""
    for url in [
        "https://www.paypal.com/",
        "https://www.paypal.com/account/settings",
        "https://www.panel.amazon.com",
        "https://www.wikipedia.org/wiki/Phishing",
    ]:
        assert predictor.predict(url).phishing_probability < predictor.threshold, url


def test_phishing_url_scores_high(predictor):
    pred = predictor.predict(
        "http://www.paypal.com.verify-account.secure-login.tk/session"
    )
    assert pred.phishing_probability > 0.9
    assert pred.label == "phishing"
    assert pred.is_phishing


def test_batch_prediction(predictor):
    preds = predictor.predict_batch(
        ["https://www.paypal.com", "http://192.168.1.1/login?account=update"]
    )
    assert len(preds) == 2
    assert preds[1].phishing_probability > preds[0].phishing_probability


def test_malformed_and_empty_inputs_do_not_crash(predictor):
    for raw in ["", "   ", "not a url", "http://", "https://a", "a" * 500]:
        pred = predictor.predict(raw)
        assert 0.0 <= pred.phishing_probability <= 1.0


def test_threshold_override_changes_verdict(predictor):
    pred = predictor.predict("https://www.paypal.com", threshold=0.0001)
    assert pred.label == "phishing"


def test_risk_band_monotonic():
    assert risk_band(0.9, 0.5)[0] == "HIGH"
    assert risk_band(0.3, 0.5)[0] == "MEDIUM"
    assert risk_band(0.01, 0.5)[0] == "LOW"


def test_domain_report_fields():
    report = domain_report("https://sub.example.co.uk:8443/a?x=1")
    assert report["scheme"] == "https"
    assert report["host"] == "sub.example.co.uk"
    assert report["port"] == "8443"
    assert report["is_https"] is True
    assert report["tld"] == "uk"


def test_recommendations_present(predictor):
    pred = predictor.predict("http://paypal.com.secure-login.tk/verify")
    recs = recommendations(pred)
    assert len(recs) >= 3
    assert any("password" in r.lower() for r in recs)
