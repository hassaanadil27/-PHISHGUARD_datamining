"""Model loading and prediction for the PhishGuard app.

Safety: the predictor only parses URL strings. It never opens, requests,
resolves or scrapes a URL.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

try:  # package import (tests: ``import app.predictor``)
    from .url_features import (
        FEATURE_NAMES,
        FEATURE_TEXT,
        SUSPICIOUS_WORDS,
        explain_features,
        explain_text,
        normalize_url,
        predict_scores,
        split_url,
        template_notes,
        url_features,
    )
except ImportError:  # script import (``streamlit run app/streamlit_app.py``)
    from url_features import (  # type: ignore
        FEATURE_NAMES,
        FEATURE_TEXT,
        SUSPICIOUS_WORDS,
        explain_features,
        explain_text,
        normalize_url,
        predict_scores,
        split_url,
        template_notes,
        url_features,
    )

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
BUNDLE_PATH = MODELS / "phishguard_bundle.joblib"
THRESHOLD_PATH = MODELS / "threshold.json"
METADATA_PATH = MODELS / "model_metadata.json"


@dataclass
class Prediction:
    url: str
    phishing_probability: float
    threshold: float
    label: str
    risk_level: str
    confidence: float
    notes: list[str] = field(default_factory=list)

    @property
    def legitimate_probability(self) -> float:
        return 1.0 - self.phishing_probability

    @property
    def is_phishing(self) -> bool:
        return self.label == "phishing"


def risk_band(probability: float, threshold: float = 0.5) -> tuple[str, str]:
    """Return (risk level, human label) anchored on the decision threshold."""
    if probability >= threshold:
        return "HIGH", "Phishing"
    if probability >= threshold * 0.5:
        return "MEDIUM", "Suspicious"
    return "LOW", "Likely legitimate"


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


@lru_cache(maxsize=1)
def load_bundle():
    return joblib.load(BUNDLE_PATH)


@lru_cache(maxsize=1)
def load_threshold() -> float:
    info = _load_json(THRESHOLD_PATH)
    if "threshold" in info:
        return float(info["threshold"])
    meta = _load_json(METADATA_PATH)
    return float(meta.get("threshold", 0.5))


@lru_cache(maxsize=1)
def load_metadata() -> dict:
    return _load_json(METADATA_PATH)


class PhishGuardPredictor:
    """Thin wrapper around the saved ensemble bundle."""

    def __init__(self, bundle: dict | None = None, threshold: float | None = None):
        self.bundle = bundle if bundle is not None else load_bundle()
        self.threshold = (
            float(threshold) if threshold is not None else load_threshold()
        )

    # ------------------------------------------------------------------ #
    # Scoring
    # ------------------------------------------------------------------ #
    def predict_scores(self, urls: list[str]) -> np.ndarray:
        urls = [str(u) for u in urls]
        return np.asarray(predict_scores(urls, self.bundle), dtype=float)

    def predict(self, url: str, threshold: float | None = None) -> Prediction:
        thr = float(threshold) if threshold is not None else self.threshold
        clean, _ = normalize_url(url)
        probability = float(self.predict_scores([clean])[0])
        level, label = risk_band(probability, thr)
        is_phishing = probability >= thr
        return Prediction(
            url=clean,
            phishing_probability=probability,
            threshold=thr,
            label="phishing" if is_phishing else "legitimate",
            risk_level=level,
            # Confidence is the probability the model assigns to the class it
            # predicted, not the distance from the decision threshold.
            confidence=probability if is_phishing else 1.0 - probability,
            notes=template_notes(clean),
        )

    def predict_batch(self, urls: list[str], threshold: float | None = None):
        thr = float(threshold) if threshold is not None else self.threshold
        clean = [normalize_url(u)[0] for u in urls]
        scores = self.predict_scores(clean)
        out = []
        for url, probability in zip(clean, scores):
            probability = float(probability)
            level, label = risk_band(probability, thr)
            is_phishing = probability >= thr
            out.append(
                Prediction(
                    url=url,
                    phishing_probability=probability,
                    threshold=thr,
                    label="phishing" if is_phishing else "legitimate",
                    risk_level=level,
                    confidence=probability if is_phishing else 1.0 - probability,
                    notes=template_notes(url),
                )
            )
        return out

    # ------------------------------------------------------------------ #
    # Explanations
    # ------------------------------------------------------------------ #
    def feature_contributions(self, url: str):
        return explain_features(url, self.bundle)

    def text_clues(self, url: str, top_n: int = 5):
        return explain_text(url, self.bundle, top_n=top_n)

    def feature_table(self, url: str) -> dict:
        return url_features(url)


# --------------------------------------------------------------------------- #
# Signal inspection helpers (string-only)
# --------------------------------------------------------------------------- #
def suspicious_characters(url: str) -> list[tuple[str, int, str]]:
    """Return (character, count, note) for characters that often signal abuse."""
    feats = url_features(url)
    checks = [
        ("@", int(feats.get("num_at", 0)), "An '@' can hide the real host."),
        ("%", int(feats.get("num_percent", 0)), "Percent-encoding can hide characters."),
        ("=", int(feats.get("num_equals", 0)), "Many '=' often indicate tracking or forms."),
        ("?", int(feats.get("num_qmark", 0)), "Query strings can carry lures."),
        ("&", int(feats.get("num_ampersand", 0)), "Many parameters can hide intent."),
        ("//", max(int(feats.get("num_slashes", 0)) - 2, 0), "Extra slashes can confuse parsers."),
    ]
    return [(ch, n, note) for ch, n, note in checks if n > 0]


def domain_report(url: str) -> dict:
    scheme, host, port, after = split_url(url)
    labels = [p for p in host.split(".") if p]
    tld = labels[-1] if len(labels) > 1 else ""
    feats = url_features(url)
    return {
        "scheme": scheme,
        "host": host,
        "port": port,
        "path": after,
        "tld": tld,
        "subdomains": max(len(labels) - 2, 0),
        "is_ip": bool(feats.get("is_ip", 0)),
        "has_www": bool(feats.get("has_www", 0)),
        "is_https": scheme == "https",
        "is_shortener": bool(feats.get("is_shortener", 0)),
        "suspicious_words": int(feats.get("num_suspicious_words", 0)),
        "url_length": int(feats.get("url_length", len(url))),
        "entropy": float(feats.get("entropy", 0.0)),
    }


def recommendations(prediction: Prediction) -> list[str]:
    if prediction.is_phishing:
        return [
            "Do not enter passwords, card numbers or personal details.",
            "Close the page and reach the organisation through its official app or typed address.",
            "If you already entered credentials, change that password and enable two-factor authentication.",
            "Report the link to your email or messaging provider.",
        ]
    return [
        "The model found no phishing pattern, but this is not proof the site is safe.",
        "Check the domain spelling and the padlock before entering anything sensitive.",
        "Prefer bookmarks or typed addresses for banking and email.",
        "When in doubt, contact the organisation through a channel you already trust.",
    ]


@lru_cache(maxsize=1)
def load_predictor() -> PhishGuardPredictor:
    return PhishGuardPredictor()
