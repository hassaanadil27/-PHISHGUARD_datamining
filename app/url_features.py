"""App-facing access to the canonical URL feature code.

The root ``url_features.py`` is loaded explicitly by file path so that this
module (also named ``url_features``) never shadows it. Everything here works on
the URL string only; a URL is never opened or visited.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

_ROOT_FILE = Path(__file__).resolve().parents[1] / "url_features.py"

_spec = importlib.util.spec_from_file_location("phishguard_root_url_features", _ROOT_FILE)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)  # type: ignore[union-attr]

FEATURE_NAMES = _mod.FEATURE_NAMES
FEATURE_TEXT = _mod.FEATURE_TEXT
SUSPICIOUS_WORDS = _mod.SUSPICIOUS_WORDS
SHORTENERS = _mod.SHORTENERS
COMMON_TLDS = _mod.COMMON_TLDS

normalize_url = _mod.normalize_url
split_url = _mod.split_url
url_features = _mod.url_features
features_table = _mod.features_table
predict_scores = _mod.predict_scores
explain_features = _mod.explain_features
explain_text = _mod.explain_text
template_notes = _mod.template_notes
strip_scheme = _mod.strip_scheme

__all__ = [
    "FEATURE_NAMES",
    "FEATURE_TEXT",
    "SUSPICIOUS_WORDS",
    "SHORTENERS",
    "COMMON_TLDS",
    "normalize_url",
    "split_url",
    "url_features",
    "features_table",
    "predict_scores",
    "explain_features",
    "explain_text",
    "template_notes",
    "strip_scheme",
]
