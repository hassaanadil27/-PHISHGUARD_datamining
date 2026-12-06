"""Tests for URL feature extraction and the safety invariants."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import url_features as uf


def test_feature_names_are_unique():
    assert len(uf.FEATURE_NAMES) == 45
    assert len(set(uf.FEATURE_NAMES)) == 45


def test_url_features_contract():
    feats = uf.url_features("https://www.example.com/login?user=1")
    assert set(feats) == set(uf.FEATURE_NAMES)
    assert all(isinstance(v, float) for v in feats.values())
    assert feats["is_https"] == 1.0
    assert feats["has_www"] == 1.0
    assert feats["has_query"] == 1.0


def test_normalize_url_assumes_https():
    url, assumed = uf.normalize_url("example.com")
    assert url == "https://example.com"
    assert assumed is True

    url, assumed = uf.normalize_url("http://example.com")
    assert url == "http://example.com"
    assert assumed is False


def test_split_url_extracts_parts():
    scheme, host, port, after = uf.split_url("https://www.example.com:8443/a/b?q=1")
    assert scheme == "https"
    assert host == "www.example.com"
    assert port == "8443"
    assert after.startswith("/a/b")


def test_ip_host_detection():
    feats = uf.url_features("http://192.168.1.1/login")
    assert feats["is_ip"] == 1.0


def test_features_table_shape():
    table = uf.features_table(["https://a.com", "http://b.org/x"])
    assert table.shape == (2, 45)
    assert list(table.columns) == uf.FEATURE_NAMES


def test_template_notes_flags_deep_link():
    notes = uf.template_notes("https://www.example.com/a/b?x=1")
    assert any("path or query" in n for n in notes)


def test_no_network_imports_in_feature_module():
    source = Path(uf.__file__).read_text(encoding="utf-8")
    for token in ("requests", "urllib.request", "urlopen", "socket", "webbrowser"):
        assert token not in source
