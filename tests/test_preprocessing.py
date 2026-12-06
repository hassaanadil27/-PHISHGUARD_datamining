"""Tests for cleaning, target derivation and split construction."""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config as C
from src.preprocessing import (
    clean_dataset,
    data_quality_report,
    derive_target,
    make_splits,
)


def _frame(n=200):
    rows = []
    for i in range(n):
        rows.append(
            {
                "URL": f"https://www.site{i}.com",
                "label": 1 if i % 2 == 0 else 0,
                "URLLength": 20 + i % 10,
            }
        )
    return pd.DataFrame(rows)


def test_derive_target_inverts_label():
    df = pd.DataFrame({"URL": ["a", "b"], "label": [1, 0]})
    out = derive_target(df)
    assert out[C.TARGET].tolist() == [0, 1]
    # the original column is untouched
    assert out["label"].tolist() == [1, 0]


def test_clean_dataset_removes_duplicate_urls():
    df = pd.DataFrame(
        {
            "URL": ["https://a.com", "https://a.com", "https://b.com"],
            "label": [1, 1, 0],
        }
    )
    out = clean_dataset(df, verbose=False)
    assert len(out) == 2
    assert out["URL"].is_unique


def test_clean_dataset_drops_conflicting_labels():
    df = pd.DataFrame(
        {
            "URL": ["https://a.com", "https://a.com", "https://b.com"],
            "label": [1, 0, 1],
        }
    )
    out = clean_dataset(df, verbose=False)
    assert "https://a.com" not in set(out["URL"])


def test_make_splits_is_stratified_and_disjoint():
    df = derive_target(_frame(300))
    splits = make_splits(df, seed=42, verbose=False)
    total = sum(len(p) for p in splits.values())
    assert total == len(df)
    urls = [set(p["URL"]) for p in splits.values()]
    assert not (urls[0] & urls[1])
    assert not (urls[0] & urls[2])
    assert not (urls[1] & urls[2])
    rates = [float(p[C.TARGET].mean()) for p in splits.values()]
    assert max(rates) - min(rates) < 0.05


def test_data_quality_report_shape():
    df = derive_target(_frame(50))
    report = data_quality_report(df)
    assert report["rows"] == 50
    assert report["duplicate_urls"] == 0
    assert report["class_counts_is_phishing"][0] == 25
