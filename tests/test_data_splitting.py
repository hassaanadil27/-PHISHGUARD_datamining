"""Tests for the frozen train/validation/test partitions."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config as C
from src import data_loader


@pytest.fixture(scope="module")
def splits():
    return data_loader.load_splits()


def test_partition_sizes(splits):
    assert len(splits["train"]) == 164759
    assert len(splits["val"]) == 35305
    assert len(splits["test"]) == 35306
    assert sum(len(p) for p in splits.values()) == 235370


def test_no_url_overlap(splits):
    train = set(splits["train"]["URL"])
    val = set(splits["val"]["URL"])
    test = set(splits["test"]["URL"])
    assert not (train & val)
    assert not (train & test)
    assert not (val & test)


def test_stratification(splits):
    rates = [float(df[C.TARGET].mean()) for df in splits.values()]
    assert max(rates) - min(rates) < 0.001


def test_no_duplicate_urls_within_split(splits):
    for df in splits.values():
        assert df["URL"].duplicated().sum() == 0


def test_target_is_derived_from_original_label(splits):
    for df in splits.values():
        assert ((1 - df[C.ORIGINAL_TARGET]) == df[C.TARGET]).all()


def test_validation_report(splits):
    report = data_loader.validate_splits(splits)
    assert report["seed"] == C.SEED
    assert all(v == 0 for v in report["url_overlaps"].values())
