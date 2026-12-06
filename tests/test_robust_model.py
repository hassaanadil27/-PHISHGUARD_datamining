"""Tests for benign deep-link augmentation and the robust-model contract."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config as C
from src import robust_model as R


def _frame():
    return pd.DataFrame(
        {
            "URL": [
                "https://www.bank.com",
                "https://www.shop.com",
                "http://login-verify.example.tk/session",
            ],
            C.TARGET: [0, 0, 1],
        }
    )


def test_augmentation_only_touches_legitimate_rows():
    df = _frame()
    aug = R.augment_legitimate(df, variants=2, seed=C.SEED)
    assert len(aug) == len(df) + 2 * 2
    # Phishing rows are never multiplied.
    assert (aug[C.TARGET] == 1).sum() == 1
    # Every augmented row is labelled legitimate.
    extra = aug[aug["augmentation"] != "original"]
    assert len(extra) == 4
    assert (extra[C.TARGET] == 0).all()


def test_augmentation_preserves_registered_host():
    df = _frame()
    aug = R.augment_legitimate(df, variants=3, seed=C.SEED)
    original_hosts = {R.host_only(u) for u in df["URL"]}
    for url in aug["URL"]:
        assert R.host_only(url) in original_hosts


def test_host_only_removes_path_and_query_but_keeps_scheme():
    assert R.host_only("https://a.com/x?y=1#z") == "https://a.com"
    assert R.host_only("http://a.com") == "http://a.com"


def test_benign_deep_link_is_harmless_text():
    out = R.benign_deep_link("https://www.example.com", "/about")
    assert out == "https://www.example.com/about"


def test_stratified_sample_is_class_proportional():
    df = pd.DataFrame(
        {"URL": [f"https://x{i}.com" for i in range(100)], C.TARGET: [0] * 70 + [1] * 30}
    )
    sample = R.stratified_sample(df, 50, seed=C.SEED)
    assert len(sample) == 50
    assert abs(sample[C.TARGET].mean() - 0.3) < 0.05
