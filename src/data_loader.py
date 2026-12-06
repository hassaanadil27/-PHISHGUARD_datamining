"""Dataset loading and integrity checks.

The project ships frozen train/validation/test parquet files. Every experiment
must use these exact partitions so that results are comparable and the test set
stays untouched until the final evaluation.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import config as C


def load_split(name: str) -> pd.DataFrame:
    """Load one frozen partition ('train', 'val' or 'test')."""
    if name not in ("train", "val", "test"):
        raise ValueError(f"unknown split: {name}")
    path = C.SPLITS / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"missing split file: {path}")
    return pd.read_parquet(path)


def load_splits() -> dict[str, pd.DataFrame]:
    """Load all three frozen partitions."""
    return {name: load_split(name) for name in ("train", "val", "test")}


def load_raw() -> pd.DataFrame:
    """Load the original UCI PhiUSIIL CSV."""
    path = C.RAW / "PhiUSIIL_Phishing_URL_Dataset.csv"
    if not path.exists():
        raise FileNotFoundError(f"missing raw dataset: {path}")
    return pd.read_csv(path)


def split_summary(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Counts and class balance per partition."""
    rows = []
    for name, df in splits.items():
        n = len(df)
        pos = int(df[C.TARGET].sum())
        rows.append(
            {
                "split": name,
                "rows": n,
                "phishing": pos,
                "legitimate": n - pos,
                "phishing_pct": round(100 * pos / n, 4),
                "legitimate_pct": round(100 * (n - pos) / n, 4),
            }
        )
    return pd.DataFrame(rows)


def validate_splits(splits: dict[str, pd.DataFrame]) -> dict:
    """Check disjointness, stratification and duplicate handling.

    Returns a JSON-serialisable report. Raises AssertionError on a hard
    violation (overlapping rows or URLs) so a broken split cannot silently
    reach model training.
    """
    train, val, test = splits["train"], splits["val"], splits["test"]

    url_overlaps = {
        "train_val": len(set(train["URL"]) & set(val["URL"])),
        "train_test": len(set(train["URL"]) & set(test["URL"])),
        "val_test": len(set(val["URL"]) & set(test["URL"])),
    }
    assert all(v == 0 for v in url_overlaps.values()), f"URL overlap: {url_overlaps}"

    index_overlaps = None
    if "row_id" in train.columns:
        index_overlaps = {
            "train_val": len(set(train["row_id"]) & set(val["row_id"])),
            "train_test": len(set(train["row_id"]) & set(test["row_id"])),
            "val_test": len(set(val["row_id"]) & set(test["row_id"])),
        }
        assert all(
            v == 0 for v in index_overlaps.values()
        ), f"row_id overlap: {index_overlaps}"

    dup_urls = {
        "train": int(train["URL"].duplicated().sum()),
        "val": int(val["URL"].duplicated().sum()),
        "test": int(test["URL"].duplicated().sum()),
    }

    rates = {name: float(df[C.TARGET].mean()) for name, df in splits.items()}
    max_rate_gap = max(rates.values()) - min(rates.values())

    domain_overlap = len(
        set(train["registered_domain"]) & set(test["registered_domain"])
    )

    return {
        "sizes": {name: int(len(df)) for name, df in splits.items()},
        "phishing_rate": {k: round(v, 6) for k, v in rates.items()},
        "max_phishing_rate_gap": round(max_rate_gap, 6),
        "url_overlaps": url_overlaps,
        "index_overlaps": index_overlaps,
        "duplicate_urls_within_split": dup_urls,
        "shared_registered_domains_train_test": domain_overlap,
        "seed": C.SEED,
        "method": "stratified 70/15/15 on is_phishing after URL de-duplication",
    }


def load_group_split() -> pd.DataFrame | None:
    """Load the pre-computed domain-grouped partition map, if present."""
    path = C.SPLITS / "group_split_indices.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


def write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
