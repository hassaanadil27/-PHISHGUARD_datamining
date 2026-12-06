"""Cleaning, target derivation and reproducible train/validation/test splitting.

The frozen splits shipped with the project were produced by this logic. The
functions are kept so the pipeline can be reproduced from the raw CSV.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C


def derive_target(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``is_phishing`` (1 = phishing) from the original ``label``.

    The original PhiUSIIL ``label`` is 1 = legitimate, 0 = phishing. We never
    overwrite it; we add a clearly named derived column.
    """
    if C.ORIGINAL_TARGET not in df.columns:
        raise KeyError(f"missing original target column: {C.ORIGINAL_TARGET}")
    out = df.copy()
    out[C.TARGET] = 1 - out[C.ORIGINAL_TARGET].astype(int)
    return out


def data_quality_report(df: pd.DataFrame) -> dict:
    """Summarise missing values, duplicates, conflicting labels and infinities."""
    n = len(df)
    missing = {c: int(df[c].isna().sum()) for c in df.columns if df[c].isna().any()}
    dup_url = int(df["URL"].duplicated().sum()) if "URL" in df else None

    conflicting = None
    if "URL" in df and C.ORIGINAL_TARGET in df:
        grouped = df.groupby("URL")[C.ORIGINAL_TARGET].nunique()
        conflicting = int((grouped > 1).sum())

    numeric = df.select_dtypes(include=[np.number])
    inf_counts = {c: int(np.isinf(numeric[c]).sum()) for c in numeric.columns}
    inf_counts = {k: v for k, v in inf_counts.items() if v > 0}

    class_counts = (
        df[C.TARGET].value_counts().sort_index().to_dict()
        if C.TARGET in df
        else None
    )

    return {
        "rows": int(n),
        "columns": int(df.shape[1]),
        "missing_value_columns": missing,
        "duplicate_urls": dup_url,
        "conflicting_label_urls": conflicting,
        "infinite_value_columns": inf_counts,
        "class_counts_is_phishing": class_counts,
        "original_label_counts": (
            df[C.ORIGINAL_TARGET].value_counts().sort_index().to_dict()
            if C.ORIGINAL_TARGET in df
            else None
        ),
    }


def clean_dataset(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """De-duplicate by URL and drop URLs with conflicting labels.

    Policy (documented in the report):
      1. Derive ``is_phishing`` from ``label``.
      2. Drop any URL that carries more than one original label, because it
         cannot be assigned a trustworthy target.
      3. Drop exact duplicate URLs, keeping the first occurrence.
    """
    out = derive_target(df)
    before = len(out)

    # Detect conflicting labels *before* de-duplication; otherwise the
    # duplicate rows that carry the conflict would already be gone.
    counts = out.groupby("URL")[C.ORIGINAL_TARGET].nunique()
    conflicting_urls = set(counts[counts > 1].index)
    out = out[~out["URL"].isin(conflicting_urls)].reset_index(drop=True)
    after_conflict = len(out)

    out = out.drop_duplicates(subset=["URL"], keep="first").reset_index(drop=True)
    after_dedup = len(out)

    if verbose:
        print(
            f"clean_dataset: {before:,} -> {after_conflict:,} after conflicting-label "
            f"removal -> {after_dedup:,} after URL de-dup"
        )
    return out


def make_splits(
    df: pd.DataFrame, seed: int = C.SEED, verbose: bool = True
) -> dict[str, pd.DataFrame]:
    """Stratified 70/15/15 split on ``is_phishing``.

    The split happens *before* any preprocessing is fitted. No scaler or
    vectoriser is touched here.
    """
    train, rest = train_test_split(
        df, test_size=0.30, random_state=seed, stratify=df[C.TARGET]
    )
    val, test = train_test_split(
        rest, test_size=0.50, random_state=seed, stratify=rest[C.TARGET]
    )
    splits = {
        "train": train.reset_index(drop=True),
        "val": val.reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }
    if verbose:
        for name, part in splits.items():
            print(
                f"  {name:5s}: {len(part):>7,} rows | "
                f"phishing {part[C.TARGET].mean() * 100:.2f}%"
            )
    return splits


def save_splits(splits: dict[str, pd.DataFrame]) -> None:
    C.SPLITS.mkdir(parents=True, exist_ok=True)
    for name, part in splits.items():
        part.to_parquet(C.SPLITS / f"{name}.parquet", index=False)
