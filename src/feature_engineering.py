"""Feature engineering shared by the experiments.

Two families are supported:

* **Handcrafted URL features** — numeric columns stored in the split parquet
  files, all computed from the URL string alone.
* **Character n-gram TF-IDF** — fitted only on training URLs.

The deployed app recomputes the 33-feature subset from the URL text with the
root ``url_features.py`` module, so no page visit is ever required.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from . import config as C

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import url_features as uf  # noqa: E402


def numeric_matrix(
    df: pd.DataFrame, features: list[str]
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Return a clean float matrix, the target vector and the feature names."""
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise KeyError(f"features missing from dataframe: {missing}")

    X = df[features].to_numpy(dtype=np.float64, copy=True)
    X[~np.isfinite(X)] = 0.0  # guard against inf / NaN in stored features
    y = df[C.TARGET].to_numpy(dtype=np.int64)
    return X, y, list(features)


def url_texts(df: pd.DataFrame) -> list[str]:
    return df["URL"].astype(str).tolist()


def handcrafted_from_urls(urls: list[str], features: list[str] | None = None):
    """Compute URL-string features for arbitrary URLs using the app module."""
    table = uf.features_table(urls)
    if features is None:
        return table
    return table[features]


def build_char_tfidf_pipeline(
    ngram_range: tuple[int, int] = (3, 5),
    max_features: int = 200_000,
    C_value: float = 4.0,
) -> Pipeline:
    """Character n-gram TF-IDF + logistic regression, fit on train URLs only."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=ngram_range,
                    max_features=max_features,
                    min_df=3,
                    sublinear_tf=True,
                ),
            ),
            (
                "lr",
                LogisticRegression(
                    C=C_value, max_iter=1000, solver="liblinear", random_state=C.SEED
                ),
            ),
        ]
    )


def feature_matrix_summary(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Basic numeric summary used in the EDA notebook and report."""
    summary = df[features].describe().T
    summary["missing"] = df[features].isna().sum()
    summary["n_unique"] = df[features].nunique()
    return summary
