"""Feature ranking with mutual information, chi-square and random forest.

All ranking is fitted on the training partition only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import chi2, mutual_info_classif

from . import config as C


def rank_features(
    X: np.ndarray, y: np.ndarray, names: list[str], seed: int = C.SEED
) -> pd.DataFrame:
    """Return features ranked by the average of three importance measures."""
    mi = mutual_info_classif(X, y, random_state=seed)

    X_nonneg = X - X.min(axis=0, keepdims=True)
    chi, _ = chi2(X_nonneg, y)
    chi = np.nan_to_num(chi, nan=0.0, posinf=0.0, neginf=0.0)

    rf = RandomForestClassifier(
        n_estimators=120,
        max_depth=20,
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=seed,
        class_weight="balanced_subsample",
    )
    rf.fit(X, y)
    importance = rf.feature_importances_

    table = pd.DataFrame(
        {
            "feature": names,
            "mutual_info": mi,
            "chi2": chi,
            "rf_importance": importance,
        }
    )
    for col in ("mutual_info", "chi2", "rf_importance"):
        table[f"{col}_rank"] = table[col].rank(ascending=False, method="min")
    rank_cols = ["mutual_info_rank", "chi2_rank", "rf_importance_rank"]
    table["avg_rank"] = table[rank_cols].mean(axis=1)
    return table.sort_values("avg_rank").reset_index(drop=True)


def top_k_features(ranking: pd.DataFrame, k: int) -> list[str]:
    return ranking["feature"].head(k).tolist()


def importance_plot_data(ranking: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    """Long-form frame ready for a horizontal bar chart."""
    top = ranking.head(top_n).copy()
    return top[["feature", "rf_importance", "mutual_info"]]
