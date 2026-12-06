"""K-means clustering of phishing URLs (exploratory, not ground truth)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from . import config as C


def _pick_k(choice: pd.DataFrame, min_share: float = 0.05) -> int:
    eligible = choice[choice["smallest_cluster"] >= min_share * choice["n"]]
    if eligible.empty:
        eligible = choice
    return int(eligible.sort_values("silhouette", ascending=False).iloc[0]["k"])


def run_kmeans(
    df_phish: pd.DataFrame,
    features: list[str] | None = None,
    k_range: range = range(2, 7),
    sample_for_silhouette: int = 8000,
    seed: int = C.SEED,
) -> dict:
    """Standardise URL features, choose k, fit K-means and profile clusters."""
    features = features or C.URL_DERIVED
    X = df_phish[features].to_numpy(dtype=np.float64, copy=True)
    X[~np.isfinite(X)] = 0.0
    # Clip extreme values (e.g. a single 4,000-character URL) so one outlier
    # cannot form its own cluster and inflate the silhouette score.
    lower = np.percentile(X, 1, axis=0)
    upper = np.percentile(X, 99, axis=0)
    X = np.clip(X, lower, upper)
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)

    rng = np.random.RandomState(seed)
    if len(Xs) > sample_for_silhouette:
        idx = rng.choice(len(Xs), sample_for_silhouette, replace=False)
    else:
        idx = np.arange(len(Xs))

    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Xs)
        labels = km.labels_
        sizes = np.bincount(labels, minlength=k)
        rows.append(
            {
                "k": int(k),
                "n": int(len(Xs)),
                "inertia": float(km.inertia_),
                "silhouette": float(silhouette_score(Xs[idx], labels[idx])),
                "smallest_cluster": int(sizes.min()),
            }
        )
    choice = pd.DataFrame(rows)
    best_k = _pick_k(choice)

    km = KMeans(n_clusters=best_k, n_init=10, random_state=seed).fit(Xs)
    labels = km.labels_

    pca = PCA(n_components=2, random_state=seed).fit(Xs)
    coords = pca.transform(Xs)
    pca_df = pd.DataFrame(
        {"pc1": coords[:, 0], "pc2": coords[:, 1], "cluster": labels}
    )

    profile_rows = []
    for c in range(best_k):
        mask = labels == c
        subset = df_phish.loc[mask]
        top_tlds = (
            subset["TLD"].astype(str).value_counts().head(5).index.tolist()
            if "TLD" in subset
            else []
        )
        examples = subset["URL"].astype(str).head(5).tolist()
        row = {
            "cluster": c,
            "size": int(mask.sum()),
            "share_pct": round(100 * mask.sum() / len(labels), 2),
            "top_TLDs": ", ".join(map(str, top_tlds)),
            "example_urls": " | ".join(examples),
        }
        for f in features:
            row[f"mean_{f}"] = float(np.mean(subset[f].to_numpy(dtype=float)))
        profile_rows.append(row)
    profiles = pd.DataFrame(profile_rows).sort_values("size", ascending=False)

    return {
        "choice": choice,
        "best_k": best_k,
        "labels": labels,
        "pca": pca_df,
        "profiles": profiles,
        "explained_variance": pca.explained_variance_ratio_.tolist(),
    }
