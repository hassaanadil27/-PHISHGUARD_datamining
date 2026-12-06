"""Professional, labelled figures for the report and the app."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config as C  # noqa: E402

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 130,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9,
    }
)

NAVY = "#0f172a"
CRIMSON = "#e11d48"
TEAL = "#0d9488"
AMBER = "#d97706"
SLATE = "#64748b"


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def class_distribution(df: pd.DataFrame, path: Path) -> None:
    counts = df[C.TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 3.6))
    bars = ax.bar(
        ["Legitimate", "Phishing"],
        [counts.get(0, 0), counts.get(1, 0)],
        color=[TEAL, CRIMSON],
    )
    for bar, v in zip(bars, [counts.get(0, 0), counts.get(1, 0)]):
        ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:,}",
                ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Number of URLs")
    ax.set_title("Class distribution (PhiUSIIL)")
    _save(fig, path)


def url_length_hist(df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for label, color, name in [(0, TEAL, "Legitimate"), (1, CRIMSON, "Phishing")]:
        vals = df.loc[df[C.TARGET] == label, "URLLength"].clip(upper=250)
        ax.hist(vals, bins=40, alpha=0.55, density=True, label=name, color=color)
    ax.set_xlabel("URL length (characters, clipped at 250)")
    ax.set_ylabel("Density")
    ax.set_title("URL length by class")
    ax.legend()
    _save(fig, path)


def correlation_heatmap(df: pd.DataFrame, features: list[str], path: Path) -> None:
    subset = df[features].copy()
    corr = subset.corr()
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(features)), features, rotation=90, fontsize=6)
    ax.set_yticks(range(len(features)), features, fontsize=6)
    ax.set_title("Feature correlation (URL-derived features)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    _save(fig, path)


def feature_importance_bar(ranking: pd.DataFrame, path: Path, top_n: int = 20) -> None:
    top = ranking.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, max(3.5, 0.28 * len(top))))
    ax.barh(top["feature"], top["rf_importance"], color=CRIMSON)
    ax.set_xlabel("Random-forest importance")
    ax.set_title(f"Top {len(top)} features by random-forest importance")
    _save(fig, path)


def feature_count_curve(topk: pd.DataFrame, path: Path) -> None:
    recall_col = "recall_at_0.5" if "recall_at_0.5" in topk.columns else "recall"
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.plot(topk["k"], topk["roc_auc"], marker="o", color=NAVY, label="ROC-AUC")
    ax.plot(topk["k"], topk[recall_col], marker="s", color=CRIMSON,
            label="Phishing recall @ 0.5")
    ax.set_xlabel("Number of features")
    ax.set_ylabel("Score")
    ax.set_title("RQ1: performance versus feature count")
    ax.legend()
    _save(fig, path)


def grouped_bar(
    df: pd.DataFrame,
    label_col: str,
    value_cols: list[str],
    title: str,
    ylabel: str,
    path: Path,
    colors: list[str] | None = None,
) -> None:
    labels = df[label_col].astype(str).tolist()
    x = np.arange(len(labels))
    width = 0.8 / len(value_cols)
    fig, ax = plt.subplots(figsize=(max(7, 1.2 * len(labels)), 4))
    colors = colors or [NAVY, CRIMSON, TEAL, AMBER]
    for i, col in enumerate(value_cols):
        ax.bar(x + i * width, df[col], width, label=col, color=colors[i % len(colors)])
    ax.set_xticks(x + width * (len(value_cols) - 1) / 2, labels, rotation=20, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    _save(fig, path)


def adversarial_bar(df: pd.DataFrame, path: Path) -> None:
    data = df.sort_values("modified_recall")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh(data["transformation"], data["modified_recall"], color=CRIMSON, alpha=0.85,
            label="Modified recall")
    ax.axvline(data["original_recall"].iloc[0], color=NAVY, ls="--",
               label=f"Original recall ({data['original_recall'].iloc[0]:.3f})")
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Phishing recall after transformation")
    ax.set_title("RQ3: recall under semantics-preserving URL edits")
    ax.legend(loc="lower left")
    _save(fig, path)


def cluster_pca(pca_df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4.5))
    scatter = ax.scatter(
        pca_df["pc1"], pca_df["pc2"], c=pca_df["cluster"], cmap="viridis", s=4, alpha=0.5
    )
    ax.set_xlabel("Principal component 1")
    ax.set_ylabel("Principal component 2")
    ax.set_title("Phishing URL clusters (PCA projection)")
    fig.colorbar(scatter, ax=ax, label="cluster")
    _save(fig, path)


def elbow_plot(choice: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.plot(choice["k"], choice["inertia"], marker="o", color=NAVY, label="Inertia")
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Inertia")
    ax.set_title("K-means elbow curve")
    ax2 = ax.twinx()
    ax2.plot(choice["k"], choice["silhouette"], marker="s", color=CRIMSON, label="Silhouette")
    ax2.set_ylabel("Silhouette score")
    ax2.grid(False)
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], loc="best")
    _save(fig, path)


# --------------------------------------------------------------------------- #
# Additional EDA / report figures
# --------------------------------------------------------------------------- #
def missing_values_plot(df: pd.DataFrame, path: Path) -> None:
    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values()
    fig, ax = plt.subplots(figsize=(6, 3.6))
    if missing.empty:
        ax.text(0.5, 0.5, "No missing values in any column", ha="center", va="center",
                transform=ax.transAxes, fontsize=11, color=NAVY)
        ax.set_axis_off()
    else:
        ax.barh(missing.index, missing.values, color=CRIMSON)
        ax.set_xlabel("Missing values")
        ax.set_title("Missing-value audit")
    _save(fig, path)


def duplicate_analysis(df: pd.DataFrame, path: Path) -> None:
    total = len(df)
    dup = int(df["URL"].duplicated().sum()) if "URL" in df else 0
    conflict = 0
    if "URL" in df and ("label" in df or C.TARGET in df):
        target = "label" if "label" in df else C.TARGET
        conflict = int((df.groupby("URL")[target].nunique() > 1).sum())
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    bars = ax.bar(["Clean rows", "Duplicate URL rows", "Conflicting-label URLs"],
                  [total - dup, dup, conflict], color=[TEAL, AMBER, CRIMSON])
    for bar, value in zip(bars, [total - dup, dup, conflict]):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:,}",
                ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Rows")
    ax.set_title("Duplicate and label-conflict audit")
    _save(fig, path)


def url_length_box(df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    data = [
        df.loc[df[C.TARGET] == 0, "URLLength"].clip(upper=250).to_numpy(),
        df.loc[df[C.TARGET] == 1, "URLLength"].clip(upper=250).to_numpy(),
    ]
    bp = ax.boxplot(data, labels=["Legitimate", "Phishing"], patch_artist=True, showfliers=False)
    for patch, colour in zip(bp["boxes"], [TEAL, CRIMSON]):
        patch.set_facecolor(colour)
        patch.set_alpha(0.65)
    ax.set_ylabel("URL length (characters, clipped at 250)")
    ax.set_title("URL length by class (box plot)")
    _save(fig, path)


def https_by_class(df: pd.DataFrame, path: Path) -> None:
    ct = pd.crosstab(df[C.TARGET], df["is_https"], normalize="index") * 100
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    x = np.arange(2)
    width = 0.36
    ax.bar(x - width / 2, ct.get(0.0, pd.Series([0, 0])).to_numpy(), width,
           label="HTTP", color=AMBER)
    ax.bar(x + width / 2, ct.get(1.0, pd.Series([0, 0])).to_numpy(), width,
           label="HTTPS", color=TEAL)
    ax.set_xticks(x, ["Legitimate", "Phishing"])
    ax.set_ylabel("Share of class (%)")
    ax.set_title("HTTPS prevalence by class")
    ax.legend()
    _save(fig, path)


def special_char_rates(df: pd.DataFrame, path: Path) -> None:
    features = ["num_at", "num_percent", "num_qmark", "num_equals", "num_hyphens_in_host"]
    means = df.groupby(C.TARGET)[features].mean()
    fig, ax = plt.subplots(figsize=(7, 3.8))
    x = np.arange(len(features))
    width = 0.36
    ax.bar(x - width / 2, means.loc[0].to_numpy(), width, label="Legitimate", color=TEAL)
    ax.bar(x + width / 2, means.loc[1].to_numpy(), width, label="Phishing", color=CRIMSON)
    ax.set_xticks(x, features, rotation=15)
    ax.set_ylabel("Mean count per URL")
    ax.set_title("Special-character and hyphen usage by class")
    ax.legend()
    _save(fig, path)


def feature_distributions(df: pd.DataFrame, path: Path) -> None:
    features = ["url_length", "domain_length", "num_digits", "num_subdomains",
                "host_entropy", "num_suspicious_words"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6))
    for ax, feature in zip(axes.ravel(), features):
        for label, colour, name in [(0, TEAL, "Legitimate"), (1, CRIMSON, "Phishing")]:
            vals = df.loc[df[C.TARGET] == label, feature].clip(upper=df[feature].quantile(0.99))
            ax.hist(vals, bins=35, alpha=0.55, density=True, label=name, color=colour)
        ax.set_title(feature)
        ax.set_xlabel(feature)
        ax.set_ylabel("Density")
    axes.ravel()[0].legend(fontsize=7)
    fig.suptitle("Selected URL-feature distributions by class", fontweight="bold")
    _save(fig, path)


def feature_ranking_multi(ranking: pd.DataFrame, path: Path, top_n: int = 15) -> None:
    top = ranking.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, max(4, 0.3 * len(top))))
    y = np.arange(len(top))
    ax.barh(y - 0.22, top["mutual_info"] / max(top["mutual_info"].max(), 1e-9),
            0.22, label="Mutual information (scaled)", color=NAVY)
    ax.barh(y, top["chi2"] / max(top["chi2"].max(), 1e-9),
            0.22, label="Chi-square (scaled)", color=AMBER)
    ax.barh(y + 0.22, top["rf_importance"] / max(top["rf_importance"].max(), 1e-9),
            0.22, label="Random-forest importance (scaled)", color=CRIMSON)
    ax.set_yticks(y, top["feature"], fontsize=7)
    ax.set_xlabel("Normalised importance")
    ax.set_title(f"Top {len(top)} features across three ranking methods")
    ax.legend(fontsize=7)
    _save(fig, path)

