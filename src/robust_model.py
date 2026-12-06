"""Robust URL-only model training.

Why this module exists
----------------------
PhiUSIIL is strongly shape-biased: every legitimate URL is a bare
``https://www.<domain>`` homepage, while phishing URLs frequently carry a path
or query. A model trained naively therefore learns "a path means phishing" and
scores ordinary deep links such as ``https://www.paypal.com/`` as malicious.

The deployed model is trained with **benign deep-link augmentation**: legitimate
URLs are duplicated with harmless paths, query strings and trailing slashes.
The label stays legitimate, because appending a harmless path to a legitimate
domain does not make it phishing. This breaks the shortcut while keeping the
evaluation honest: the validation and test partitions are never augmented when
metrics are reported.

Only URL strings are used. Nothing is fetched or resolved.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import IsotonicRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from . import config as C
from . import evaluate

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import url_features as uf  # noqa: E402

BENIGN_SUFFIXES = [
    "/",
    "/about",
    "/products/12345",
    "/blog/how-to-stay-safe",
    "/search?q=shoes",
    "/account/settings",
    "/news/2024/update",
    "/help/contact",
    "/docs/getting-started",
    "/store/item-42?ref=home",
    "/wiki/Privacy_policy",
    "/support/ticket/8812",
]

PHISH_SEMANTIC_SUFFIXES = [
    "/secure/login",
    "/verify/account",
    "?id=92831&session=abc",
    "/update/billing",
    "/wp-admin/confirm",
]


def stratified_sample(
    df: pd.DataFrame, n: int, seed: int = C.SEED, target: str = C.TARGET
) -> pd.DataFrame:
    """Deterministic class-proportional sample without touching the test set."""
    if n >= len(df):
        return df.reset_index(drop=True)
    rng = np.random.RandomState(seed)
    parts = []
    for _, group in df.groupby(target):
        take = max(1, int(round(n * len(group) / len(df))))
        take = min(take, len(group))
        parts.append(group.sample(n=take, random_state=rng.randint(0, 2**31 - 1)))
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def augment_legitimate(
    df: pd.DataFrame, variants: int = 2, seed: int = C.SEED
) -> pd.DataFrame:
    """Return the original rows plus harmless deep-link variants of legit URLs.

    The original target labels are preserved. Augmented rows are marked in the
    ``augmentation`` column so they can be audited or removed.
    """
    base = df.copy()
    base["augmentation"] = "original"
    legit = base[base[C.TARGET] == 0].copy()
    rng = np.random.RandomState(seed)
    pieces = [base]
    for i in range(max(variants, 0)):
        extra = legit.copy()
        if i == 0:
            # Every legitimate URL also gets a trailing-slash variant. Without
            # this, a bare homepage with "/" can look like a phishing path even
            # though it is the same page.
            extra["URL"] = [str(u).rstrip("/") + "/" for u in extra["URL"]]
        else:
            picks = rng.randint(0, len(BENIGN_SUFFIXES), size=len(extra))
            extra["URL"] = [
                str(u).rstrip("/") + BENIGN_SUFFIXES[j] for u, j in zip(extra["URL"], picks)
            ]
        extra["augmentation"] = f"benign_deep_link_{i + 1}"
        pieces.append(extra)
    out = pd.concat(pieces, ignore_index=True)
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _feature_frame(urls) -> pd.DataFrame:
    return uf.features_table([str(u) for u in urls])


def build_bundle(
    train_df: pd.DataFrame,
    augment_variants: int = 2,
    text_sample_n: int = 80_000,
    seed: int = C.SEED,
) -> dict:
    """Train the feature model and the character n-gram text model.

    The feature model sees every original training row plus the augmented
    legitimate variants. The text model is fitted on a stratified sample of the
    same augmented pool to keep memory bounded. Both are fitted on training
    data only.
    """
    aug = augment_legitimate(train_df, variants=augment_variants, seed=seed)
    feature_names = list(uf.FEATURE_NAMES)

    X = _feature_frame(aug["URL"])
    y = aug[C.TARGET].to_numpy(dtype=np.int64)
    feature_model = HistGradientBoostingClassifier(
        max_iter=320,
        learning_rate=0.08,
        max_leaf_nodes=31,
        l2_regularization=0.5,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=seed,
    )
    feature_model.fit(X[feature_names], y)

    text_sample = stratified_sample(aug, text_sample_n, seed=seed)
    text_model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(3, 5),
                    max_features=120_000,
                    min_df=3,
                    sublinear_tf=True,
                ),
            ),
            (
                "lr",
                LogisticRegression(
                    C=3.0, max_iter=1000, solver="liblinear", random_state=seed
                ),
            ),
        ]
    )
    text_model.fit(text_sample["URL"].astype(str), text_sample[C.TARGET])

    # Use the recomputed feature matrix, not any stored columns: callers such as
    # the domain-grouped experiment pass raw frames without the derived block.
    legit_mask = aug[C.TARGET].to_numpy(dtype=np.int64) == 0
    legit_features = X.loc[legit_mask, feature_names]
    legit_median = {
        name: float(np.nanmedian(legit_features[name].to_numpy(dtype=float)))
        for name in feature_names
    }

    return {
        "use": "both",
        "feature_model": feature_model,
        "text_model": text_model,
        "feature_names": feature_names,
        "legit_median": legit_median,
        "sklearn_version": __import__("sklearn").__version__,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "training": {
            "original_rows": int(len(train_df)),
            "augmented_rows": int(len(aug)),
            "legit_augmentation_variants": int(augment_variants),
            "text_sample_rows": int(len(text_sample)),
            "feature_model_rows": int(len(aug)),
            "features": len(feature_names),
            "seed": int(seed),
            "method": "URL-only; legit deep-link augmentation on the training partition only",
        },
    }


def score_urls(urls, bundle) -> np.ndarray:
    """Raw ensemble score before calibration."""
    clone = dict(bundle)
    clone["calibrator"] = None
    return uf.predict_scores(urls, clone)


def calibrate_and_threshold(
    bundle: dict, val_df: pd.DataFrame, seed: int = C.SEED
) -> tuple[dict, float, dict, list[dict]]:
    """Fit isotonic calibration on validation, then choose the F2 threshold."""
    raw = score_urls(val_df["URL"].astype(str).tolist(), bundle)
    y = val_df[C.TARGET].to_numpy(dtype=int)
    calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    calibrator.fit(raw, y)
    bundle = dict(bundle)
    bundle["calibrator"] = calibrator
    scores = uf.predict_scores(val_df["URL"].astype(str).tolist(), bundle)
    threshold, table = evaluate.best_f2_threshold(y, scores)
    metrics = evaluate.compute_metrics(y, scores, threshold)
    bundle["threshold"] = float(threshold)
    bundle["calibration"] = {
        "method": "isotonic regression fitted on the validation partition",
        "validation_rows": int(len(val_df)),
    }
    return bundle, float(threshold), metrics, table


def save_bundle(bundle: dict, threshold: float, metadata: dict | None = None) -> None:
    C.MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, C.BUNDLE_PATH)
    joblib.dump(bundle, C.MODELS / "final_model.joblib")
    C.THRESHOLD_PATH.write_text(
        json.dumps(
            {
                "threshold": float(threshold),
                "policy": "maximise F2 (recall-weighted) on the validation partition",
                "calibrated": True,
                "calibration": bundle.get("calibration", {}),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    config = {
        "feature_names": bundle["feature_names"],
        "n_features": len(bundle["feature_names"]),
        "feature_source": "URL string only (no page visit)",
        "target": C.TARGET,
        "original_target": C.ORIGINAL_TARGET,
        "label_convention": "1 = phishing, 0 = legitimate (derived from label = 1 - is_phishing)",
        "model": "HistGradientBoosting feature model + character (3,5) TF-IDF LogisticRegression",
        "ensemble": "mean of the two calibrated probabilities",
        "augmentation": bundle.get("training", {}),
    }
    (C.MODELS / "feature_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    if metadata is not None:
        C.METADATA_PATH.write_text(
            json.dumps(metadata, indent=2, default=str), encoding="utf-8"
        )


def benign_deep_link(url: str, suffix: str | None = None) -> str:
    """Append a harmless path/query to a URL (used only for stress testing)."""
    suffix = suffix or BENIGN_SUFFIXES[2]
    return str(url).rstrip("/") + suffix


def host_only(url: str) -> str:
    """Keep scheme + host, drop path/query/fragment (used for stress testing)."""
    text = str(url)
    if "://" not in text:
        return text
    scheme, rest = text.split("://", 1)
    return scheme + "://" + rest.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]


def evaluate_shape_stress(
    bundle: dict,
    test_df: pd.DataFrame,
    threshold: float,
    max_per_class: int | None = None,
) -> dict:
    """Measure the two failure modes that matter for a URL-only product.

    * legitimate deep links must not be flagged merely because they have a path;
    * phishing domains must still be caught when the path is removed.

    These are stress tests built from held-out test URLs. They are reported
    separately and are never used for training. ``max_per_class`` caps the work
    for expensive comparison models while the deployed model uses every row.
    """
    legit = test_df[test_df[C.TARGET] == 0].reset_index(drop=True)
    phish = test_df[test_df[C.TARGET] == 1].reset_index(drop=True)
    if max_per_class is not None:
        legit = legit.sample(n=min(max_per_class, len(legit)), random_state=C.SEED).reset_index(drop=True)
        phish = phish.sample(n=min(max_per_class, len(phish)), random_state=C.SEED).reset_index(drop=True)

    legit_deep = [benign_deep_link(u, BENIGN_SUFFIXES[i % len(BENIGN_SUFFIXES)])
                  for i, u in enumerate(legit["URL"])]
    phish_host = [host_only(u) for u in phish["URL"]]

    scores = {
        "legit_original": uf.predict_scores(legit["URL"].astype(str).tolist(), bundle),
        "legit_deep_link": uf.predict_scores(legit_deep, bundle),
        "phish_original": uf.predict_scores(phish["URL"].astype(str).tolist(), bundle),
        "phish_host_only": uf.predict_scores(phish_host, bundle),
    }
    return {
        "threshold": float(threshold),
        "n_legitimate": int(len(legit)),
        "n_phishing": int(len(phish)),
        "legit_original_fpr": float((scores["legit_original"] >= threshold).mean()),
        "legit_deep_link_fpr": float((scores["legit_deep_link"] >= threshold).mean()),
        "phish_original_recall": float((scores["phish_original"] >= threshold).mean()),
        "phish_host_only_recall": float((scores["phish_host_only"] >= threshold).mean()),
        "legit_deep_link_mean_score": float(scores["legit_deep_link"].mean()),
        "phish_host_only_mean_score": float(scores["phish_host_only"].mean()),
        "note": (
            "Synthetic stress test on held-out test rows. Legit deep links append a "
            "harmless path; phishing host-only rows remove the path/query. Never used "
            "for training or threshold selection."
        ),
    }
