"""Final, reproducible PhishGuard experiment pipeline.

This replaces the earlier shortcut-sensitive run. It trains a *robust* URL-only
model with benign deep-link augmentation, freezes the threshold on validation,
evaluates the test partition once, and records every research-question result.

Run with::

    python scripts/run_pipeline.py

The pipeline never opens a URL. It reads only the frozen CSV/parquet artefacts.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from . import config as C
from . import data_loader, evaluate, feature_engineering, feature_selection, plots, preprocessing
from . import robust_model as R
from . import train as trainer
from .adversarial import evaluate_robustness
from .clustering import run_kmeans

import sys

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
import url_features as uf  # noqa: E402


def _json_default(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    return str(obj)


def _write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_json_default), encoding="utf-8")


def _features(df: pd.DataFrame) -> pd.DataFrame:
    return uf.features_table(df["URL"].astype(str).tolist())


def _score(df: pd.DataFrame, bundle: dict) -> np.ndarray:
    return uf.predict_scores(df["URL"].astype(str).tolist(), bundle)


def _metrics(df: pd.DataFrame, scores: np.ndarray, threshold: float) -> dict:
    return evaluate.compute_metrics(df[C.TARGET].to_numpy(), scores, threshold)


# --------------------------------------------------------------------------- #
# Phase 2-5: data quality, EDA, statistical tests
# --------------------------------------------------------------------------- #
def _stats_tests(train: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rows = []
    for feature in [
        "URLLength", "DomainLength", "path_length", "num_digits", "num_slashes",
        "num_subdomains", "num_suspicious_words", "entropy", "special_ratio",
        "host_entropy", "num_hyphens_in_host", "digit_ratio",
    ]:
        if feature not in train.columns:
            continue
        a = train.loc[train[C.TARGET] == 1, feature].to_numpy(dtype=float)
        b = train.loc[train[C.TARGET] == 0, feature].to_numpy(dtype=float)
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        delta = (2.0 * u) / (len(a) * len(b)) - 1.0
        effect = "negligible"
        if abs(delta) >= 0.147:
            effect = "small"
        if abs(delta) >= 0.33:
            effect = "medium"
        if abs(delta) >= 0.474:
            effect = "large"
        rows.append({
            "feature": feature,
            "n_phishing": int(len(a)),
            "n_legitimate": int(len(b)),
            "median_phishing": float(np.median(a)),
            "median_legitimate": float(np.median(b)),
            "mann_whitney_u": float(u),
            "p_value": float(p),
            "cliffs_delta": float(delta),
            "effect_size": effect,
        })
    table = pd.DataFrame(rows)
    ct = pd.crosstab(train["is_https"], train[C.TARGET])
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    n = ct.to_numpy().sum()
    cramers_v = float(np.sqrt(chi2 / (n * (min(ct.shape) - 1))))
    payload = {
        "test": "Mann-Whitney U (two-sided, asymptotic) on the training partition",
        "features": rows,
        "chi_square_https_vs_class": {
            "contingency": ct.to_dict(),
            "chi2": float(chi2),
            "dof": int(dof),
            "p_value": float(p),
            "cramers_v": cramers_v,
        },
    }
    return table, payload


def run_data_quality_and_eda(splits: dict[str, pd.DataFrame]) -> dict:
    print("[1/10] data quality, EDA, statistical tests")
    raw_path = C.RAW / "PhiUSIIL_Phishing_URL_Dataset.csv"
    cleaned = pd.read_parquet(C.PROCESSED / "phiusil_clean.parquet")
    if C.TARGET not in cleaned.columns:
        cleaned = preprocessing.derive_target(cleaned)

    raw = pd.read_csv(raw_path) if raw_path.exists() else None
    raw_quality = None
    if raw is not None:
        grouped = raw.groupby("URL")["label"].nunique()
        raw_quality = {
            "rows": int(len(raw)),
            "columns": int(raw.shape[1]),
            "missing_values": int(raw.isna().sum().sum()),
            "duplicate_url_rows": int(raw["URL"].duplicated().sum()),
            "conflicting_label_urls": int((grouped > 1).sum()),
            "class_counts_label": {str(k): int(v) for k, v in raw["label"].value_counts().items()},
        }

    report = {
        "split_validation": data_loader.validate_splits(splits),
        "raw_dataset": raw_quality,
        "cleaned_dataset": preprocessing.data_quality_report(cleaned),
        "cleaning_policy": [
            "Derive is_phishing = 1 - label; label is never overwritten.",
            "Drop URLs that carry more than one original label (none found).",
            "Drop exact duplicate URLs, keeping the first occurrence.",
            "Missing/infinite values are checked; the source has none.",
            "Cleaning is performed before the train/validation/test split.",
        ],
    }
    _write_json(report, C.METRICS / "data_quality.json")

    summary = data_loader.split_summary(splits)
    summary.to_csv(C.TABLES / "split_summary.csv", index=False)

    train = splits["train"]
    plots.class_distribution(train, C.FIGURES / "class_distribution.png")
    plots.url_length_hist(train, C.FIGURES / "url_length_by_class.png")
    plots.url_length_box(train, C.FIGURES / "url_length_box.png")
    plots.missing_values_plot(raw if raw is not None else train, C.FIGURES / "missing_values.png")
    plots.duplicate_analysis(raw if raw is not None else train, C.FIGURES / "duplicate_analysis.png")
    plots.https_by_class(train, C.FIGURES / "https_by_class.png")
    plots.special_char_rates(train, C.FIGURES / "special_char_rates.png")
    plots.feature_distributions(train, C.FIGURES / "feature_distributions.png")

    variance = train[C.URL_DERIVED].var().sort_values(ascending=False)
    plots.correlation_heatmap(train, variance.head(18).index.tolist(), C.FIGURES / "feature_correlation.png")

    feature_engineering.feature_matrix_summary(train, C.URL_DERIVED).to_csv(
        C.TABLES / "url_feature_summary.csv"
    )
    tests, payload = _stats_tests(train)
    tests.to_csv(C.TABLES / "statistical_tests.csv", index=False)
    _write_json(payload, C.METRICS / "statistical_tests.json")

    # domain / IP / token summaries
    rows = []
    for name, group in train.groupby(C.TARGET):
        rows.append({
            "class": "phishing" if name == 1 else "legitimate",
            "n": int(len(group)),
            "share_with_path": float(group["has_path"].mean()),
            "share_https": float(group["is_https"].mean()),
            "share_www": float(group["has_www"].mean()),
            "share_ip": float(group["is_ip"].mean()),
            "share_shortener": float(group["is_shortener"].mean()),
            "mean_suspicious_words": float(group["num_suspicious_words"].mean()),
            "mean_subdomains": float(group["num_subdomains"].mean()),
            "mean_url_length": float(group["url_length"].mean()),
        })
    pd.DataFrame(rows).to_csv(C.TABLES / "url_characteristics_by_class.csv", index=False)
    return report


# --------------------------------------------------------------------------- #
# Phase 6: feature ranking
# --------------------------------------------------------------------------- #
def run_feature_ranking(train: pd.DataFrame, sample_n: int = 80_000) -> pd.DataFrame:
    print("[2/10] feature ranking on augmented training sample")
    aug = R.augment_legitimate(train, variants=2, seed=C.SEED)
    sample = R.stratified_sample(aug, sample_n, seed=C.SEED)
    frame = _features(sample)
    y = sample[C.TARGET].to_numpy()
    ranking = feature_selection.rank_features(frame.to_numpy(dtype=float), y, list(frame.columns))
    ranking.to_csv(C.TABLES / "feature_ranking.csv", index=False)
    plots.feature_importance_bar(ranking, C.FIGURES / "feature_importance.png")
    plots.feature_ranking_multi(ranking, C.FIGURES / "feature_ranking_methods.png")
    _write_json(
        {
            "method": "mutual information, chi-square and random-forest importance on augmented training sample",
            "n_rows": int(len(sample)),
            "ranking": ranking.to_dict(orient="records"),
        },
        C.METRICS / "feature_ranking.json",
    )
    return ranking


# --------------------------------------------------------------------------- #
# Phase 9: RQ1
# --------------------------------------------------------------------------- #
def run_rq1(train: pd.DataFrame, val: pd.DataFrame, ranking: pd.DataFrame, sample_n: int = 80_000) -> pd.DataFrame:
    print("[3/10] RQ1: feature-count experiment")
    aug = R.augment_legitimate(train, variants=2, seed=C.SEED)
    sample = R.stratified_sample(aug, sample_n, seed=C.SEED)
    y_val = val[C.TARGET].to_numpy()
    legit_val = val[val[C.TARGET] == 0].reset_index(drop=True)
    phish_val = val[val[C.TARGET] == 1].reset_index(drop=True)
    legit_deep = [R.benign_deep_link(u, R.BENIGN_SUFFIXES[i % len(R.BENIGN_SUFFIXES)])
                  for i, u in enumerate(legit_val["URL"])]
    phish_host = [R.host_only(u) for u in phish_val["URL"]]

    # Extract the feature table once per frame; selecting columns repeatedly is
    # cheap, re-parsing 80k URLs for every k is not.
    train_frame = _features(sample)
    val_frame = _features(val)
    deep_frame = _features(pd.DataFrame({"URL": legit_deep}))
    host_frame = _features(pd.DataFrame({"URL": phish_host}))

    rows = []
    for k in [5, 10, 15, 20, 30, len(uf.FEATURE_NAMES)]:
        feats = ranking["feature"].head(k).tolist()
        Xtr = train_frame[feats].to_numpy(dtype=float)
        Xva = val_frame[feats].to_numpy(dtype=float)
        model = HistGradientBoostingClassifier(
            max_iter=220, learning_rate=0.08, max_leaf_nodes=31,
            early_stopping=True, validation_fraction=0.1, random_state=C.SEED,
        )
        start = time.perf_counter()
        model.fit(Xtr, sample[C.TARGET].to_numpy())
        fit_s = time.perf_counter() - start
        scores = model.predict_proba(Xva)[:, 1]
        thr, _ = evaluate.best_f2_threshold(y_val, scores)
        m = evaluate.compute_metrics(y_val, scores, thr)
        m05 = evaluate.compute_metrics(y_val, scores, 0.5)
        deep_scores = model.predict_proba(deep_frame[feats].to_numpy(dtype=float))[:, 1]
        host_scores = model.predict_proba(host_frame[feats].to_numpy(dtype=float))[:, 1]
        rows.append({
            "k": k,
            "features": ", ".join(feats),
            "roc_auc": m["roc_auc"],
            "pr_auc": m["pr_auc"],
            "precision_at_0.5": m05["precision"],
            "recall_at_0.5": m05["recall"],
            "f1_at_0.5": m05["f1"],
            "precision_tuned": m["precision"],
            "recall_tuned": m["recall"],
            "f1_tuned": m["f1"],
            "threshold": thr,
            "deep_link_fpr": float((deep_scores >= thr).mean()),
            "host_only_recall": float((host_scores >= thr).mean()),
            "fit_seconds": fit_s,
        })
        print(f"    k={k:2d} AUC={m['roc_auc']:.5f} recall={m['recall']:.4f} deepFPR={rows[-1]['deep_link_fpr']:.4f}")
    frame = pd.DataFrame(rows)
    frame.to_csv(C.TABLES / "rq1_feature_count.csv", index=False)
    plots.feature_count_curve(frame, C.FIGURES / "rq1_feature_count.png")
    full_auc = float(frame.loc[frame["k"] == len(uf.FEATURE_NAMES), "roc_auc"].iloc[0])
    small = frame.loc[frame["k"] == 5].iloc[0]
    close = frame.loc[frame["roc_auc"] >= full_auc - 0.002]
    smallest_close = int(close["k"].min()) if not close.empty else int(frame["k"].iloc[-1])
    answer = (
        f"Five features reach ROC-AUC {small['roc_auc']:.4f}; "
        f"{smallest_close} features come within 0.002 AUC of the full "
        f"{len(uf.FEATURE_NAMES)}-feature model ({full_auc:.4f}). "
        "The top features are dominated by URL shape and domain composition, "
        "which is why the deployed model adds benign deep-link augmentation and "
        "reports robust stress metrics alongside standard metrics."
    )
    _write_json(
        {
            "question": "How few features are needed to detect phishing well, and which matter most?",
            "table": frame.to_dict(orient="records"),
            "top_10_features": ranking["feature"].head(10).tolist(),
            "answer": answer,
        },
        C.RQ / "rq1_feature_efficiency.json",
    )
    return frame


# --------------------------------------------------------------------------- #
# Phase 8: model comparison and tuning
# --------------------------------------------------------------------------- #
def run_model_comparison(train: pd.DataFrame, sample_n: int = 30_000, folds: int = 5) -> pd.DataFrame:
    print(f"[4/10] model comparison ({folds}-fold CV on {sample_n:,} training rows)")
    sample = R.stratified_sample(train, sample_n, seed=C.SEED)
    X = _features(sample).to_numpy(dtype=float)
    y = sample[C.TARGET].to_numpy()
    names = [
        "decision_tree", "naive_bayes", "logistic_regression", "random_forest",
        "gradient_boosting", "hist_gradient_boosting", "xgboost", "svm",
    ]
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=C.SEED)
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
    }
    rows = []
    for name in names:
        try:
            model = trainer.build_model(name)
            # SVM is deliberately evaluated on a smaller stratified sample.
            n = 15_000 if name == "svm" else len(y)
            if n < len(y):
                Xs, _, ys, _ = train_test_split(X, y, train_size=n, stratify=y, random_state=C.SEED)
            else:
                Xs, ys = X, y
            res = cross_validate(
                model, Xs, ys, cv=cv, scoring=scoring, n_jobs=1, error_score="raise"
            )
            rows.append({
                "model": name,
                "folds": folds,
                "train_rows": int(len(ys)),
                "roc_auc": float(np.mean(res["test_roc_auc"])),
                "roc_auc_std": float(np.std(res["test_roc_auc"])),
                "pr_auc": float(np.mean(res["test_pr_auc"])),
                "precision": float(np.mean(res["test_precision"])),
                "recall": float(np.mean(res["test_recall"])),
                "f1": float(np.mean(res["test_f1"])),
                "fit_seconds": float(np.mean(res["fit_time"])),
                "score_seconds": float(np.mean(res["score_time"])),
            })
            print(f"    {name:24s} done")
        except Exception as exc:
            print(f"    {name:24s} skipped ({exc})")
    frame = pd.DataFrame(rows).sort_values("roc_auc", ascending=False)
    frame.to_csv(C.TABLES / "model_comparison.csv", index=False)
    plots.grouped_bar(
        frame, "model", ["roc_auc", "recall", "precision"],
        f"Model comparison ({folds}-fold CV, URL-only features)", "Score",
        C.FIGURES / "model_comparison.png",
    )
    return frame


def run_tuning(train: pd.DataFrame, sample_n: int = 25_000) -> dict:
    print("[5/10] randomised hyperparameter search")
    sample = R.stratified_sample(train, sample_n, seed=C.SEED)
    X = _features(sample).to_numpy(dtype=float)
    y = sample[C.TARGET].to_numpy()
    space = {
        "learning_rate": [0.04, 0.06, 0.08, 0.12],
        "max_iter": [180, 250, 350],
        "max_leaf_nodes": [15, 31, 63],
        "l2_regularization": [0.0, 0.5, 1.0, 2.0],
        "min_samples_leaf": [10, 20, 40],
    }
    search = RandomizedSearchCV(
        HistGradientBoostingClassifier(early_stopping=True, validation_fraction=0.1, random_state=C.SEED),
        space, n_iter=12, scoring="roc_auc", cv=3, random_state=C.SEED, n_jobs=1, refit=True,
    )
    search.fit(X, y)
    table = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    table.to_csv(C.TABLES / "randomized_search.csv", index=False)
    payload = {
        "best_params": search.best_params_,
        "best_cv_roc_auc": float(search.best_score_),
        "n_iter": 12,
        "sample_rows": int(len(sample)),
    }
    _write_json(payload, C.METRICS / "tuning_summary.json")
    return payload


def run_text_models(train: pd.DataFrame, val: pd.DataFrame, sample_n: int = 60_000) -> pd.DataFrame:
    print("[6/10] character TF-IDF and combined text models")
    aug = R.augment_legitimate(train, variants=2, seed=C.SEED)
    sample = R.stratified_sample(aug, sample_n, seed=C.SEED)
    y_tr = sample[C.TARGET].to_numpy()
    y_va = val[C.TARGET].to_numpy()
    urls_tr = sample["URL"].astype(str).tolist()
    urls_va = val["URL"].astype(str).tolist()
    rows = []
    # A single character range keeps the comparison focused and the run time
    # reasonable; (3,5) is also the range used by the deployed text model.
    for ngram in [(3, 5)]:
        for name, clf in [
            ("logistic_regression", LogisticRegression(C=3.0, max_iter=1000, solver="liblinear", random_state=C.SEED)),
            ("linear_svm", LinearSVC(C=0.5, random_state=C.SEED, max_iter=5000)),
        ]:
            pipe = Pipeline([
                ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=ngram, max_features=120_000, min_df=3, sublinear_tf=True)),
                ("clf", clf),
            ])
            start = time.perf_counter()
            pipe.fit(urls_tr, y_tr)
            fit_s = time.perf_counter() - start
            scores = trainer.predict_scores(pipe, urls_va)
            thr, _ = evaluate.best_f2_threshold(y_va, scores)
            m = evaluate.compute_metrics(y_va, scores, thr)
            rows.append({
                "model": f"char TF-IDF {ngram} + {name}",
                "ngram": str(ngram),
                "classifier": name,
                "train_rows": int(len(sample)),
                "roc_auc": m["roc_auc"],
                "pr_auc": m["pr_auc"],
                "recall": m["recall"],
                "precision": m["precision"],
                "f1": m["f1"],
                "threshold": thr,
                "fit_seconds": fit_s,
            })
            print(f"    {name} {ngram} AUC={m['roc_auc']:.5f}")
    # combined handcrafted + char text
    vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=120_000, min_df=3, sublinear_tf=True)
    A = vec.fit_transform(urls_tr)
    B = vec.transform(urls_va)
    sc = StandardScaler()
    Ftr = sc.fit_transform(_features(sample))
    Fva = sc.transform(_features(val))
    start = time.perf_counter()
    clf = LogisticRegression(C=3.0, max_iter=1000, solver="liblinear", random_state=C.SEED)
    clf.fit(hstack([A, csr_matrix(Ftr)]).tocsr(), y_tr)
    fit_s = time.perf_counter() - start
    scores = clf.predict_proba(hstack([B, csr_matrix(Fva)]).tocsr())[:, 1]
    thr, _ = evaluate.best_f2_threshold(y_va, scores)
    m = evaluate.compute_metrics(y_va, scores, thr)
    rows.append({
        "model": "combined 45 URL features + char TF-IDF (3,5) + logistic regression",
        "ngram": "(3, 5)", "classifier": "combined_logistic_regression",
        "train_rows": int(len(sample)), "roc_auc": m["roc_auc"], "pr_auc": m["pr_auc"],
        "recall": m["recall"], "precision": m["precision"], "f1": m["f1"],
        "threshold": thr, "fit_seconds": fit_s,
    })
    frame = pd.DataFrame(rows)
    frame.to_csv(C.TABLES / "text_model_comparison.csv", index=False)
    return frame


# --------------------------------------------------------------------------- #
# Phase 10: RQ2
# --------------------------------------------------------------------------- #
def _fit_numeric(train, val, test, features, name):
    Xtr = train[features].to_numpy(dtype=float)
    Xva = val[features].to_numpy(dtype=float)
    Xte = test[features].to_numpy(dtype=float)
    model = trainer.build_model("hist_gradient_boosting")
    model, val_scores, fit_s, _ = trainer.fit_predict(model, Xtr, train[C.TARGET].to_numpy(), Xva)
    thr, _ = evaluate.best_f2_threshold(val[C.TARGET].to_numpy(), val_scores)
    val_m = evaluate.compute_metrics(val[C.TARGET].to_numpy(), val_scores, thr)
    test_scores = trainer.predict_scores(model, Xte)
    test_m = evaluate.compute_metrics(test[C.TARGET].to_numpy(), test_scores, thr)
    return {
        "model": name,
        "n_features": len(features),
        "val_roc_auc": val_m["roc_auc"],
        "val_pr_auc": val_m["pr_auc"],
        "threshold": thr,
        "test_roc_auc": test_m["roc_auc"],
        "test_pr_auc": test_m["pr_auc"],
        "test_precision": test_m["precision"],
        "test_recall": test_m["recall"],
        "test_f1": test_m["f1"],
        "test_missed_per_1000": test_m["missed_phish_per_1000"],
        "test_false_alarms_per_1000": test_m["false_alarms_per_1000"],
        "fit_seconds": fit_s,
    }


def run_rq2(splits, standard_bundle, robust_bundle, std_val, rob_val, std_test, rob_test) -> pd.DataFrame:
    print("[7/10] RQ2: URL-only vs page-content vs leakage-controlled")
    train, val, test = splits["train"], splits["val"], splits["test"]
    rows = [
        _fit_numeric(train, val, test, C.URL_DERIVED, "Model A: URL-only numeric (45 features)"),
        _fit_numeric(train, val, test, C.FULL_FEATURES, "Model B: full (page-content + URL)"),
        _fit_numeric(train, val, test, C.LEAKAGE_CONTROLLED, "Model C: leakage-controlled"),
    ]
    rows.append({
        "model": "Model D: standard URL-text ensemble (no augmentation)",
        "n_features": len(standard_bundle["feature_names"]),
        "val_roc_auc": std_val["roc_auc"],
        "val_pr_auc": std_val["pr_auc"],
        "threshold": std_test["threshold"],
        "test_roc_auc": std_test["roc_auc"],
        "test_pr_auc": std_test["pr_auc"],
        "test_precision": std_test["precision"],
        "test_recall": std_test["recall"],
        "test_f1": std_test["f1"],
        "test_missed_per_1000": std_test["missed_phish_per_1000"],
        "test_false_alarms_per_1000": std_test["false_alarms_per_1000"],
        "fit_seconds": 0.0,
    })
    rows.append({
        "model": "Model E: robust URL-text ensemble (deployed)",
        "n_features": len(robust_bundle["feature_names"]),
        "val_roc_auc": rob_val["roc_auc"],
        "val_pr_auc": rob_val["pr_auc"],
        "threshold": rob_test["threshold"],
        "test_roc_auc": rob_test["roc_auc"],
        "test_pr_auc": rob_test["pr_auc"],
        "test_precision": rob_test["precision"],
        "test_recall": rob_test["recall"],
        "test_f1": rob_test["f1"],
        "test_missed_per_1000": rob_test["missed_phish_per_1000"],
        "test_false_alarms_per_1000": rob_test["false_alarms_per_1000"],
        "fit_seconds": 0.0,
    })
    frame = pd.DataFrame(rows)
    frame.to_csv(C.TABLES / "rq2_model_comparison.csv", index=False)
    plots.grouped_bar(
        frame, "model", ["test_roc_auc", "test_recall", "test_precision", "test_pr_auc"],
        "RQ2: URL-only vs page-content vs leakage-controlled", "Test score",
        C.FIGURES / "rq2_comparison.png",
    )
    page_row = frame.loc[frame["model"].str.startswith("Model B")].iloc[0]
    robust_row = frame.loc[frame["model"].str.startswith("Model E")].iloc[0]
    answer = (
        f"The page-content model reaches test ROC-AUC {page_row['test_roc_auc']:.5f} "
        f"versus {robust_row['test_roc_auc']:.5f} for the deployed URL-only ensemble. "
        "Page-content features are collected after visiting the page and include strong "
        "post-visit signals, so they are unavailable to a pre-visit detector. The URL-only "
        "model is weaker on this benchmark but requires no network access; the models are "
        "not claimed to be equivalent."
    )
    _write_json(
        {
            "question": "Can a URL-only model match a model that also uses page-content features?",
            "comparison": frame.to_dict(orient="records"),
            "answer": answer,
        },
        C.RQ / "rq2_url_only_vs_page_content.json",
    )
    return frame


# --------------------------------------------------------------------------- #
# Phase 13: final model + metadata
# --------------------------------------------------------------------------- #
def _train_standard(train, val):
    bundle = R.build_bundle(train, augment_variants=0, text_sample_n=60_000, seed=C.SEED)
    return R.calibrate_and_threshold(bundle, val)


def _train_robust(train, val):
    bundle = R.build_bundle(train, augment_variants=2, text_sample_n=80_000, seed=C.SEED)
    return R.calibrate_and_threshold(bundle, val)


def run_final_model(splits):
    print("[8/10] final standard + robust models")
    train, val, test = splits["train"], splits["val"], splits["test"]
    std_bundle, std_thr, std_val, _ = _train_standard(train, val)
    rob_bundle, rob_thr, rob_val, _ = _train_robust(train, val)

    std_test_scores = _score(test, std_bundle)
    rob_test_scores = _score(test, rob_bundle)
    std_test = _metrics(test, std_test_scores, std_thr)
    rob_test = _metrics(test, rob_test_scores, rob_thr)

    std_stress = R.evaluate_shape_stress(std_bundle, test, std_thr, max_per_class=5_000)
    rob_stress = R.evaluate_shape_stress(rob_bundle, test, rob_thr)

    evaluate.save_metrics(std_val, C.METRICS / "standard_validation_metrics.json")
    evaluate.save_metrics(std_test, C.METRICS / "standard_test_metrics.json")
    evaluate.save_metrics(rob_val, C.METRICS / "final_validation_metrics.json")
    evaluate.save_metrics(rob_test, C.METRICS / "final_test_metrics.json")
    _write_json(std_stress, C.METRICS / "standard_shape_stress.json")
    _write_json(rob_stress, C.METRICS / "final_shape_stress.json")

    evaluate.plot_confusion_roc(
        test[C.TARGET].to_numpy(), rob_test_scores, rob_thr,
        "Robust URL-only ensemble - held-out test", C.FIGURES / "final_confusion_roc.png",
    )
    evaluate.plot_precision_recall(
        test[C.TARGET].to_numpy(), rob_test_scores,
        "Robust URL-only ensemble - precision/recall", C.FIGURES / "final_precision_recall.png",
    )
    # reliability curve on validation and test
    evaluate.plot_reliability(
        val[C.TARGET].to_numpy(), _score(val, rob_bundle),
        "Calibration on validation", C.FIGURES / "calibration_validation.png",
    )
    evaluate.plot_reliability(
        test[C.TARGET].to_numpy(), rob_test_scores,
        "Calibration on held-out test", C.FIGURES / "calibration_test.png",
    )

    metadata = {
        "project": "PhishGuard - Phishing URL Miner",
        "course": "DS-311 Data Mining",
        "group": "Group 4",
        "selected_model": "Robust URL-text ensemble (45 URL features + char 3-5 TF-IDF)",
        "selection_rule": "validation PR-AUC/F2 threshold; held-out test evaluated once",
        "threshold": rob_thr,
        "n_features": len(rob_bundle["feature_names"]),
        "features": rob_bundle["feature_names"],
        "calibration": rob_bundle.get("calibration"),
        "augmentation": rob_bundle.get("training"),
        "data": {
            "source": "PhiUSIIL Phishing URL Dataset, UCI ID 967, CC BY 4.0",
            "clean_rows": int(sum(len(x) for x in splits.values())),
            "train_rows": int(len(train)),
            "val_rows": int(len(val)),
            "test_rows": int(len(test)),
            "seed": C.SEED,
        },
        "validation": rob_val,
        "test": rob_test,
        "shape_stress": rob_stress,
        "standard_model": {"validation": std_val, "test": std_test, "shape_stress": std_stress},
        "safety": {
            "url_text_only": True,
            "network_requests": False,
            "active_links_rendered": False,
            "opens_submitted_url": False,
        },
        "limitations": [
            "PhiUSIIL legitimate URLs are overwhelmingly bare homepages; benign deep-link augmentation mitigates but does not remove this bias.",
            "HTTPS and URL shape remain strong correlates in this benchmark.",
            "A low score is not proof that a site is safe.",
        ],
    }
    R.save_bundle(rob_bundle, rob_thr, metadata)
    joblib.dump(std_bundle, C.MODELS / "standard_bundle.joblib")
    _write_json(
        {
            "threshold": float(std_thr),
            "policy": "maximise F2 (recall-weighted) on the validation partition",
            "calibrated": True,
            "calibration": std_bundle.get("calibration"),
            "note": "Diagnostic comparison model; not loaded by the deployed app.",
        },
        C.MODELS / "threshold_standard.json",
    )
    return std_bundle, rob_bundle, std_val, rob_val, std_test, rob_test, std_stress, rob_stress


# --------------------------------------------------------------------------- #
# Phase 11: RQ3
# --------------------------------------------------------------------------- #
def run_rq3(splits, robust_bundle, standard_bundle, threshold):
    print("[9/10] RQ3: adversarial robustness")
    test = splits["test"]
    phish = test.loc[test[C.TARGET] == 1, "URL"].astype(str).tolist()
    legit = test.loc[test[C.TARGET] == 0, "URL"].astype(str).tolist()
    summary, examples = evaluate_robustness(
        robust_bundle, phish, legit, threshold=threshold, n_phish=2000, n_legit=1500
    )
    summary.to_csv(C.TABLES / "rq3_adversarial_robustness.csv", index=False)
    examples.to_csv(C.TABLES / "rq3_adversarial_examples.csv", index=False)
    plots.adversarial_bar(summary, C.FIGURES / "rq3_adversarial.png")

    std_summary, _ = evaluate_robustness(
        standard_bundle, phish, legit, threshold=float(standard_bundle.get("threshold", threshold)),
        n_phish=1000, n_legit=800,
    )
    std_summary.to_csv(C.TABLES / "rq3_adversarial_standard.csv", index=False)

    cue_adding = summary[summary["family"] == "cue-adding"]
    cue_reducing = summary[summary["family"] == "cue-reducing"]
    worst = summary.iloc[0]
    legit_rows = summary[summary["legit_applicable"].astype(bool)]
    all_legit_fpr = legit_rows["legit_modified_fpr"].dropna()
    answer = (
        f"Across {len(cue_adding)} cue-adding edits, mean phishing recall is "
        f"{cue_adding['modified_recall'].mean():.4f}; the weakest single edit is "
        f"'{worst['transformation']}' at {worst['modified_recall']:.4f}. "
        f"Cue-reducing edits average {cue_reducing['modified_recall'].mean():.4f}, "
        "but scheme changes and host changes may not preserve reachability, so they are "
        "reported separately in the semantics column. "
        f"On harmless path/query edits to legitimate URLs, false-positive rate ranges "
        f"from {all_legit_fpr.min():.4f} to {all_legit_fpr.max():.4f} across the "
        "applicable transformations."
    )
    _write_json(
        {
            "question": "How robust is PhishGuard against semantics-preserving URL edits?",
            "threshold": threshold,
            "table": summary.to_dict(orient="records"),
            "mean_modified_recall": float(summary["modified_recall"].mean()),
            "cue_adding_mean_recall": float(cue_adding["modified_recall"].mean()),
            "cue_reducing_mean_recall": float(cue_reducing["modified_recall"].mean()),
            "worst_transformation": worst["transformation"],
            "worst_recall": float(worst["modified_recall"]),
            "standard_model_table": std_summary.to_dict(orient="records"),
            "answer": answer,
            "note": (
                "All transformations keep the registered domain. Some cue-reducing edits "
                "(scheme/sub-domain changes) may not preserve reachability; this is recorded "
                "in the semantics column."
            ),
        },
        C.RQ / "rq3_adversarial_robustness.json",
    )
    return summary


# --------------------------------------------------------------------------- #
# Phase 12: clustering
# --------------------------------------------------------------------------- #
def run_clustering(splits, sample_n: int = 15_000) -> dict:
    print("[10/10] K-means clustering of phishing URLs")
    train = splits["train"]
    phish = train.loc[train[C.TARGET] == 1].reset_index(drop=True)
    phish = R.stratified_sample(phish.assign(_one=1), sample_n, seed=C.SEED)
    result = run_kmeans(phish)
    result["choice"].to_csv(C.TABLES / "kmeans_k_choice.csv", index=False)
    result["profiles"].to_csv(C.TABLES / "cluster_profiles.csv", index=False)
    plots.cluster_pca(result["pca"], C.FIGURES / "clusters_pca.png")
    plots.elbow_plot(result["choice"], C.FIGURES / "kmeans_elbow.png")
    _write_json(
        {
            "best_k": result["best_k"],
            "explained_variance": result["explained_variance"],
            "choice": result["choice"].to_dict(orient="records"),
            "note": "Exploratory groupings, not ground-truth phishing categories.",
        },
        C.RQ / "clustering_summary.json",
    )
    return result


# --------------------------------------------------------------------------- #
# Domain-grouped generalisation
# --------------------------------------------------------------------------- #
def run_domain_grouped(seed: int = C.SEED) -> dict | None:
    """Train and test on disjoint registered domains."""
    group_path = C.SPLITS / "group_split_indices.csv"
    clean_path = C.PROCESSED / "phiusil_clean.parquet"
    if not group_path.exists() or not clean_path.exists():
        return None
    print("[+] domain-grouped generalisation experiment")
    clean = pd.read_parquet(clean_path).reset_index(names="row_id")
    gmap = pd.read_csv(group_path)[["row_id", "split"]]
    df = clean.merge(gmap, on="row_id", how="left")
    frames = {name: df[df["split"] == name].reset_index(drop=True) for name in ("train", "val", "test")}
    if any(len(v) == 0 for v in frames.values()):
        return None
    bundle, thr, val_m, _ = R.calibrate_and_threshold(
        R.build_bundle(frames["train"], augment_variants=2, text_sample_n=60_000, seed=seed),
        frames["val"],
    )
    test_scores = _score(frames["test"], bundle)
    test_m = _metrics(frames["test"], test_scores, thr)
    stress = R.evaluate_shape_stress(bundle, frames["test"], thr, max_per_class=5_000)
    payload = {
        "protocol": "registered-domain-disjoint 70/15/15 split",
        "n_train": int(len(frames["train"])),
        "n_val": int(len(frames["val"])),
        "n_test": int(len(frames["test"])),
        "phishing_rate": {k: float(v[C.TARGET].mean()) for k, v in frames.items()},
        "threshold": float(thr),
        "validation": val_m,
        "test": test_m,
        "shape_stress": stress,
    }
    _write_json(payload, C.METRICS / "domain_grouped_metrics.json")
    pd.DataFrame([{
        "protocol": "domain-grouped",
        "train_rows": len(frames["train"]),
        "val_rows": len(frames["val"]),
        "test_rows": len(frames["test"]),
        "threshold": thr,
        "test_roc_auc": test_m["roc_auc"],
        "test_pr_auc": test_m["pr_auc"],
        "test_precision": test_m["precision"],
        "test_recall": test_m["recall"],
        "test_f1": test_m["f1"],
        "deep_link_fpr": stress["legit_deep_link_fpr"],
        "host_only_recall": stress["phish_host_only_recall"],
    }]).to_csv(C.TABLES / "domain_grouped_comparison.csv", index=False)
    return payload


# --------------------------------------------------------------------------- #
# Orchestrator
# --------------------------------------------------------------------------- #
def run_all(
    cv_sample: int = 30_000,
    ranking_sample: int = 80_000,
    rq1_sample: int = 80_000,
    cluster_sample: int = 15_000,
    skip_cv: bool = False,
    skip_domain_grouped: bool = False,
) -> dict:
    start = time.perf_counter()
    splits = data_loader.load_splits()
    quality = run_data_quality_and_eda(splits)
    ranking = run_feature_ranking(splits["train"], ranking_sample)

    comparison = None if skip_cv else run_model_comparison(splits["train"], cv_sample, folds=5)
    tuning = None if skip_cv else run_tuning(splits["train"])
    text_models = run_text_models(splits["train"], splits["val"])
    rq1 = run_rq1(splits["train"], splits["val"], ranking, rq1_sample)

    std_bundle, rob_bundle, std_val, rob_val, std_test, rob_test, std_stress, rob_stress = run_final_model(splits)
    rq2 = run_rq2(splits, std_bundle, rob_bundle, std_val, rob_val, std_test, rob_test)
    rq3 = run_rq3(splits, rob_bundle, std_bundle, rob_test["threshold"])
    clusters = run_clustering(splits, cluster_sample)
    domain_grouped = None if skip_domain_grouped else run_domain_grouped()

    summary = {
        "elapsed_seconds": round(time.perf_counter() - start, 1),
        "splits": quality["split_validation"],
        "best_model": "Robust URL-text ensemble (45 URL features + character 3-5 TF-IDF)",
        "selection": "validation PR-AUC/F2 threshold; test evaluated once",
        "final": {
            "threshold": rob_test["threshold"],
            "calibration": rob_bundle.get("calibration"),
            "validation": rob_val,
            "test": rob_test,
            "shape_stress": rob_stress,
        },
        "standard_model": {
            "threshold": std_test["threshold"],
            "validation": std_val,
            "test": std_test,
            "shape_stress": std_stress,
        },
        "rq1": rq1.to_dict(orient="records"),
        "rq2": rq2.to_dict(orient="records"),
        "rq3": rq3.to_dict(orient="records"),
        "clustering": {
            "best_k": clusters["best_k"],
            "explained_variance": clusters["explained_variance"],
        },
        "domain_grouped": domain_grouped,
        "model_comparison": comparison.to_dict(orient="records") if comparison is not None else None,
        "tuning": tuning,
        "text_models": text_models.to_dict(orient="records"),
        "data_quality": quality,
    }
    _write_json(summary, C.METRICS / "pipeline_summary.json")
    print(f"pipeline finished in {summary['elapsed_seconds']}s")
    return summary
