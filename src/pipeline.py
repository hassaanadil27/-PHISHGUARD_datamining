"""End-to-end experiment pipeline.

Run with::

    python scripts/run_pipeline.py --cv-sample 15000 --rq1-sample 60000

The pipeline writes real metrics, tables and figures to ``results/``. It never
trains on the test partition and evaluates the test set once per candidate.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config as C
from . import data_loader, evaluate, feature_engineering, feature_selection, plots
from . import train as trainer
from .adversarial import evaluate_robustness
from .clustering import run_kmeans


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def _write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_json_default), encoding="utf-8")


def _stratified_sample(df: pd.DataFrame, n: int, seed: int = C.SEED) -> pd.DataFrame:
    if n >= len(df):
        return df
    rng = np.random.RandomState(seed)
    idx = []
    for label, group in df.groupby(C.TARGET):
        take = max(1, int(round(n * len(group) / len(df))))
        take = min(take, len(group))
        idx.extend(rng.choice(group.index.to_numpy(), take, replace=False))
    return df.loc[idx].reset_index(drop=True)


def load_bundle():
    return joblib.load(C.BUNDLE_PATH)


def bundle_scores_from_df(df: pd.DataFrame, bundle) -> np.ndarray:
    """Fast scoring using the pre-computed feature columns + the URL text."""
    names = bundle["feature_names"]
    X = df[names].to_numpy(dtype=np.float64, copy=True)
    X[~np.isfinite(X)] = 0.0
    frame = pd.DataFrame(X, columns=names)
    parts = []
    if bundle.get("use") in ("features", "both"):
        parts.append(bundle["feature_model"].predict_proba(frame)[:, 1])
    if bundle.get("use") in ("tfidf", "both"):
        parts.append(bundle["text_model"].predict_proba(df["URL"].astype(str).tolist())[:, 1])
    return np.mean(parts, axis=0)


# --------------------------------------------------------------------------- #
# Phase 2-5: data quality + EDA
# --------------------------------------------------------------------------- #
def run_data_quality_and_eda(splits: dict[str, pd.DataFrame]) -> dict:
    print("[1/8] data quality + EDA")
    report = {
        "split_validation": data_loader.validate_splits(splits),
    }
    processed = C.PROCESSED / "phiusil_clean.parquet"
    if processed.exists():
        from .preprocessing import data_quality_report, derive_target

        raw_like = pd.read_parquet(processed)
        if C.TARGET not in raw_like.columns and C.ORIGINAL_TARGET in raw_like.columns:
            raw_like = derive_target(raw_like)
        report["data_quality"] = data_quality_report(raw_like)
    _write_json(report, C.METRICS / "data_quality.json")

    summary = data_loader.split_summary(splits)
    summary.to_csv(C.TABLES / "split_summary.csv", index=False)

    train = splits["train"]
    plots.class_distribution(train, C.FIGURES / "class_distribution.png")
    plots.url_length_hist(train, C.FIGURES / "url_length_by_class.png")

    variance = train[C.URL_DERIVED].var().sort_values(ascending=False)
    heat_features = variance.head(18).index.tolist()
    plots.correlation_heatmap(
        train, heat_features, C.FIGURES / "feature_correlation.png"
    )

    feature_engineering.feature_matrix_summary(train, C.URL_DERIVED).to_csv(
        C.TABLES / "url_feature_summary.csv"
    )
    return report


# --------------------------------------------------------------------------- #
# Phase 6: feature ranking
# --------------------------------------------------------------------------- #
def run_feature_ranking(train: pd.DataFrame, sample_n: int = 60000) -> pd.DataFrame:
    print("[2/8] feature ranking (MI / chi-square / random forest)")
    sample = _stratified_sample(train, sample_n)
    X, y, names = feature_engineering.numeric_matrix(sample, C.URL_DERIVED)
    ranking = feature_selection.rank_features(X, y, names)
    ranking.to_csv(C.TABLES / "feature_ranking.csv", index=False)
    plots.feature_importance_bar(ranking, C.FIGURES / "feature_importance.png")
    return ranking


# --------------------------------------------------------------------------- #
# Phase 7-8: model comparison with cross-validation
# --------------------------------------------------------------------------- #
def run_model_comparison(
    train: pd.DataFrame, sample_n: int = 15000, folds: int = 3
) -> pd.DataFrame:
    print(f"[3/8] model comparison ({folds}-fold CV on {sample_n:,} rows)")
    sample = _stratified_sample(train, sample_n)
    X, y, _ = feature_engineering.numeric_matrix(sample, C.URL_DERIVED)

    models = [
        "decision_tree",
        "naive_bayes",
        "logistic_regression",
        "random_forest",
        "gradient_boosting",
        "hist_gradient_boosting",
        "xgboost",
        "svm",
    ]
    rows = []
    for name in models:
        try:
            rows.append(trainer.cross_validate_model(name, X, y, folds=folds))
            print(f"    {name:24s} done")
        except Exception as exc:  # pragma: no cover - optional models
            print(f"    {name:24s} skipped ({exc})")
    frame = pd.DataFrame(rows).sort_values("roc_auc", ascending=False)
    frame.to_csv(C.TABLES / "model_comparison.csv", index=False)
    plots.grouped_bar(
        frame,
        "model",
        ["roc_auc", "recall", "precision"],
        "Model comparison (3-fold CV, URL-only features)",
        "Score",
        C.FIGURES / "model_comparison.png",
    )
    return frame


# --------------------------------------------------------------------------- #
# Phase 9: RQ1
# --------------------------------------------------------------------------- #
def run_rq1(
    train: pd.DataFrame, val: pd.DataFrame, ranking: pd.DataFrame, sample_n: int = 60000
) -> pd.DataFrame:
    print("[4/8] RQ1: feature-count experiment")
    sample = _stratified_sample(train, sample_n)
    y_val = val[C.TARGET].to_numpy()
    rows = []
    feature_counts = [5, 10, 15, 20, 30, len(C.URL_DERIVED)]
    for k in feature_counts:
        feats = ranking["feature"].head(k).tolist()
        X_tr, y_tr, _ = feature_engineering.numeric_matrix(sample, feats)
        X_va, _, _ = feature_engineering.numeric_matrix(val, feats)
        model = trainer.build_model("hist_gradient_boosting")
        model, scores, fit_s, _ = trainer.fit_predict(model, X_tr, y_tr, X_va)
        thr, _ = evaluate.best_f2_threshold(y_val, scores)
        m = evaluate.compute_metrics(y_val, scores, thr)
        m05 = evaluate.compute_metrics(y_val, scores, 0.5)
        rows.append(
            {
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
                "fit_seconds": fit_s,
            }
        )
        print(
            f"    k={k:2d}  ROC-AUC={m['roc_auc']:.5f}  "
            f"recall@0.5={m05['recall']:.4f}  precision@0.5={m05['precision']:.4f}"
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(C.TABLES / "rq1_feature_count.csv", index=False)
    plots.feature_count_curve(frame, C.FIGURES / "rq1_feature_count.png")
    _write_json(
        {
            "question": "How few features are needed, and which matter most?",
            "table": frame.to_dict(orient="records"),
            "top_10_features": ranking["feature"].head(10).tolist(),
        },
        C.RQ / "rq1_feature_efficiency.json",
    )
    return frame


# --------------------------------------------------------------------------- #
# Phase 10: RQ2
# --------------------------------------------------------------------------- #
def run_rq2(
    splits: dict[str, pd.DataFrame], bundle
) -> pd.DataFrame:
    print("[5/8] RQ2: URL-only vs page-content vs leakage-controlled")
    train, val, test = splits["train"], splits["val"], splits["test"]
    y_val = val[C.TARGET].to_numpy()
    y_test = test[C.TARGET].to_numpy()

    candidates = [
        ("Model A: URL-only (45 URL features)", "url_only", C.URL_DERIVED),
        ("Model B: page-content + URL (full)", "full", C.FULL_FEATURES),
        (
            "Model C: leakage-controlled",
            "leakage_controlled",
            C.LEAKAGE_CONTROLLED,
        ),
    ]

    rows = []
    best = None
    for label, key, feats in candidates:
        X_tr, y_tr, _ = feature_engineering.numeric_matrix(train, feats)
        X_va, _, _ = feature_engineering.numeric_matrix(val, feats)
        X_te, _, _ = feature_engineering.numeric_matrix(test, feats)
        model = trainer.build_model("hist_gradient_boosting")
        model, val_scores, fit_s, pred_s = trainer.fit_predict(
            model, X_tr, y_tr, X_va
        )
        thr, thr_rows = evaluate.best_f2_threshold(y_val, val_scores)
        val_m = evaluate.compute_metrics(y_val, val_scores, thr)
        test_scores = trainer.predict_scores(model, X_te)
        test_m = evaluate.compute_metrics(y_test, test_scores, thr)
        rows.append(
            {
                "model": label,
                "feature_set": key,
                "n_features": len(feats),
                "val_roc_auc": val_m["roc_auc"],
                "val_pr_auc": val_m["pr_auc"],
                "val_recall": val_m["recall"],
                "threshold": thr,
                "test_roc_auc": test_m["roc_auc"],
                "test_pr_auc": test_m["pr_auc"],
                "test_precision": test_m["precision"],
                "test_recall": test_m["recall"],
                "test_f1": test_m["f1"],
                "test_missed_per_1000": test_m["missed_phish_per_1000"],
                "test_false_alarms_per_1000": test_m["false_alarms_per_1000"],
                "fit_seconds": fit_s,
                "predict_seconds": pred_s,
            }
        )
        if best is None or val_m["pr_auc"] > best["val_pr_auc"]:
            best = {
                "label": label,
                "key": key,
                "model": model,
                "val_pr_auc": val_m["pr_auc"],
                "threshold": thr,
                "test_scores": test_scores,
                "test_metrics": test_m,
                "features": feats,
            }
        print(
            f"    {key:20s} n={len(feats):2d}  val PR-AUC={val_m['pr_auc']:.5f}"
            f"  test recall={test_m['recall']:.4f}"
        )

    # Production candidate: the saved URL-text ensemble (handcrafted + TF-IDF).
    val_scores = bundle_scores_from_df(val, bundle)
    test_scores = bundle_scores_from_df(test, bundle)
    thr, _ = evaluate.best_f2_threshold(y_val, val_scores)
    val_m = evaluate.compute_metrics(y_val, val_scores, thr)
    test_m = evaluate.compute_metrics(y_test, test_scores, thr)
    rows.append(
        {
            "model": "Model D: production URL-text ensemble (deployed)",
            "feature_set": "url_text_ensemble",
            "n_features": len(bundle["feature_names"]),
            "val_roc_auc": val_m["roc_auc"],
            "val_pr_auc": val_m["pr_auc"],
            "val_recall": val_m["recall"],
            "threshold": thr,
            "test_roc_auc": test_m["roc_auc"],
            "test_pr_auc": test_m["pr_auc"],
            "test_precision": test_m["precision"],
            "test_recall": test_m["recall"],
            "test_f1": test_m["f1"],
            "test_missed_per_1000": test_m["missed_phish_per_1000"],
            "test_false_alarms_per_1000": test_m["false_alarms_per_1000"],
            "fit_seconds": 0.0,
            "predict_seconds": 0.0,
        }
    )
    print(
        f"    {'production bundle':20s} val PR-AUC={val_m['pr_auc']:.5f}"
        f"  test recall={test_m['recall']:.4f}"
    )

    frame = pd.DataFrame(rows)
    frame.to_csv(C.TABLES / "rq2_model_comparison.csv", index=False)
    plots.grouped_bar(
        frame,
        "model",
        ["test_roc_auc", "test_recall", "test_precision"],
        "RQ2: URL-only vs page-content vs leakage-controlled",
        "Test score",
        C.FIGURES / "rq2_comparison.png",
    )

    evaluate.plot_confusion_roc(
        y_test,
        test_scores,
        thr,
        "Production model - held-out test",
        C.FIGURES / "final_confusion_roc.png",
    )
    evaluate.plot_precision_recall(
        y_test, test_scores, "Production model - precision/recall", C.FIGURES / "final_precision_recall.png"
    )
    evaluate.save_metrics(test_m, C.METRICS / "final_test_metrics.json")

    _write_json(
        {
            "question": "Can a URL-only model match a page-content model?",
            "comparison": frame.to_dict(orient="records"),
            "best_numeric_candidate": best["label"] if best else None,
        },
        C.RQ / "rq2_url_only_vs_page_content.json",
    )
    return frame


# --------------------------------------------------------------------------- #
# Phase 11: RQ3
# --------------------------------------------------------------------------- #
def run_rq3(splits: dict[str, pd.DataFrame], bundle) -> pd.DataFrame:
    print("[6/8] RQ3: adversarial robustness")
    test = splits["test"]
    phish_urls = test.loc[test[C.TARGET] == 1, "URL"].astype(str).tolist()
    legit_urls = test.loc[test[C.TARGET] == 0, "URL"].astype(str).tolist()
    thr = float(
        json.loads(C.THRESHOLD_PATH.read_text(encoding="utf-8"))["threshold"]
        if C.THRESHOLD_PATH.exists()
        else 0.07
    )
    summary, examples = evaluate_robustness(
        bundle, phish_urls, legit_urls, threshold=thr
    )
    summary.to_csv(C.TABLES / "rq3_adversarial_robustness.csv", index=False)
    examples.to_csv(C.TABLES / "rq3_adversarial_examples.csv", index=False)
    plots.adversarial_bar(summary, C.FIGURES / "rq3_adversarial.png")
    _write_json(
        {
            "question": "How robust is the model to semantics-preserving URL edits?",
            "threshold": thr,
            "table": summary.to_dict(orient="records"),
            "mean_modified_recall": float(summary["modified_recall"].mean()),
            "worst_transformation": summary.iloc[0]["transformation"],
            "worst_recall": float(summary.iloc[0]["modified_recall"]),
        },
        C.RQ / "rq3_adversarial_robustness.json",
    )
    return summary


# --------------------------------------------------------------------------- #
# Phase 12: clustering
# --------------------------------------------------------------------------- #
def run_clustering(splits: dict[str, pd.DataFrame], sample_n: int = 15000) -> dict:
    print("[7/8] K-means clustering of phishing URLs")
    train = splits["train"]
    phish = train.loc[train[C.TARGET] == 1].reset_index(drop=True)
    phish = _stratified_sample(phish.assign(_one=1), sample_n) if len(phish) > sample_n else phish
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
        },
        C.RQ / "clustering_summary.json",
    )
    return result


# --------------------------------------------------------------------------- #
# Phase 13: final threshold + metadata refresh
# --------------------------------------------------------------------------- #
def refresh_final_metadata(splits: dict[str, pd.DataFrame], bundle) -> dict:
    print("[8/8] final threshold + metadata")
    val, test = splits["val"], splits["test"]
    y_val = val[C.TARGET].to_numpy()
    val_scores = bundle_scores_from_df(val, bundle)
    thr, thr_rows = evaluate.best_f2_threshold(y_val, val_scores)
    val_m = evaluate.compute_metrics(y_val, val_scores, thr)

    C.THRESHOLD_PATH.write_text(
        json.dumps(
            {
                "threshold": thr,
                "policy": "maximise F2 on the validation split",
                "validation_metrics_at_threshold": val_m,
            },
            indent=2,
            default=_json_default,
        ),
        encoding="utf-8",
    )
    pd.DataFrame(thr_rows).to_csv(C.TABLES / "threshold_table.csv", index=False)

    meta = json.loads(C.METADATA_PATH.read_text(encoding="utf-8")) if C.METADATA_PATH.exists() else {}
    meta.update(
        {
            "threshold": thr,
            "n_features": len(bundle["feature_names"]),
            "features": bundle["feature_names"],
            "validation": val_m,
            "safety": {
                "url_text_only": True,
                "network_requests": False,
                "active_links_rendered": False,
            },
        }
    )
    C.METADATA_PATH.write_text(
        json.dumps(meta, indent=2, default=_json_default), encoding="utf-8"
    )
    return {"threshold": thr, "validation": val_m}


# --------------------------------------------------------------------------- #
# Orchestrator
# --------------------------------------------------------------------------- #
def run_all(
    cv_sample: int = 15000,
    rq1_sample: int = 60000,
    ranking_sample: int = 60000,
    cluster_sample: int = 15000,
    skip_cv: bool = False,
) -> dict:
    start = time.perf_counter()
    splits = data_loader.load_splits()
    bundle = load_bundle()

    data_quality = run_data_quality_and_eda(splits)
    ranking = run_feature_ranking(splits["train"], ranking_sample)

    if skip_cv:
        print("[3/8] model comparison skipped")
        comparison = None
    else:
        comparison = run_model_comparison(splits["train"], cv_sample)

    rq1 = run_rq1(splits["train"], splits["val"], ranking, rq1_sample)
    rq2 = run_rq2(splits, bundle)
    rq3 = run_rq3(splits, bundle)
    clusters = run_clustering(splits, cluster_sample)
    final = refresh_final_metadata(splits, bundle)

    summary = {
        "elapsed_seconds": round(time.perf_counter() - start, 1),
        "splits": data_quality["split_validation"],
        "best_model": "Production URL-text ensemble (handcrafted + char TF-IDF)",
        "final": final,
        "rq1": rq1.to_dict(orient="records"),
        "rq2": rq2.to_dict(orient="records"),
        "rq3": rq3.to_dict(orient="records"),
        "clustering": {
            "best_k": clusters["best_k"],
            "explained_variance": clusters["explained_variance"],
        },
    }
    _write_json(summary, C.METRICS / "pipeline_summary.json")
    print(f"pipeline finished in {summary['elapsed_seconds']}s")
    return summary
