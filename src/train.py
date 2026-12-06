"""Model zoo, cross-validation and final fitting.

All preprocessing that learns from data (scaling) lives inside a scikit-learn
Pipeline so it is fitted on training rows only.
"""
from __future__ import annotations

import time

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from . import config as C

try:  # optional dependency
    from xgboost import XGBClassifier

    HAS_XGB = True
except Exception:  # pragma: no cover - optional
    HAS_XGB = False


def build_model(name: str, seed: int = C.SEED):
    """Return an unfitted estimator/pipeline for numeric features."""
    if name == "decision_tree":
        return DecisionTreeClassifier(
            max_depth=14, min_samples_leaf=10, random_state=seed
        )
    if name == "naive_bayes":
        return Pipeline(
            [("scaler", StandardScaler()), ("nb", GaussianNB())]
        )
    if name == "logistic_regression":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "lr",
                    LogisticRegression(
                        max_iter=1000, solver="liblinear", random_state=seed
                    ),
                ),
            ]
        )
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=seed,
            class_weight="balanced_subsample",
        )
    if name == "gradient_boosting":
        return GradientBoostingClassifier(
            n_estimators=120, learning_rate=0.1, max_depth=3, random_state=seed
        )
    if name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.1,
            max_leaf_nodes=31,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=seed,
        )
    if name == "xgboost":
        if not HAS_XGB:
            raise ImportError("xgboost is not installed")
        return XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.9,
            colsample_bytree=0.9,
            tree_method="hist",
            eval_metric="logloss",
            n_jobs=-1,
            random_state=seed,
        )
    if name == "svm":
        # Plain linear SVM for speed. ``predict_scores`` falls back to a
        # sigmoid over the decision function when probabilities are absent.
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("svm", LinearSVC(random_state=seed, max_iter=5000)),
            ]
        )
    raise ValueError(f"unknown model: {name}")


def predict_scores(model, X) -> np.ndarray:
    """Return P(phishing) for a fitted model, tolerating margin-only models."""
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X))[:, 1]
    decision = np.asarray(model.decision_function(X), dtype=float)
    return 1.0 / (1.0 + np.exp(-decision))


def fit_predict(model, X_train, y_train, X_eval):
    """Fit on training rows, time the fit, and score the evaluation rows."""
    start = time.perf_counter()
    model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    scores = predict_scores(model, X_eval)
    predict_seconds = time.perf_counter() - start
    return model, scores, fit_seconds, predict_seconds


def cross_validate_model(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    folds: int = 3,
    seed: int = C.SEED,
) -> dict:
    """Stratified k-fold cross-validation on the training partition."""
    model = build_model(name, seed)
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    scoring = {
        "roc_auc": "roc_auc",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
    }
    scores = cross_validate(
        model, X, y, cv=cv, scoring=scoring, n_jobs=1, error_score="raise"
    )
    out = {"model": name, "folds": folds, "train_rows": int(len(y))}
    for metric in scoring:
        values = scores[f"test_{metric}"]
        out[metric] = float(np.mean(values))
        out[f"{metric}_std"] = float(np.std(values))
    out["fit_seconds"] = float(np.mean(scores["fit_time"]))
    out["score_seconds"] = float(np.mean(scores["score_time"]))
    return out
