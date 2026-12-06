"""Adversarial robustness experiment (RQ3).

Only *semantics-preserving* transformations are used: the scheme and the
registered domain are never changed, so the malicious destination stays the
same. We edit sub-domains, paths and queries — the parts a phisher can freely
change while keeping the lure alive.

The experiment is scored with the deployed model bundle and never retrains on
the modified test URLs.
"""
from __future__ import annotations

import sys
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import numpy as np
import pandas as pd

from . import config as C

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import url_features as uf  # noqa: E402


def _split(url: str):
    parts = urlsplit(str(url))
    return parts


def _join(parts) -> str:
    return urlunsplit(parts)


def add_subdomain(url: str) -> str:
    p = _split(url)
    return _join(p._replace(netloc="secure." + p.netloc))


def add_hyphen_subdomain(url: str) -> str:
    p = _split(url)
    return _join(p._replace(netloc="secure-login." + p.netloc))


def add_brand_token(url: str) -> str:
    p = _split(url)
    path = "/paypal/" + p.path.lstrip("/")
    return _join(p._replace(path=path))


def modify_path(url: str) -> str:
    p = _split(url)
    return _join(p._replace(path="/account/verify/login" + p.path))


def add_query(url: str) -> str:
    p = _split(url)
    extra = "account=update&secure=1"
    query = (p.query + "&" + extra) if p.query else extra
    return _join(p._replace(query=query))


def url_encode(url: str) -> str:
    p = _split(url)
    path = p.path if "a" in p.path else p.path + "/a"
    path = path.replace("a", "%61", 2)
    return _join(p._replace(path=path))


def add_suspicious_words(url: str) -> str:
    p = _split(url)
    return _join(p._replace(path=p.path + "/login-verify-secure-account"))


def add_prefix_suffix(url: str) -> str:
    p = _split(url)
    return _join(p._replace(path="/home" + p.path + "/index"))


def char_substitution(url: str) -> str:
    p = _split(url)
    path = p.path.replace("o", "0", 2)
    if path == p.path:
        path = p.path + "/l0gin"
    return _join(p._replace(path=path))


def increase_length(url: str) -> str:
    p = _split(url)
    return _join(p._replace(path=p.path + "/" + "a" * 40))


# --- cue-reducing transformations (the realistic evasion direction) --------- #
def force_https(url: str) -> str:
    p = _split(url)
    if p.scheme == "https":
        return str(url)
    return _join(p._replace(scheme="https"))


def remove_www(url: str) -> str:
    p = _split(url)
    netloc = p.netloc[4:] if p.netloc.lower().startswith("www.") else p.netloc
    return _join(p._replace(netloc=netloc))


def drop_path_query(url: str) -> str:
    p = _split(url)
    return _join(p._replace(path="", query="", fragment=""))


def strip_suspicious_words(url: str) -> str:
    p = _split(url)
    cleaned = p.path
    for word in ("login", "signin", "verify", "secure", "account", "update",
                 "confirm", "password", "webscr"):
        cleaned = cleaned.replace(word, "")
        cleaned = cleaned.replace(word.title(), "")
    cleaned = cleaned.replace("//", "/") or "/"
    return _join(p._replace(path=cleaned, query=""))


def shorten_path(url: str) -> str:
    p = _split(url)
    parts = [seg for seg in p.path.split("/") if seg]
    path = "/" + parts[0] if parts else ""
    return _join(p._replace(path=path, query=""))


TRANSFORMATIONS = {
    "add_subdomain": add_subdomain,
    "add_hyphen_subdomain": add_hyphen_subdomain,
    "add_brand_token": add_brand_token,
    "modify_path": modify_path,
    "add_query": add_query,
    "url_encode": url_encode,
    "add_suspicious_words": add_suspicious_words,
    "add_prefix_suffix": add_prefix_suffix,
    "char_substitution": char_substitution,
    "increase_length": increase_length,
    "force_https": force_https,
    "remove_www": remove_www,
    "drop_path_query": drop_path_query,
    "strip_suspicious_words": strip_suspicious_words,
    "shorten_path": shorten_path,
}

TRANSFORMATION_FAMILY = {
    "add_subdomain": "cue-adding",
    "add_hyphen_subdomain": "cue-adding",
    "add_brand_token": "cue-adding",
    "modify_path": "cue-adding",
    "add_query": "cue-adding",
    "url_encode": "cue-adding",
    "add_suspicious_words": "cue-adding",
    "add_prefix_suffix": "cue-adding",
    "char_substitution": "cue-adding",
    "increase_length": "cue-adding",
    "force_https": "cue-reducing",
    "remove_www": "cue-reducing",
    "drop_path_query": "cue-reducing",
    "strip_suspicious_words": "cue-reducing",
    "shorten_path": "cue-reducing",
}

# Transformations that only edit the path/query keep the same reachable host and
# are therefore also applied to legitimate URLs for the false-positive check.
LEGIT_SAFE = {
    "add_brand_token", "modify_path", "add_query", "url_encode",
    "add_suspicious_words", "add_prefix_suffix", "char_substitution",
    "increase_length", "drop_path_query", "strip_suspicious_words",
    "shorten_path",
}

SEMANTICS = {
    "add_subdomain": "adds a sub-domain; same registered domain; reachability not guaranteed",
    "add_hyphen_subdomain": "adds a hyphenated sub-domain; same registered domain; reachability not guaranteed",
    "add_brand_token": "adds a brand token to the path; same host and registered domain",
    "modify_path": "changes the path; same host and registered domain",
    "add_query": "adds query parameters; same host and registered domain",
    "url_encode": "percent-encodes path characters; same host and registered domain",
    "add_suspicious_words": "appends suspicious words to the path; same host",
    "add_prefix_suffix": "adds a harmless path prefix/suffix; same host",
    "char_substitution": "substitutes characters in the path; same host",
    "increase_length": "adds a long path segment; same host",
    "force_https": "changes HTTP to HTTPS; domain preserved; server may not support HTTPS",
    "remove_www": "removes www.; registered domain preserved; host may differ",
    "drop_path_query": "removes path/query; domain preserved; page content changes",
    "strip_suspicious_words": "removes suspicious path words; domain preserved",
    "shorten_path": "keeps only the first path segment; domain preserved",
}


def _score(urls: list[str], bundle) -> np.ndarray:
    out: list[float] = []
    for i in range(0, len(urls), 1000):
        out.extend(uf.predict_scores(urls[i : i + 1000], bundle))
    return np.asarray(out, dtype=float)


def evaluate_robustness(
    bundle,
    phishing_urls: list[str],
    legitimate_urls: list[str],
    threshold: float,
    n_phish: int = 2000,
    n_legit: int = 1500,
    seed: int = C.SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Measure recall degradation per transformation and legit false alarms."""
    rng = np.random.RandomState(seed)
    phish = list(phishing_urls)
    legit = list(legitimate_urls)
    if len(phish) > n_phish:
        phish = [phish[i] for i in rng.choice(len(phish), n_phish, replace=False)]
    if len(legit) > n_legit:
        legit = [legit[i] for i in rng.choice(len(legit), n_legit, replace=False)]

    base_phish_scores = _score(phish, bundle)
    base_legit_scores = _score(legit, bundle)
    base_recall = float((base_phish_scores >= threshold).mean())
    base_fpr = float((base_legit_scores >= threshold).mean())

    rows = []
    examples = []
    for name, fn in TRANSFORMATIONS.items():
        variants = [fn(u) for u in phish]
        scores = _score(variants, bundle)
        recall = float((scores >= threshold).mean())
        rows.append(
            {
                "transformation": name,
                "family": TRANSFORMATION_FAMILY.get(name, "other"),
                "semantics": SEMANTICS.get(name, ""),
                "legit_applicable": name in LEGIT_SAFE,
                "n_phishing": len(phish),
                "original_recall": base_recall,
                "modified_recall": recall,
                "recall_drop": base_recall - recall,
                "evasion_rate": 1.0 - recall,
                "detection_degradation_pct": 100 * (base_recall - recall),
            }
        )
        for original, variant, score in zip(phish[:5], variants[:5], scores[:5]):
            examples.append(
                {
                    "transformation": name,
                    "original_url": original,
                    "modified_url": variant,
                    "modified_score": round(float(score), 4),
                    "still_caught": bool(score >= threshold),
                }
            )

    legit_rows = []
    for name, fn in TRANSFORMATIONS.items():
        if name in LEGIT_SAFE:
            variants = [fn(u) for u in legit]
            scores = _score(variants, bundle)
            fpr = float((scores >= threshold).mean())
        else:
            fpr = float("nan")
        legit_rows.append(
            {
                "transformation": name,
                "original_false_positive_rate": base_fpr,
                "modified_false_positive_rate": fpr,
                "n_legitimate": len(legit) if name in LEGIT_SAFE else 0,
            }
        )

    summary = pd.DataFrame(rows)
    summary["legit_modified_fpr"] = [r["modified_false_positive_rate"] for r in legit_rows]
    summary["legit_original_fpr"] = [r["original_false_positive_rate"] for r in legit_rows]
    summary = summary.sort_values("modified_recall").reset_index(drop=True)
    return summary, pd.DataFrame(examples)
