"""URL feature engineering and scoring shared by the notebooks and the app.

Everything in this module works on the URL **string** only. A URL is never
opened, requested, resolved or scraped.

The 45 features below are all computable before a page is visited. They are
deliberately split into lexical/domain signals and shape signals; the deployed
model is trained with benign deep-link augmentation so that ordinary paths and
query strings do not automatically look malicious.
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
import pandas as pd

COMMON_TLDS = {"com", "org", "net", "edu", "gov"}
SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly",
    "cutt.ly", "rebrand.ly", "shorturl.at", "tiny.cc", "rb.gy",
}
SUSPICIOUS_WORDS = [
    "login", "signin", "verify", "secure", "account", "update", "bank",
    "confirm", "password", "paypal", "wallet", "webscr", "free", "bonus",
]
BRANDS = [
    "paypal", "apple", "microsoft", "google", "amazon", "facebook", "netflix",
    "instagram", "whatsapp", "linkedin", "dropbox", "adobe", "bank", "wallet",
]
RISKY_TLDS = {"tk", "ml", "ga", "cf", "gq", "xyz", "top", "work", "click", "loan", "zip", "mov"}

# The order of this list is the model column order.
FEATURE_NAMES = [
    "url_length", "domain_length", "is_ip", "tld_length", "num_subdomains",
    "num_dots_in_host", "num_hyphens_in_host", "num_digits_in_host",
    "longest_host_label", "num_letters", "letter_ratio", "num_digits",
    "digit_ratio", "num_equals", "num_qmark", "num_ampersand", "num_at",
    "num_other_special", "special_ratio", "num_slashes", "path_length",
    "query_length", "has_query", "num_percent", "has_obfuscation",
    "is_https", "has_www", "has_port", "entropy", "longest_digit_run",
    "num_suspicious_words", "is_shortener", "common_tld", "has_path",
    "has_trailing_slash", "num_hash", "num_underscore", "host_entropy",
    "num_hyphens", "brand_in_subdomain_or_path", "has_punycode",
    "path_depth", "query_params", "num_tokens", "longest_token_length",
]

FEATURE_TEXT = {
    "url_length": "URL length",
    "domain_length": "Domain length",
    "is_ip": "Domain is an IP address",
    "tld_length": "Length of the ending (TLD)",
    "num_subdomains": "Number of sub-domains",
    "num_dots_in_host": "Dots in the domain",
    "num_hyphens_in_host": "Hyphens in the domain",
    "num_digits_in_host": "Digits in the domain",
    "longest_host_label": "Longest part of the domain",
    "num_letters": "Number of letters",
    "letter_ratio": "Share of letters",
    "num_digits": "Number of digits",
    "digit_ratio": "Share of digits",
    "num_equals": "Number of '=' signs",
    "num_qmark": "Number of '?' signs",
    "num_ampersand": "Number of '&' signs",
    "num_at": "Number of '@' signs",
    "num_other_special": "Other special characters",
    "special_ratio": "Share of non-letter, non-digit characters",
    "num_slashes": "Number of '/' signs",
    "path_length": "Path length",
    "query_length": "Query (after '?') length",
    "has_query": "Has a query part",
    "num_percent": "Number of '%' (encoded characters)",
    "has_obfuscation": "Has encoded characters",
    "is_https": "Uses HTTPS",
    "has_www": "Starts with www.",
    "has_port": "Has a port number",
    "entropy": "Randomness of characters (entropy)",
    "longest_digit_run": "Longest run of digits",
    "num_suspicious_words": "Suspicious words (login, verify, ...)",
    "is_shortener": "Is a link shortener",
    "common_tld": "Ends in .com/.org/.net/.edu/.gov",
    "has_path": "Has a non-empty path",
    "has_trailing_slash": "Ends with a slash",
    "num_hash": "Number of '#' signs",
    "num_underscore": "Number of '_' signs",
    "host_entropy": "Randomness of the domain (entropy)",
    "num_hyphens": "Hyphens in the whole URL",
    "brand_in_subdomain_or_path": "Brand name in sub-domain or path",
    "has_punycode": "Contains punycode (xn--)",
    "path_depth": "Number of path segments",
    "query_params": "Number of query parameters",
    "num_tokens": "Number of path/query tokens",
    "longest_token_length": "Longest path/query token",
}

_MAX_URL_LENGTH = 4096
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")


def normalize_url(url) -> tuple[str, bool]:
    """Return a cleaned URL string and whether ``https://`` was assumed.

    The function deliberately does not validate DNS or reach the network. It
    only normalises whitespace/control characters and adds a scheme when the
    user typed a bare host.
    """
    if url is None:
        url = ""
    text = _CONTROL_CHARS.sub("", str(url)).strip()
    if len(text) > _MAX_URL_LENGTH:
        raise ValueError(f"URL is longer than {_MAX_URL_LENGTH} characters")
    assumed = False
    if text and "://" not in text:
        text = "https://" + text
        assumed = True
    return text, assumed


def split_url(url):
    """Split a URL string into scheme, host, port and the rest (path+query)."""
    text = str(url).strip()
    if "://" in text:
        scheme, rest = text.split("://", 1)
    else:
        scheme, rest = "", text
    m = re.search(r"[/?#]", rest)
    if m:
        netloc, after = rest[: m.start()], rest[m.start():]
    else:
        netloc, after = rest, ""
    host = netloc.split("@")[-1]
    port = ""
    mp = re.search(r":(\d+)$", host)
    if mp:
        port = mp.group(1)
        host = host[: mp.start()]
    return scheme.lower(), host.lower(), port, after


def entropy_of(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    n = len(text)
    return float(-sum((v / n) * math.log2(v / n) for v in counts.values()))


def url_features(url) -> dict:
    """Return one number for each name in :data:`FEATURE_NAMES`."""
    text = str(url).strip()
    n = max(len(text), 1)
    scheme, host, port, after = split_url(text)

    labels = [x for x in host.split(".") if x]
    is_ip = 1 if re.match(r"^\d{1,3}(\.\d{1,3}){3}$", host) else 0
    tld = labels[-1] if (len(labels) > 1 and not is_ip) else ""

    path_part = re.split(r"[?#]", after)[0] if after else ""
    query = after.split("?", 1)[1].split("#")[0] if "?" in after else ""
    fragment = after.split("#", 1)[1] if "#" in after else ""

    letters = sum(1 for c in text if c.isascii() and c.isalpha())
    digits = sum(1 for c in text if c.isdigit())
    other_special = sum(1 for c in text if not c.isalnum() and c not in "=?&")
    digit_runs = re.findall(r"\d+", text)
    lower = text.lower()

    path_segments = [seg for seg in path_part.split("/") if seg]
    tokens = re.split(r"[/?&=#._-]+", path_part + " " + query)
    tokens = [t for t in tokens if t]
    brand_hit = any(
        b in host or b in path_part.lower() for b in BRANDS
    )

    f = {
        "url_length": len(text),
        "domain_length": len(host),
        "is_ip": is_ip,
        "tld_length": len(tld),
        "num_subdomains": 0 if is_ip else max(len(labels) - 2, 0),
        "num_dots_in_host": host.count("."),
        "num_hyphens_in_host": host.count("-"),
        "num_digits_in_host": sum(1 for c in host if c.isdigit()),
        "longest_host_label": max((len(x) for x in labels), default=0),
        "num_letters": letters,
        "letter_ratio": letters / n,
        "num_digits": digits,
        "digit_ratio": digits / n,
        "num_equals": text.count("="),
        "num_qmark": text.count("?"),
        "num_ampersand": text.count("&"),
        "num_at": text.count("@"),
        "num_other_special": other_special,
        "special_ratio": (len(text) - letters - digits) / n,
        "num_slashes": text.count("/"),
        "path_length": len(path_part),
        "query_length": len(query),
        "has_query": 1 if query else 0,
        "num_percent": text.count("%"),
        "has_obfuscation": 1 if "%" in text else 0,
        "is_https": 1 if scheme == "https" else 0,
        "has_www": 1 if host.startswith("www.") else 0,
        "has_port": 1 if port else 0,
        "entropy": entropy_of(text),
        "longest_digit_run": max((len(x) for x in digit_runs), default=0),
        "num_suspicious_words": sum(lower.count(w) for w in SUSPICIOUS_WORDS),
        "is_shortener": 1 if host in SHORTENERS else 0,
        "common_tld": 1 if tld in COMMON_TLDS else 0,
        "has_path": 1 if path_part.strip("/") else 0,
        "has_trailing_slash": 1 if path_part.endswith("/") and path_part else 0,
        "num_hash": text.count("#"),
        "num_underscore": text.count("_"),
        "host_entropy": entropy_of(host),
        "num_hyphens": text.count("-"),
        "brand_in_subdomain_or_path": 1 if brand_hit else 0,
        "has_punycode": 1 if "xn--" in host else 0,
        "path_depth": len(path_segments),
        "query_params": len([p for p in query.split("&") if p]) if query else 0,
        "num_tokens": len(tokens),
        "longest_token_length": max((len(t) for t in tokens), default=0),
    }
    # Keep only the advertised feature list, in the advertised order.
    return {k: float(f.get(k, 0.0)) for k in FEATURE_NAMES}


def features_table(urls) -> pd.DataFrame:
    """Many URLs -> a DataFrame with the columns in :data:`FEATURE_NAMES`."""
    rows = [url_features(u) for u in urls]
    return pd.DataFrame(rows, columns=FEATURE_NAMES)


def strip_scheme(url):
    """Remove 'http://' or 'https://' (used to test how much the scheme matters)."""
    return re.sub(r"^[a-zA-Z]+://", "", str(url))


# --------------------------------------------------------------------------- #
# Scoring with the saved bundle
# --------------------------------------------------------------------------- #
def _positive_probability(model, inputs) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(inputs), dtype=float)[:, 1]
    decision = np.asarray(model.decision_function(inputs), dtype=float)
    return 1.0 / (1.0 + np.exp(-decision))


def predict_scores(urls, bundle) -> np.ndarray:
    """Risk score between 0 and 1 for each URL (1 = very likely phishing)."""
    urls = [str(u) for u in urls]
    if not urls:
        return np.array([], dtype=float)
    use = bundle.get("use", "both")
    parts = []
    if use in ("features", "both"):
        frame = features_table(urls)
        parts.append(_positive_probability(bundle["feature_model"], frame))
    if use in ("tfidf", "both"):
        parts.append(_positive_probability(bundle["text_model"], urls))
    raw = np.mean(parts, axis=0) if parts else np.zeros(len(urls))
    calibrator = bundle.get("calibrator")
    if calibrator is not None:
        raw = np.asarray(calibrator.predict(raw), dtype=float)
    return np.clip(raw, 0.0, 1.0)


def _log_odds(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def explain_features(url, bundle, n_perm=40, seed=0):
    """Approximate which URL traits push the feature model towards phishing.

    Sampled Shapley values in log-odds units. We start from a "typical
    legitimate URL" (the median legitimate value of every feature) and switch
    features to this URL's values in random order. Positive = pushes towards
    phishing. This is an approximation, not a causal claim.
    """
    model = bundle["feature_model"]
    names = list(bundle.get("feature_names", FEATURE_NAMES))
    rng = np.random.RandomState(seed)
    x = features_table([url]).iloc[0][names].values.astype(float)
    x0 = np.array([bundle["legit_median"].get(n, 0.0) for n in names], dtype=float)
    n_feat = len(names)
    rows, orders = [], []
    for _ in range(n_perm):
        order = rng.permutation(n_feat)
        cur = x0.copy()
        rows.append(cur.copy())
        for j in order:
            cur[j] = x[j]
            rows.append(cur.copy())
        orders.append(order)
    probs = _positive_probability(model, pd.DataFrame(rows, columns=names))
    margin = _log_odds(probs).reshape(n_perm, n_feat + 1)
    effect = np.zeros(n_feat)
    for k, order in enumerate(orders):
        effect[order] += np.diff(margin[k])
    effect /= n_perm
    out = pd.DataFrame({
        "feature": names,
        "meaning": [FEATURE_TEXT.get(n, n) for n in names],
        "value": [round(float(x[i]), 3) for i in range(n_feat)],
        "typical_legit_value": [round(float(x0[i]), 3) for i in range(n_feat)],
        "effect_on_score": effect,
    })
    return out.sort_values("effect_on_score", ascending=False).reset_index(drop=True)


def template_notes(url):
    """Plain-English notes when a URL does not look like the training data.

    In PhiUSIIL every legitimate URL is a bare ``https://www.<domain>`` home
    page, while phishing URLs frequently carry a path. The deployed model is
    trained with benign deep-link augmentation, but this caveat is still useful
    context for the user.
    """
    scheme, host, port, after = split_url(url)
    notes = []
    if scheme != "https":
        notes.append("It does not use HTTPS. In the training data every legitimate URL used HTTPS.")
    if not host.startswith("www."):
        notes.append("It does not start with www. In the training data every legitimate URL did.")
    if after.strip("/") != "" or "?" in after:
        notes.append(
            "It has a path or query after the domain. Legitimate deep links exist, but the "
            "training data contained very few, so treat the score with extra caution."
        )
    elif after == "/":
        notes.append("It ends with '/'. The training data did not contain this shape.")
    return notes


def explain_text(url, bundle, top_n=5):
    """Character pieces of the URL that push the text model towards 'phishing'."""
    pipe = bundle["text_model"]
    vec = pipe.named_steps["tfidf"]
    lr = pipe.named_steps.get("lr") or pipe.named_steps.get("svm")
    x = vec.transform([url]).tocoo()
    names = vec.get_feature_names_out()
    if hasattr(lr, "coef_"):
        coef = lr.coef_[0]
    else:  # calibrated or margin model
        coef = np.zeros(len(names))
    contrib = x.data * coef[x.col]
    order = np.argsort(-contrib)[:top_n]
    return [(names[x.col[i]], float(contrib[i])) for i in order if contrib[i] > 0]
