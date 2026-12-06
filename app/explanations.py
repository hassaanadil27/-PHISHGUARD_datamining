"""Human-readable explanations for PhishGuard predictions.

Explanations are approximations (sampled Shapley values for the feature model
and TF-IDF coefficients for the text model). They are not causal proof.
"""
from __future__ import annotations

import pandas as pd

try:
    from .predictor import PhishGuardPredictor, domain_report, suspicious_characters
    from .url_features import FEATURE_TEXT, template_notes
except ImportError:  # script import
    from predictor import (  # type: ignore
        PhishGuardPredictor,
        domain_report,
        suspicious_characters,
    )
    from url_features import FEATURE_TEXT, template_notes  # type: ignore


def contribution_frame(predictor: PhishGuardPredictor, url: str) -> pd.DataFrame:
    table = predictor.feature_contributions(url).copy()
    table["effect_on_score"] = table["effect_on_score"].astype(float)
    return table


def top_reasons(
    predictor: PhishGuardPredictor, url: str, top_n: int = 4
) -> list[tuple[str, float]]:
    table = contribution_frame(predictor, url)
    positives = table[table["effect_on_score"] > 0.05].head(top_n)
    return [
        (f"{row['meaning']} = {row['value']:g}", float(row["effect_on_score"]))
        for _, row in positives.iterrows()
    ]


def protective_factors(
    predictor: PhishGuardPredictor, url: str, top_n: int = 3
) -> list[tuple[str, float]]:
    table = contribution_frame(predictor, url)
    negatives = table[table["effect_on_score"] < -0.05].sort_values("effect_on_score").head(top_n)
    return [
        (f"{row['meaning']} = {row['value']:g}", float(row["effect_on_score"]))
        for _, row in negatives.iterrows()
    ]


def text_clues(predictor: PhishGuardPredictor, url: str, top_n: int = 5):
    return predictor.text_clues(url, top_n=top_n)


def signal_rows(url: str) -> list[dict]:
    """Return display-ready URL signals with a status colour."""
    report = domain_report(url)
    chars = suspicious_characters(url)
    rows = []

    def add(label, value, status, detail):
        rows.append({"label": label, "value": value, "status": status, "detail": detail})

    length = report["url_length"]
    if length > 120:
        add("URL length", f"{length} chars", "bad", "Long URLs are harder to read and easier to hide lures.")
    elif length > 75:
        add("URL length", f"{length} chars", "warn", "Somewhat long; check the domain carefully.")
    else:
        add("URL length", f"{length} chars", "good", "Short URL.")

    add(
        "HTTPS",
        "Yes" if report["is_https"] else "No",
        "good" if report["is_https"] else "warn",
        "HTTPS encrypts traffic but does not prove a site is trustworthy."
        if report["is_https"]
        else "No HTTPS; credentials would travel unencrypted.",
    )

    add(
        "Domain",
        report["host"] or "—",
        "good",
        f"Ending: .{report['tld'] or '?'} · sub-domains: {report['subdomains']}",
    )

    if report["is_ip"]:
        add("IP-address host", "Yes", "bad", "Raw IP addresses are unusual for real login pages.")
    else:
        add("IP-address host", "No", "good", "The host is a name, not a raw IP.")

    if report["subdomains"] >= 3:
        add("Sub-domains", str(report["subdomains"]), "bad", "Many sub-domains can bury the real domain.")
    elif report["subdomains"] >= 1:
        add("Sub-domains", str(report["subdomains"]), "warn", "Check which label is the registered domain.")
    else:
        add("Sub-domains", "0", "good", "No extra sub-domains.")

    words = report["suspicious_words"]
    add(
        "Suspicious words",
        str(words),
        "bad" if words >= 2 else ("warn" if words == 1 else "good"),
        "Words such as login, verify, secure and account are common lures."
        if words
        else "No common lure words found.",
    )

    add(
        "Special characters",
        str(sum(n for _, n, _ in chars)),
        "warn" if chars else "good",
        ", ".join(ch for ch, _, _ in chars) if chars else "No risky characters detected.",
    )

    add(
        "Link shortener",
        "Yes" if report["is_shortener"] else "No",
        "bad" if report["is_shortener"] else "good",
        "Shorteners hide the real destination." if report["is_shortener"] else "Not a known shortener.",
    )

    add(
        "Character randomness",
        f"{report['entropy']:.2f}",
        "warn" if report["entropy"] > 4.2 else "good",
        "High entropy can indicate auto-generated or obfuscated hosts.",
    )
    return rows


def caveats(url: str) -> list[str]:
    return template_notes(url)


def feature_label(name: str) -> str:
    return FEATURE_TEXT.get(name, name)
