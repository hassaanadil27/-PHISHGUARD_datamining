"""Central configuration for the PhishGuard project.

Everything downstream imports paths, the random seed, the modelling target and
the feature groups from here so that notebooks, scripts and the app stay
consistent.
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
SPLITS = DATA / "splits"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
METRICS = RESULTS / "metrics"
TABLES = RESULTS / "tables"
RQ = RESULTS / "research_questions"
REPORTS = RESULTS / "reports"

for _p in (FIGURES, METRICS, TABLES, RQ, REPORTS):
    _p.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
SEED = 42
SPLIT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}

# --------------------------------------------------------------------------- #
# Targets
# --------------------------------------------------------------------------- #
# The original PhiUSIIL label is 1 = legitimate, 0 = phishing. We keep that
# column untouched and model the derived ``is_phishing`` (1 = phishing) so that
# a positive prediction always means "phishing".
ORIGINAL_TARGET = "label"
TARGET = "is_phishing"

ID_COLUMNS = ["FILENAME", "URL", "Domain", "TLD", "Title", "registered_domain"]
TARGET_COLUMNS = [ORIGINAL_TARGET, TARGET]

# --------------------------------------------------------------------------- #
# Feature groups
# --------------------------------------------------------------------------- #
# 45 URL-string features computed without visiting the site (the derived block
# stored in the split parquet files).
URL_DERIVED = [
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

# The team's original 19-feature URL-only set (all available from the URL text).
URL_ONLY_ORIGINAL = [
    "URLLength", "DomainLength", "IsDomainIP", "TLDLength", "NoOfSubDomain",
    "CharContinuationRate", "HasObfuscation", "NoOfObfuscatedChar",
    "ObfuscationRatio", "NoOfLettersInURL", "LetterRatioInURL",
    "NoOfDegitsInURL", "DegitRatioInURL", "NoOfEqualsInURL",
    "NoOfQMarkInURL", "NoOfAmpersandInURL", "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL", "IsHTTPS",
]

# Post-visit / page-content features: these require fetching and rendering the
# page, so a deployed URL-only detector must never depend on them.
PAGE_CONTENT = [
    "LineOfCode", "LargestLineLength", "HasTitle", "DomainTitleMatchScore",
    "URLTitleMatchScore", "HasFavicon", "Robots", "IsResponsive",
    "NoOfURLRedirect", "NoOfSelfRedirect", "HasDescription", "NoOfPopup",
    "NoOfiFrame", "HasExternalFormSubmit", "HasSocialNet", "HasSubmitButton",
    "HasHiddenFields", "HasPasswordField", "Bank", "Pay", "Crypto",
    "HasCopyrightInfo", "NoOfImage", "NoOfCSS", "NoOfJS", "NoOfSelfRef",
    "NoOfEmptyRef", "NoOfExternalRef",
]

# Shortcut / leakage-suspect features named in the project proposal.
LEAKAGE_SUSPECTS = ["URLSimilarityIndex", "IsHTTPS", "LineOfCode", "NoOfImage"]

# All numeric original-dataset features (excludes strings and targets).
FULL_FEATURES = [
    "URLLength", "DomainLength", "IsDomainIP", "URLSimilarityIndex",
    "CharContinuationRate", "TLDLegitimateProb", "URLCharProb", "TLDLength",
    "NoOfSubDomain", "HasObfuscation", "NoOfObfuscatedChar", "ObfuscationRatio",
    "NoOfLettersInURL", "LetterRatioInURL", "NoOfDegitsInURL", "DegitRatioInURL",
    "NoOfEqualsInURL", "NoOfQMarkInURL", "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL", "SpacialCharRatioInURL", "IsHTTPS",
] + PAGE_CONTENT

# Full set with the named shortcut features removed.
LEAKAGE_CONTROLLED = [c for c in FULL_FEATURES if c not in LEAKAGE_SUSPECTS]

# URL-only without the HTTPS shortcut (the proposal reports this separately).
URL_ONLY_NO_HTTPS = [c for c in URL_DERIVED if c != "is_https"]

FEATURE_SETS = {
    "full": FULL_FEATURES,
    "leakage_controlled": LEAKAGE_CONTROLLED,
    "url_only": URL_DERIVED,
    "url_only_original": URL_ONLY_ORIGINAL,
    "url_only_no_https": URL_ONLY_NO_HTTPS,
}

# --------------------------------------------------------------------------- #
# Model artefacts
# --------------------------------------------------------------------------- #
BUNDLE_PATH = MODELS / "phishguard_bundle.joblib"
THRESHOLD_PATH = MODELS / "threshold.json"
METADATA_PATH = MODELS / "model_metadata.json"

SAFETY_NOTE = (
    "URLs are treated as text only. The app never opens, requests, resolves or "
    "scrapes a submitted URL, and never renders it as a clickable link."
)
