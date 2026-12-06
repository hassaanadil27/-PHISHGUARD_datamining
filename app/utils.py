"""Small, safety-focused helpers for the PhishGuard Streamlit app."""
from __future__ import annotations

import html
import ipaddress
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd
import streamlit as st

try:  # package import (tests)
    from .theme import ACCENT, BORDER, DANGER, MUTED, PANEL, TEXT, WARNING, CSS
except ImportError:  # script import
    from theme import ACCENT, BORDER, DANGER, MUTED, PANEL, TEXT, WARNING, CSS  # type: ignore

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"
METRICS = RESULTS / "metrics"
RQ = RESULTS / "research_questions"
APP_DATA = RESULTS / "app"
DATA = ROOT / "data"

MAX_URL_LENGTH = 2000
HISTORY_LIMIT = 200


def esc(text) -> str:
    """Escape untrusted text before inserting it into HTML."""
    return html.escape(str(text), quote=True)


@st.cache_data(show_spinner=False)
def read_json(path_str: str) -> dict:
    path = Path(path_str)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


@st.cache_data(show_spinner=False)
def read_csv(path_str: str) -> pd.DataFrame:
    path = Path(path_str)
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def pct(value, digits: int = 1) -> str:
    try:
        return f"{float(value) * 100:.{digits}f}%"
    except Exception:
        return "—"


def num(value, digits: int = 3) -> str:
    try:
        return f"{float(value):,.{digits}f}"
    except Exception:
        return "—"


def validate_url_input(value: str) -> str:
    """Return a normalised URL string or raise ``ValueError`` for bad input.

    The check is intentionally conservative and never performs DNS resolution
    or a network request. It accepts http(s) URLs, bare domains and IP
    addresses, and rejects empty input, whitespace, control characters,
    non-web schemes and unparseable hosts.
    """
    raw = str(value or "").strip()
    if not raw:
        raise ValueError("Please paste a URL first.")
    if len(raw) > MAX_URL_LENGTH:
        raise ValueError(f"That URL is too long (more than {MAX_URL_LENGTH} characters).")
    if any(ch.isspace() for ch in raw):
        raise ValueError("A URL cannot contain spaces. Remove the spaces and try again.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        raise ValueError("That URL contains control characters.")
    if "\\" in raw:
        raise ValueError("That URL contains a backslash. Use forward slashes.")

    lowered = raw.lower()
    if lowered.startswith(("javascript:", "data:", "file:", "vbscript:", "about:")):
        raise ValueError("Only http:// and https:// URLs can be scanned.")

    candidate = raw if "://" in raw else f"https://{raw}"
    try:
        parts = urlsplit(candidate)
    except ValueError as exc:
        raise ValueError(
            "That URL could not be parsed. Check the format and try again."
        ) from exc

    if parts.scheme.lower() not in {"http", "https"}:
        raise ValueError("Only http:// and https:// URLs can be scanned.")

    host = (parts.hostname or "").strip().strip(".")
    if not host:
        raise ValueError(
            "That URL has no host. Enter a full URL such as https://example.com/login."
        )
    if any(ch in host for ch in " _"):
        raise ValueError("That URL has an invalid host. Check the domain and try again.")

    is_ip = False
    try:
        ipaddress.ip_address(host)
        is_ip = True
    except ValueError:
        pass
    if not is_ip and host != "localhost" and "." not in host:
        raise ValueError(
            "Enter a full URL or domain, for example https://example.com/login."
        )
    return candidate


def _history_path() -> Path:
    """Path to the local scan history; overridable for tests and deployments."""
    override = os.environ.get("PHISHGUARD_HISTORY_PATH", "").strip()
    return Path(override) if override else APP_DATA / "scan_history.jsonl"


def load_history(limit: int = HISTORY_LIMIT) -> list[dict]:
    """Read local scan history, tolerating a missing or partially written file."""
    path = _history_path()
    if not path.exists():
        return []
    records: list[dict] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except Exception:
                    continue
                if isinstance(record, dict):
                    records.append(record)
    except Exception:
        return []
    records.sort(key=lambda record: str(record.get("evaluated_at", "")), reverse=True)
    return records[: max(1, int(limit))]


def _append_history(record: dict) -> None:
    path = _history_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        # A read-only filesystem must not stop a scan from returning a verdict.
        pass


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def init_history() -> None:
    if "history" not in st.session_state:
        st.session_state.history = load_history()


def reload_history() -> None:
    """Reload local scan history, e.g. after the top-bar refresh button."""
    st.session_state.history = load_history()


def add_history(prediction) -> None:
    """Persist a scan and add it to the current session history.

    ``prediction`` is an :class:`app.predictor.Prediction`. The record stores the
    model's actual risk band and predicted-class confidence so the verdict card,
    history table and dashboard counters agree.
    """
    init_history()
    now = datetime.now(timezone.utc)
    try:
        from .predictor import domain_report
    except ImportError:  # script import
        from predictor import domain_report  # type: ignore

    try:
        host = str(domain_report(prediction.url).get("host", ""))
    except Exception:
        host = ""

    verdict = "Phishing" if prediction.is_phishing else "Legitimate"
    risk_level = str(prediction.risk_level).title()
    if prediction.is_phishing:
        threat_type = "Credential phishing"
    elif risk_level == "Medium":
        threat_type = "Suspicious URL pattern"
    else:
        threat_type = "No phishing signal"

    record = {
        "record_id": f"SCAN-{uuid.uuid4().hex[:10].upper()}",
        "evaluated_at": now.replace(microsecond=0).isoformat(),
        "url": prediction.url,
        "host": host,
        "actual_label": "—",
        "predicted_label": verdict,
        "phishing_probability": round(float(prediction.phishing_probability), 6),
        "threshold": round(float(prediction.threshold), 4),
        "risk_level": risk_level,
        "confidence": round(float(prediction.confidence), 6),
        "threat_type": threat_type,
        "detection_source": "Live scan",
        "correct": None,
        "url_length": len(str(prediction.url)),
    }
    st.session_state.history.insert(0, record)
    st.session_state.history = st.session_state.history[:HISTORY_LIMIT]
    _append_history(record)


def clear_history() -> None:
    """Clear both the in-memory session history and the local history file."""
    st.session_state.history = []
    try:
        path = _history_path()
        if path.exists():
            path.unlink()
    except Exception:
        pass


def topbar(breadcrumb: str, title: str, subtitle: str = "") -> None:
    st.markdown(
        f"""
        <div class="pg-topbar">
          <div>
            <div class="pg-crumb">PhishGuard <span style="color:{MUTED};">/</span> <strong>{esc(breadcrumb)}</strong></div>
            <div class="pg-page-title">{esc(title)}</div>
            <div class="pg-page-sub">{esc(subtitle)}</div>
          </div>
          <div class="pg-top-actions">
            <span class="pg-pill live"><span class="pg-status-dot"></span> Model online</span>
            <span class="pg-pill">URL-text only</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section(title: str, meta: str = "") -> None:
    meta_html = f'<span class="pg-section-meta">{esc(meta)}</span>' if meta else ""
    st.markdown(
        f'<div class="pg-section"><span class="pg-section-title">{esc(title)}</span>{meta_html}</div>',
        unsafe_allow_html=True,
    )


def stat_card(label: str, value: str, note: str = "", icon: str = "◈", tone: str = "") -> str:
    return f"""
    <div class="pg-stat">
      <div class="pg-stat-icon" style="{'color:' + DANGER + ';border-color:rgba(255,92,108,.22);background:rgba(255,92,108,.08);' if tone == 'danger' else ('color:' + WARNING + ';border-color:rgba(245,185,66,.22);background:rgba(245,185,66,.08);' if tone == 'warn' else '')}">{esc(icon)}</div>
      <div class="pg-stat-label">{esc(label)}</div>
      <div class="pg-stat-value" style="{'color:' + DANGER if tone == 'danger' else ('color:' + WARNING if tone == 'warn' else '')}">{esc(value)}</div>
      <div class="pg-stat-note">{note}</div>
    </div>
    """


def badge(label: str, kind: str = "neutral") -> str:
    return f'<span class="pg-badge {esc(kind)}">{esc(label)}</span>'


def verdict_banner(
    is_phishing: bool,
    probability: float,
    threshold: float,
    risk_level: str | None = None,
) -> str:
    level = (risk_level or ("HIGH" if is_phishing else "LOW")).upper()
    if is_phishing:
        return f"""
        <div class="pg-verdict phish">
          <div class="pg-verdict-label">Model verdict · threshold {threshold:.2f}</div>
          <p class="pg-verdict-title">PHISHING DETECTED</p>
          <div class="pg-verdict-desc">Risk score {probability * 100:.1f} / 100.
          Do not enter credentials or financial information on this site.</div>
        </div>
        """
    if level == "MEDIUM":
        return f"""
        <div class="pg-verdict warn">
          <div class="pg-verdict-label">Model verdict · threshold {threshold:.2f}</div>
          <p class="pg-verdict-title">SUSPICIOUS URL</p>
          <div class="pg-verdict-desc">Risk score {probability * 100:.1f} / 100.
          The score is below the alert threshold but close enough to warrant caution.
          Verify the domain before entering credentials.</div>
        </div>
        """
    return f"""
    <div class="pg-verdict safe">
      <div class="pg-verdict-label">Model verdict · threshold {threshold:.2f}</div>
      <p class="pg-verdict-title">LEGITIMATE URL</p>
      <div class="pg-verdict-desc">Risk score {probability * 100:.1f} / 100.
      No strong phishing signal was found. This is a model estimate, not a guarantee.</div>
    </div>
    """


def card(title: str, value: str, note: str = "") -> str:
    return f"""
    <div class="pg-card">
      <div class="pg-card-title">{esc(title)}</div>
      <div class="pg-card-value">{esc(value)}</div>
      <div class="pg-card-note">{esc(note)}</div>
    </div>
    """


def panel_header(title: str, subtitle: str = "", chip: str = "") -> str:
    chip_html = f'<span class="pg-panel-chip">{esc(chip)}</span>' if chip else ""
    return f"""
    <div class="pg-panel-head">
      <div>
        <div class="pg-panel-title">{esc(title)}</div>
        <div class="pg-panel-sub">{esc(subtitle)}</div>
      </div>
      {chip_html}
    </div>
    """


def table_html(rows: list[dict], columns: list[str]) -> str:
    """Render a compact, escaped HTML table. URLs are never links."""
    head = "".join(f"<th>{esc(c)}</th>" for c in columns)
    body = []
    for row in rows:
        cells = []
        for col in columns:
            value = row.get(col, "")
            if isinstance(value, str) and value.startswith("<span class=\"pg-badge"):
                cells.append(f"<td>{value}</td>")
            elif col == "URL / Domain":
                cells.append(f'<td><div class="pg-url pg-mono">{esc(value)}</div></td>')
            elif col == "Confidence":
                try:
                    width = max(3, min(100, float(str(value).replace("%", ""))))
                except Exception:
                    width = 0
                cells.append(
                    f'<td><span class="pg-confidence"><span class="pg-confidence-bar"><span style="width:{width}%"></span></span>{esc(value)}</span></td>'
                )
            elif col == "Action":
                cells.append(f'<td><span class="pg-table-action">{esc(value)}</span></td>')
            else:
                cells.append(f"<td>{esc(value)}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return (
        '<div class="pg-table-wrap"><table class="pg-table"><thead><tr>'
        + head
        + "</tr></thead><tbody>"
        + "".join(body)
        + "</tbody></table></div>"
    )


def triangle_distribution(counts: dict[str, int]) -> str:
    """Custom SVG triangle for High / Medium / Low risk counts."""
    high = int(counts.get("High", 0))
    medium = int(counts.get("Medium", 0))
    low = int(counts.get("Low", 0))
    total = max(high + medium + low, 1)

    def share(v: int) -> float:
        return v / total

    return f"""
    <div class="pg-triangle-wrap">
      <svg class="pg-triangle" viewBox="0 0 320 260" role="img" aria-label="Threat distribution triangle">
        <defs>
          <linearGradient id="pgHigh" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stop-color="#FF5C6C" stop-opacity="0.95"/>
            <stop offset="100%" stop-color="#9B2634" stop-opacity="0.75"/>
          </linearGradient>
          <linearGradient id="pgMed" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stop-color="#F5B942" stop-opacity="0.95"/>
            <stop offset="100%" stop-color="#8A5B10" stop-opacity="0.70"/>
          </linearGradient>
          <linearGradient id="pgLow" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stop-color="#00D9C4" stop-opacity="0.90"/>
            <stop offset="100%" stop-color="#00675C" stop-opacity="0.70"/>
          </linearGradient>
          <filter id="pgGlow" x="-30%" y="-30%" width="160%" height="160%">
            <feGaussianBlur stdDeviation="5" result="blur"/>
            <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
          </filter>
        </defs>
        <polygon points="160,18 302,242 18,242" fill="rgba(0,217,196,0.035)" stroke="rgba(0,217,196,0.30)" stroke-width="1.2"/>
        <polygon points="160,18 213,108 107,108" fill="url(#pgHigh)" filter="url(#pgGlow)"/>
        <polygon points="107,108 213,108 160,242" fill="url(#pgMed)" opacity="0.92"/>
        <polygon points="107,108 160,242 18,242" fill="url(#pgLow)" opacity="0.92"/>
        <polygon points="213,108 302,242 160,242" fill="url(#pgLow)" opacity="0.92"/>
        <line x1="160" y1="18" x2="160" y2="242" stroke="rgba(4,37,34,0.55)" stroke-width="2"/>
        <line x1="107" y1="108" x2="213" y2="108" stroke="rgba(4,37,34,0.55)" stroke-width="2"/>
        <text x="160" y="88" text-anchor="middle" fill="#fff" font-size="18" font-weight="800">{high}</text>
        <text x="160" y="102" text-anchor="middle" fill="rgba(255,255,255,0.75)" font-size="8" letter-spacing="1.2">HIGH RISK</text>
        <text x="160" y="194" text-anchor="middle" fill="#fff" font-size="18" font-weight="800">{medium}</text>
        <text x="160" y="208" text-anchor="middle" fill="rgba(255,255,255,0.75)" font-size="8" letter-spacing="1.2">MEDIUM</text>
        <text x="77" y="229" text-anchor="middle" fill="#fff" font-size="16" font-weight="800">{low}</text>
        <text x="77" y="242" text-anchor="middle" fill="rgba(255,255,255,0.75)" font-size="7" letter-spacing="1.1">LOW</text>
        <text x="242" y="229" text-anchor="middle" fill="rgba(229,242,240,0.80)" font-size="9">{share(low) * 100:.1f}%</text>
      </svg>
    </div>
    <div class="pg-triangle-legend">
      <span class="pg-legend-item"><span class="pg-legend-dot" style="background:#FF5C6C;"></span>High · {high}</span>
      <span class="pg-legend-item"><span class="pg-legend-dot" style="background:#F5B942;"></span>Medium · {medium}</span>
      <span class="pg-legend-item"><span class="pg-legend-dot" style="background:#00D9C4;"></span>Low · {low}</span>
    </div>
    """


def footer() -> None:
    st.markdown(
        '<div class="pg-footer">PhishGuard · DS-311 Data Mining · Group 4 · '
        "URL-text-only analysis · No network requests · No active links</div>",
        unsafe_allow_html=True,
    )
