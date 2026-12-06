# PhishGuard — AI-Powered Phishing URL Detection System
# ---------------------------------------------------------------------------
# SAFETY: URLs are analysed as strings only. The app never opens, requests,
# resolves or scrapes a submitted URL, and never renders one as a link.
# ---------------------------------------------------------------------------
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
for _p in (str(BASE), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from app.explanations import (
    caveats,
    contribution_frame,
    protective_factors,
    signal_rows,
    text_clues,
    top_reasons,
)
from app.predictor import (
    PhishGuardPredictor,
    domain_report,
    load_metadata,
    load_predictor,
    recommendations,
    risk_band,
)
from app.theme import ACCENT, ACCENT_DARK, AMBER, BORDER, DANGER, INFO, MUTED, PANEL, TEXT, WARNING
from app.utils import (
    APP_DATA,
    DATA,
    FIGURES,
    METRICS,
    RQ,
    TABLES,
    add_history,
    badge,
    card,
    clear_history,
    esc,
    footer,
    init_history,
    inject_css,
    num,
    panel_header,
    pct,
    read_csv,
    read_json,
    reload_history,
    section,
    stat_card,
    table_html,
    topbar,
    triangle_distribution,
    validate_url_input,
    verdict_banner,
)

from url_features import FEATURE_NAMES, FEATURE_TEXT, url_features

# --------------------------------------------------------------------------- #
# Page setup
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="PhishGuard — Threat Intelligence",
    page_icon="🛡",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_css()
init_history()

predictor = load_predictor()
metadata = load_metadata()
DEFAULT_THRESHOLD = float(predictor.threshold)
if "threshold" not in st.session_state:
    st.session_state.threshold = DEFAULT_THRESHOLD
threshold = float(st.session_state.threshold)
if "page" not in st.session_state:
    st.session_state.page = "Dashboard"
if "last_refresh" not in st.session_state:
    st.session_state.last_refresh = datetime.now(timezone.utc)

PLOT_CFG = {"displayModeBar": False, "responsive": True}

EXAMPLES = [
    ("PayPal home", "https://www.paypal.com", "✓"),
    ("Look-alike login", "http://www.paypal.com.verify-account.secure-login.tk/session", "!"),
    ("Account deep link", "https://www.paypal.com/account/settings", "✓"),
    ("Raw IP login", "http://192.168.10.24/login/verify.php?account=update", "!"),
]

NAV_GROUPS = [
    (
        "OVERVIEW",
        [
            ("Dashboard", ":material/space_dashboard:"),
            ("Analytics", ":material/insights:"),
        ],
    ),
    (
        "THREAT INTELLIGENCE",
        [
            ("Detected Threats", ":material/gpp_bad:"),
            ("Suspicious Domains", ":material/language:"),
            ("Detection History", ":material/history:"),
            ("Threat Reports", ":material/description:"),
        ],
    ),
    (
        "OPERATIONS",
        [
            ("Model Performance", ":material/speed:"),
            ("Research Insights", ":material/science:"),
        ],
    ),
    (
        "ADMINISTRATION",
        [
            ("Settings", ":material/settings:"),
            ("Profile", ":material/account_circle:"),
        ],
    ),
]


# --------------------------------------------------------------------------- #
# Data helpers
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def load_activity() -> pd.DataFrame:
    frame = read_csv(str(APP_DATA / "benchmark_activity.csv")).copy()
    if frame.empty:
        return frame
    frame["evaluated_at"] = pd.to_datetime(frame["evaluated_at"], errors="coerce", utc=True)
    frame["host"] = frame["host"].fillna("").astype(str)
    frame["url"] = frame["url"].fillna("").astype(str)
    frame["predicted_label"] = frame["predicted_label"].fillna("Legitimate")
    frame["risk_level"] = frame["risk_level"].fillna("Low")
    for col in ("phishing_probability", "confidence", "threshold"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce").fillna(0.0)
    return frame


@st.cache_data(show_spinner=False)
def load_activity_summary() -> dict:
    return read_json(str(APP_DATA / "benchmark_activity_summary.json"))


def session_frame() -> pd.DataFrame:
    frame = pd.DataFrame(st.session_state.get("history", []))
    if frame.empty:
        return frame
    frame = frame.copy()
    frame["evaluated_at"] = pd.to_datetime(frame["evaluated_at"], errors="coerce", utc=True)
    if "host" not in frame.columns:
        frame["host"] = ""
    if "url_length" not in frame.columns:
        frame["url_length"] = frame["url"].astype(str).str.len()
    for col in ("phishing_probability", "confidence", "threshold"):
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce").fillna(0.0)
    return frame


def combined_records() -> pd.DataFrame:
    activity = load_activity()
    session = session_frame()
    frames = []
    if not session.empty:
        session["record_origin"] = "Live session"
        frames.append(session)
    if not activity.empty:
        activity = activity.copy()
        activity["record_origin"] = "Benchmark"
        frames.append(activity)
    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True, sort=False)
    combined["evaluated_at"] = pd.to_datetime(combined["evaluated_at"], errors="coerce", utc=True)
    combined["host"] = combined["host"].fillna("").astype(str)
    combined["url"] = combined["url"].fillna("").astype(str)
    combined["predicted_label"] = combined["predicted_label"].fillna("Legitimate")
    combined["risk_level"] = combined["risk_level"].fillna("Low")
    combined["threat_type"] = combined["threat_type"].fillna("No phishing signal")
    combined["detection_source"] = combined["detection_source"].fillna("Benchmark")
    combined["confidence"] = pd.to_numeric(combined["confidence"], errors="coerce").fillna(0.0)
    combined["phishing_probability"] = pd.to_numeric(
        combined["phishing_probability"], errors="coerce"
    ).fillna(0.0)
    return combined.sort_values("evaluated_at", ascending=False, na_position="last").reset_index(drop=True)


def metrics() -> dict:
    return read_json(str(METRICS / "final_test_metrics.json"))


def pipeline_summary() -> dict:
    return read_json(str(METRICS / "pipeline_summary.json"))


def fmt_date(value) -> str:
    try:
        ts = pd.to_datetime(value, utc=True)
        return ts.strftime("%d %b · %H:%M")
    except Exception:
        return "—"


def classification_badge(label: str) -> str:
    if str(label).lower().startswith("phish"):
        return badge("Phishing", "phish")
    if str(label).lower().startswith("susp"):
        return badge("Suspicious", "suspicious")
    return badge("Legitimate", "safe")


def risk_badge(level: str) -> str:
    level = str(level).lower()
    if level == "high":
        return badge("High", "phish")
    if level == "medium":
        return badge("Medium", "suspicious")
    return badge("Low", "safe")


def filtered_records(records: pd.DataFrame, query: str = "") -> pd.DataFrame:
    if records.empty:
        return records
    if query:
        mask = (
            records["url"].astype(str).str.contains(query, case=False, na=False)
            | records["host"].astype(str).str.contains(query, case=False, na=False)
        )
        records = records[mask]
    return records


def record_rows(records: pd.DataFrame, limit: int = 8) -> list[dict]:
    rows = []
    for _, row in records.head(limit).iterrows():
        rows.append(
            {
                "Classification": classification_badge(row.get("predicted_label", "Legitimate")),
                "URL / Domain": row.get("url", ""),
                "Threat Type": row.get("threat_type", "No phishing signal"),
                "Date": fmt_date(row.get("evaluated_at")),
                "Detection Source": row.get("detection_source", "Benchmark"),
                "Confidence": f"{float(row.get('confidence', 0)) * 100:.0f}%",
                "Action": "View details",
            }
        )
    return rows


def style_fig(fig: go.Figure, height: int = 300) -> None:
    fig.update_layout(
        height=height,
        margin=dict(l=6, r=6, t=18, b=6),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", color=TEXT, size=11),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            x=0,
            font=dict(size=10, color=MUTED),
            bgcolor="rgba(0,0,0,0)",
        ),
        hoverlabel=dict(bgcolor=PANEL, font=dict(color=TEXT, size=11), bordercolor=BORDER),
    )
    fig.update_xaxes(
        gridcolor="rgba(229,242,240,0.055)",
        zeroline=False,
        linecolor="rgba(229,242,240,0.08)",
        tickfont=dict(color=MUTED, size=10),
    )
    fig.update_yaxes(
        gridcolor="rgba(229,242,240,0.055)",
        zeroline=False,
        linecolor="rgba(229,242,240,0.08)",
        tickfont=dict(color=MUTED, size=10),
    )
    st.plotly_chart(fig, use_container_width=True, config=PLOT_CFG)


def trend_figure(activity: pd.DataFrame, window: str) -> go.Figure:
    frame = activity.copy()
    if frame.empty:
        return go.Figure()
    batches = sorted(frame["batch"].dropna().unique().tolist())
    if window == "Last 5 batches":
        batches = batches[-5:]
    elif window == "Last 10 batches":
        batches = batches[-10:]
    frame = frame[frame["batch"].isin(batches)]
    grouped = (
        frame.groupby("batch", as_index=False)
        .agg(
            scanned=("record_id", "count"),
            phishing=("predicted_label", lambda s: int((s == "Phishing").sum())),
            legitimate=("predicted_label", lambda s: int((s == "Legitimate").sum())),
        )
        .sort_values("batch")
    )
    fig = go.Figure()
    for name, column, colour in [
        ("Scanned", "scanned", MUTED),
        ("Phishing", "phishing", DANGER),
        ("Legitimate", "legitimate", ACCENT),
    ]:
        fig.add_trace(
            go.Scatter(
                x=grouped["batch"],
                y=grouped[column],
                mode="lines",
                line=dict(color=colour, width=8),
                opacity=0.10,
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=grouped["batch"],
                y=grouped[column],
                name=name,
                mode="lines+markers",
                line=dict(color=colour, width=2.1, shape="spline", smoothing=1.15),
                marker=dict(size=4, color=colour, line=dict(width=0)),
                hovertemplate=f"{name}: %{{y}}<extra></extra>",
            )
        )
    fig.update_layout(xaxis_title="Evaluation batch", yaxis_title="URLs")
    return fig


def class_donut(metrics_payload: dict) -> go.Figure:
    phishing = int(metrics_payload.get("n_phishing", 0))
    legitimate = int(metrics_payload.get("n_legitimate", 0))
    fig = go.Figure(
        go.Pie(
            labels=["Legitimate", "Phishing"],
            values=[legitimate, phishing],
            hole=0.68,
            marker=dict(colors=[ACCENT, DANGER], line=dict(color=PANEL, width=2)),
            textinfo="none",
            hovertemplate="%{label}: %{value:,}<extra></extra>",
        )
    )
    fig.add_annotation(
        text=f"<b>{legitimate + phishing:,}</b><br><span style='font-size:9px;color:{MUTED};'>TEST URLS</span>",
        showarrow=False,
        font=dict(color=TEXT, size=20),
    )
    return fig


def confusion_figure(metrics_payload: dict) -> go.Figure:
    tn, fp = int(metrics_payload.get("tn", 0)), int(metrics_payload.get("fp", 0))
    fn, tp = int(metrics_payload.get("fn", 0)), int(metrics_payload.get("tp", 0))
    fig = go.Figure(
        go.Heatmap(
            z=[[tn, fp], [fn, tp]],
            x=["Predicted legitimate", "Predicted phishing"],
            y=["Actual legitimate", "Actual phishing"],
            text=[[f"{tn:,}", f"{fp:,}"], [f"{fn:,}", f"{tp:,}"]],
            texttemplate="%{text}",
            colorscale=[[0, "#0B2422"], [0.55, "#0B6B61"], [1, ACCENT]],
            showscale=False,
            hovertemplate="%{y} → %{x}: %{z:,}<extra></extra>",
        )
    )
    return fig


# --------------------------------------------------------------------------- #
# Top bar and sidebar
# --------------------------------------------------------------------------- #
def render_topbar(
    title: str,
    subtitle: str,
    breadcrumb: str = "Overview",
    show_search: bool = True,
) -> str:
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
            <span class="pg-pill">Threshold {threshold:.2f}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    search_col, notif_col, profile_col = st.columns(
        [3.8, 0.52, 0.62], gap="small", vertical_alignment="center"
    )
    with search_col:
        if show_search:
            st.text_input(
                "Search",
                key="global_search",
                placeholder="Filter records by URL or domain…",
                label_visibility="collapsed",
                help="This filters the record tables on this page. To score a new URL, use the scanner on the Dashboard.",
            )
    with notif_col:
        with st.popover(":material/notifications:", help="Notifications"):
            st.markdown("**Recent alerts**")
            records = combined_records()
            alerts = records[records["predicted_label"] == "Phishing"].head(4) if not records.empty else pd.DataFrame()
            if alerts.empty:
                st.caption("No phishing alerts in the current session or benchmark sample.")
            else:
                for _, row in alerts.iterrows():
                    st.markdown(
                        f"{badge('Phishing', 'phish')} &nbsp; `{esc(row['host'] or row['url'])[:42]}`"
                        f"<br><span style='color:{MUTED};font-size:0.7rem;'>{fmt_date(row['evaluated_at'])} · "
                        f"{float(row['confidence']) * 100:.0f}% confidence</span>",
                        unsafe_allow_html=True,
                    )
    with profile_col:
        with st.popover(":material/account_circle:", help="Profile"):
            st.markdown("**PhishGuard · Group 4**")
            st.caption("Ayesha Alam · Sara Ilyas · Hassaan Adil")
            st.markdown("DS-311 Data Mining · BS Artificial Intelligence")
            st.caption("URL-text-only analysis. No network requests.")
    st.caption(f"Last refreshed {st.session_state.last_refresh.strftime('%H:%M UTC')} · all data is local")
    return str(st.session_state.get("global_search", "")).strip()


with st.sidebar:
    st.markdown(
        '<div class="pg-brand"><div class="pg-brand-mark">◈</div>'
        '<div><div class="pg-brand-name">PhishGuard</div>'
        '<div class="pg-brand-sub">Threat intelligence</div></div></div>',
        unsafe_allow_html=True,
    )
    for group, items in NAV_GROUPS:
        st.markdown(f'<div class="pg-nav-label">{group}</div>', unsafe_allow_html=True)
        for label, icon in items:
            active = st.session_state.page == label
            if st.button(
                f"{icon}  {label}",
                key=f"nav_{label}",
                use_container_width=True,
                type="primary" if active else "secondary",
            ):
                st.session_state.page = label
                st.rerun()
    st.divider()
    st.markdown('<div class="pg-nav-label">ALERT SENSITIVITY</div>', unsafe_allow_html=True)
    st.caption(f"Threshold **{threshold:.2f}** · saved {DEFAULT_THRESHOLD:.2f}")
    st.markdown(
        f"""
        <div class="pg-system">
          <div class="pg-system-title">System status</div>
          <div class="pg-system-row"><span><span class="pg-status-dot"></span>AI engine</span><span>Loaded</span></div>
          <div class="pg-system-row"><span><span class="pg-status-dot"></span>Inference</span><span>Local</span></div>
          <div class="pg-system-row"><span><span class="pg-status-dot warn"></span>Network</span><span>Disabled</span></div>
          <div class="pg-system-row"><span><span class="pg-status-dot"></span>Features</span><span>{metadata.get('n_features', 45)}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("URLs are text only. Nothing is opened or fetched.")


# --------------------------------------------------------------------------- #
# Dashboard
# --------------------------------------------------------------------------- #
def _queue_dashboard_scan(url: str) -> None:
    """Set the dashboard input and request a scan before the next rerun."""
    st.session_state["dashboard_url_input"] = str(url)
    st.session_state["dashboard_pending_scan"] = True


def _clear_dashboard_scan() -> None:
    """Reset the dashboard scanner without touching stored scan history."""
    st.session_state["dashboard_url_input"] = ""
    st.session_state.pop("dashboard_result", None)
    st.session_state.pop("dashboard_pending_scan", None)


def render_scan_result(prediction) -> None:
    """Render the full verdict and analysis details on the Dashboard."""
    probability = float(prediction.phishing_probability)
    is_phish = bool(prediction.is_phishing)
    risk = str(prediction.risk_level).upper()
    confidence = float(prediction.confidence)

    st.markdown(
        verdict_banner(is_phish, probability, threshold, risk),
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="pg-card-note" style="word-break:break-all;">'
        f'Analysed: <span class="pg-mono">{esc(prediction.url)}</span></div>',
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4, gap="small")
    m1.metric("Prediction", "Phishing" if is_phish else "Legitimate")
    m2.metric("Confidence", pct(confidence, 2))
    m3.metric("Risk level", risk.title())
    m4.metric("Phishing probability", pct(probability, 2))
    st.caption(
        "Confidence is the model's probability for the class it predicted, "
        f"not the distance from the {threshold:.2f} decision threshold."
    )

    gcol, dcol = st.columns([1, 1.45], gap="small")
    with gcol:
        with st.container(border=True):
            st.markdown(
                panel_header("Risk gauge", "Calibrated probability", "MODEL"),
                unsafe_allow_html=True,
            )
            gauge_colour = DANGER if is_phish else (AMBER if risk == "MEDIUM" else ACCENT)
            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=round(probability * 100, 2),
                    number={"suffix": "%", "font": {"color": gauge_colour, "size": 34}},
                    gauge={
                        "axis": {
                            "range": [0, 100],
                            "tickcolor": MUTED,
                            "tickfont": {"color": MUTED},
                        },
                        "bar": {"color": gauge_colour, "thickness": 0.30},
                        "bgcolor": "rgba(255,255,255,0.03)",
                        "borderwidth": 0,
                        "steps": [
                            {"range": [0, threshold * 50], "color": "rgba(0,217,196,0.15)"},
                            {
                                "range": [threshold * 50, threshold * 100],
                                "color": "rgba(245,185,66,0.12)",
                            },
                            {
                                "range": [threshold * 100, 100],
                                "color": "rgba(255,92,108,0.14)",
                            },
                        ],
                        "threshold": {
                            "line": {"color": "#E5F2F0", "width": 2},
                            "thickness": 0.8,
                            "value": threshold * 100,
                        },
                    },
                )
            )
            gauge.update_layout(
                height=235,
                margin=dict(l=18, r=18, t=20, b=8),
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color=TEXT, family="Inter"),
            )
            st.plotly_chart(gauge, use_container_width=True, config=PLOT_CFG)
    with dcol:
        report = domain_report(prediction.url)
        with st.container(border=True):
            st.markdown(
                panel_header(
                    "URL details",
                    "Parsed as text, never opened.",
                    "TEXT ONLY",
                ),
                unsafe_allow_html=True,
            )
            st.markdown(
                f"""
                <div class="pg-card" style="margin-top:10px;background:rgba(4,33,31,.55);">
                  <div class="pg-card-title">Analysed string</div>
                  <div class="pg-mono" style="color:{ACCENT};font-size:0.74rem;word-break:break-all;margin-top:4px;">{esc(prediction.url)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            d1, d2, d3 = st.columns(3)
            d1.metric("Phishing", pct(probability, 2))
            d2.metric("Legitimate", pct(1 - probability, 2))
            d3.metric("Confidence", pct(confidence, 2))
            st.caption(
                f"Host **{esc(report['host'] or '—')}** · scheme **{esc(report['scheme'] or '—')}** · "
                f"path **{esc(report['path'] or '/')[:60]}**"
            )

    tab_why, tab_signals, tab_features = st.tabs(
        ["Why this verdict", "URL signals", "All features"]
    )
    with tab_why:
        try:
            table = contribution_frame(predictor, prediction.url)
            table = table.copy()
            table["abs"] = table["effect_on_score"].abs()
            top = (
                table.sort_values("abs", ascending=False)
                .head(9)
                .sort_values("effect_on_score")
            )
            fig = go.Figure(
                go.Bar(
                    x=top["effect_on_score"],
                    y=top["meaning"],
                    orientation="h",
                    marker_color=[
                        DANGER if value > 0 else ACCENT
                        for value in top["effect_on_score"]
                    ],
                    hovertemplate="%{y}: %{x:.2f} log-odds<extra></extra>",
                )
            )
            fig.add_vline(
                x=0, line_color="rgba(229,242,240,0.20)", line_width=1
            )
            fig.update_layout(
                title="What moved the feature model",
                xaxis_title="Push towards phishing →",
            )
            style_fig(fig, height=330)
            rcol, pcol = st.columns(2)
            with rcol:
                st.markdown("**Signals raising risk**")
                reasons = top_reasons(predictor, prediction.url)
                if reasons:
                    for meaning, value in reasons:
                        st.markdown(f"- **{esc(meaning)}** · +{value:.2f} log-odds")
                else:
                    st.write("No single URL trait raises the risk strongly.")
            with pcol:
                st.markdown("**Signals lowering risk**")
                protect = protective_factors(predictor, prediction.url)
                if protect:
                    for meaning, value in protect:
                        st.markdown(f"- **{esc(meaning)}** · {value:.2f} log-odds")
                else:
                    st.write("No strong protective trait detected.")
            clues = text_clues(predictor, prediction.url)
            st.markdown("**Character patterns noticed by the text model**")
            if clues:
                for piece, value in clues:
                    st.code(f"{piece}   (push +{value:.2f})", language=None)
            else:
                st.write("No character pattern pushed towards phishing.")
            st.caption("Explanations are approximations, not causal proof.")
        except Exception as exc:
            st.info(f"Explanation unavailable for this input: {exc}")
    with tab_signals:
        for row in signal_rows(prediction.url):
            colour = {"good": ACCENT, "warn": AMBER, "bad": DANGER}[row["status"]]
            st.markdown(
                f"""
                <div class="pg-card" style="margin-bottom:7px;padding:10px 13px;">
                  <div style="display:flex;justify-content:space-between;gap:12px;">
                    <span style="color:{MUTED};font-size:0.76rem;">{esc(row['label'])}</span>
                    <span style="color:{colour};font-weight:750;font-size:0.78rem;">{esc(row['value'])}</span>
                  </div>
                  <div class="pg-card-note">{esc(row['detail'])}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        notes = caveats(prediction.url)
        if notes:
            st.warning(
                "Training-data caveat: PhiUSIIL legitimate URLs are mostly bare home pages. "
                "This URL differs, so part of the score can reflect its shape rather than phishing intent."
            )
            for note in notes:
                st.write("- " + note)
    with tab_features:
        feats = url_features(prediction.url)
        frame = pd.DataFrame(
            {
                "feature": [FEATURE_TEXT[key] for key in FEATURE_NAMES],
                "value": [round(feats[key], 4) for key in FEATURE_NAMES],
            }
        )
        st.dataframe(frame, hide_index=True, use_container_width=True, height=360)

    section("Recommended action")
    for rec in recommendations(prediction):
        st.markdown(f"- {rec}")
    st.info(
        "PhishGuard never proves a site is safe. Treat a low score as 'no known signal', not a guarantee."
    )


def render_dashboard(query: str) -> None:
    query = render_topbar(
        "Dashboard",
        "Scan a URL and review detection posture, model activity and recent history.",
        "Overview",
        show_search=False,
    )
    test = metrics()
    activity = load_activity()
    records = combined_records()
    session = session_frame()

    total = len(records)
    phishing = (
        int((records["predicted_label"] == "Phishing").sum())
        if not records.empty
        else 0
    )
    legitimate = (
        int((records["predicted_label"] == "Legitimate").sum())
        if not records.empty
        else 0
    )

    section("Scan a URL", "the only place to submit a link for analysis")
    with st.container(border=True):
        st.markdown(
            panel_header(
                "Scan a URL",
                "Paste a link to score it as plain text. Nothing is opened, resolved or fetched.",
                "LIVE MODEL",
            ),
            unsafe_allow_html=True,
        )
        example_cols = st.columns(2)
        for index, (label, url, icon) in enumerate(EXAMPLES):
            with example_cols[index % 2]:
                st.button(
                    f"{icon} {label}",
                    key=f"dash_example_{label}",
                    use_container_width=True,
                    on_click=_queue_dashboard_scan,
                    args=(url,),
                )

        dash_url = st.text_input(
            "URL to scan",
            key="dashboard_url_input",
            placeholder="https://example.com/login",
            label_visibility="collapsed",
        )
        d1, d2 = st.columns([1.2, 1])
        dash_scan = d1.button(
            "Scan URL",
            type="primary",
            use_container_width=True,
            key="dashboard_scan",
        )
        d2.button(
            "Clear",
            use_container_width=True,
            key="dashboard_clear",
            on_click=_clear_dashboard_scan,
        )
        if st.session_state.pop("dashboard_pending_scan", False):
            dash_scan = True
        st.markdown(
            '<div class="pg-scanline" style="opacity:.55;"></div>',
            unsafe_allow_html=True,
        )

    if dash_scan:
        try:
            clean = validate_url_input(dash_url)
        except ValueError as exc:
            st.session_state.pop("dashboard_result", None)
            st.warning(str(exc))
        else:
            try:
                with st.spinner("Scanning URL text locally…"):
                    dash_prediction = predictor.predict(clean, threshold=threshold)
                st.session_state["dashboard_result"] = dash_prediction
                add_history(dash_prediction)
                st.rerun()
            except Exception as exc:  # model or feature failure must not crash the app
                st.session_state.pop("dashboard_result", None)
                st.error(f"Could not scan that URL safely: {exc}")

    dash_prediction = st.session_state.get("dashboard_result")
    if dash_prediction is not None:
        render_scan_result(dash_prediction)
    else:
        st.caption(
            f"Threshold {threshold:.2f} · {metadata.get('n_features', 45)} URL signals plus character n-grams · "
            "URL-text only, no network requests."
        )

    c1, c2, c3, c4 = st.columns(4, gap="small")
    with c1:
        st.markdown(
            stat_card(
                "Total URLs Scanned",
                f"{total:,}",
                "live scans + held-out sample",
                "◎",
            ),
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            stat_card(
                "Phishing Detected",
                f"{phishing:,}",
                f"at or above threshold {threshold:.2f}",
                "△",
                "danger",
            ),
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            stat_card(
                "Legitimate URLs",
                f"{legitimate:,}",
                "below the alert threshold",
                "✓",
            ),
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            stat_card(
                "Persisted Scans",
                f"{len(session):,}",
                f"local history · model accuracy {pct(test.get('accuracy', 0), 2)}",
                "◷",
            ),
            unsafe_allow_html=True,
        )

    section("Threat intelligence", "held-out benchmark sample")
    left, right = st.columns([1.72, 1], gap="small")
    with left:
        with st.container(border=True):
            st.markdown(
                panel_header(
                    "Threat Trend by Detection Type",
                    "Held-out evaluation batches. No synthetic trend data.",
                    "BENCHMARK",
                ),
                unsafe_allow_html=True,
            )
            window = st.selectbox(
                "Window",
                ["All batches", "Last 10 batches", "Last 5 batches"],
                label_visibility="collapsed",
                key="trend_window",
            )
            if activity.empty:
                st.markdown('<div class="pg-empty">Benchmark activity is not available.</div>', unsafe_allow_html=True)
            else:
                style_fig(trend_figure(activity, window), height=292)
    with right:
        with st.container(border=True):
            st.markdown(
                panel_header(
                    "Threat Distribution",
                    "Risk bands derived from model probability and the saved threshold.",
                    "SAMPLE",
                ),
                unsafe_allow_html=True,
            )
            counts = activity["risk_level"].value_counts().to_dict() if not activity.empty else {}
            st.markdown(triangle_distribution(counts), unsafe_allow_html=True)
            st.caption(
                f"High ≥ {threshold:.2f}; Medium ≥ {threshold * 0.5:.3f}; Low below that. "
                "Counts come from the 240-row held-out activity sample."
            )

    section("Recent URL Detection Activity", "filter past records or select one to inspect")
    filter_col, _ = st.columns([1, 2])
    with filter_col:
        history_filter = st.selectbox(
            "Filter scan history",
            ["All records", "Phishing", "Legitimate", "High risk", "Medium risk", "Low risk"],
            key="dashboard_history_filter",
            help="Filters existing records only; it does not submit or scan a URL.",
        )
    recent = records
    if history_filter == "Phishing":
        recent = recent[recent["predicted_label"] == "Phishing"]
    elif history_filter == "Legitimate":
        recent = recent[recent["predicted_label"] == "Legitimate"]
    elif history_filter.endswith("risk") and history_filter != "All records":
        risk_name = history_filter.removesuffix(" risk")
        recent = recent[recent["risk_level"].str.casefold() == risk_name.casefold()]
    if recent.empty:
        st.markdown(
            '<div class="pg-empty">No matching records. Run a scan or clear the search field.</div>',
            unsafe_allow_html=True,
        )
        return
    st.markdown(table_html(record_rows(recent, 8), [
        "Classification", "URL / Domain", "Threat Type", "Date",
        "Detection Source", "Confidence", "Action",
    ]), unsafe_allow_html=True)
    st.caption("Rows marked **Benchmark** come from the untouched test partition, not from user scans. URLs are shown as text only.")

    options = recent["record_id"].astype(str).tolist()[:40]
    selected = st.selectbox(
        "Open a record",
        options=["—"] + options,
        format_func=lambda rid: "Select a record…" if rid == "—" else rid,
        label_visibility="collapsed",
        key="dashboard_record",
    )
    if selected != "—":
        row = recent[recent["record_id"].astype(str) == selected].iloc[0]
        detail_col, action_col = st.columns([3, 1])
        with detail_col:
            st.markdown(
                f"""
                <div class="pg-card">
                  <div class="pg-card-title">Record {esc(row['record_id'])}</div>
                  <div class="pg-card-value">{classification_badge(row['predicted_label'])} &nbsp; {esc(row['threat_type'])}</div>
                  <div class="pg-card-note"><span class="pg-mono">{esc(row['url'])}</span></div>
                  <div class="pg-card-note">Probability {float(row['phishing_probability']) * 100:.2f}% ·
                  threshold {float(row['threshold']):.2f} · {esc(row['risk_level'])} risk ·
                  {esc(row['detection_source'])}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with action_col:
            st.write("")
            st.write("")
            st.button(
                "Scan this URL",
                use_container_width=True,
                key="dash_scan_record",
                on_click=_queue_dashboard_scan,
                args=(str(row["url"]),),
            )


# --------------------------------------------------------------------------- #
# Analytics
# --------------------------------------------------------------------------- #
def render_analytics(query: str) -> None:
    query = render_topbar("Analytics", "Dataset composition, model quality and feature-level evidence.", "Overview / Analytics", show_search=False)
    test = metrics()
    sample = read_csv(str(DATA / "sample_urls.csv"))
    comparison = read_csv(str(TABLES / "model_comparison.csv"))
    ranking = read_csv(str(TABLES / "feature_ranking.csv"))

    c1, c2, c3, c4 = st.columns(4, gap="small")
    for col, label, value, note, icon in [
        (c1, "Accuracy", pct(test.get("accuracy", 0), 2), "held-out test", "◔"),
        (c2, "Precision", pct(test.get("precision", 0), 2), "phishing class", "◎"),
        (c3, "Recall", pct(test.get("recall", 0), 2), "phishing class", "△"),
        (c4, "F1 Score", num(test.get("f1", 0), 4), "harmonic mean", "◈"),
    ]:
        with col:
            st.markdown(stat_card(label, value, note, icon), unsafe_allow_html=True)

    section("Detection distribution", "held-out test set")
    d1, d2 = st.columns([1, 1.25], gap="small")
    with d1:
        with st.container(border=True):
            st.markdown(panel_header("Phishing vs Legitimate", "Actual class balance in the test partition.", "TEST"), unsafe_allow_html=True)
            style_fig(class_donut(test), height=250)
    with d2:
        with st.container(border=True):
            st.markdown(panel_header("URL Length by Class", "A real dataset signal, clipped for readability.", "EDA"), unsafe_allow_html=True)
            if not sample.empty and {"is_phish", "url_length"}.issubset(sample.columns):
                fig = go.Figure()
                for label, value, colour in [("Legitimate", 0, ACCENT), ("Phishing", 1, DANGER)]:
                    vals = sample.loc[sample["is_phish"] == value, "url_length"].clip(upper=160)
                    fig.add_trace(go.Histogram(x=vals, name=label, marker_color=colour, opacity=0.62, nbinsx=34))
                fig.update_layout(barmode="overlay", xaxis_title="Characters (clipped at 160)", yaxis_title="URLs")
                style_fig(fig, height=250)
            else:
                st.markdown('<div class="pg-empty">Sample URL data not found.</div>', unsafe_allow_html=True)

    section("Model comparison", "5-fold cross-validation")
    if not comparison.empty:
        with st.container(border=True):
            fig = go.Figure()
            for column, colour, label in [
                ("roc_auc", ACCENT, "ROC-AUC"),
                ("recall", DANGER, "Recall"),
                ("precision", INFO, "Precision"),
            ]:
                fig.add_trace(go.Bar(x=comparison["model"], y=comparison[column], name=label, marker_color=colour))
            fig.update_layout(barmode="group", yaxis_title="Score", yaxis_range=[0.99, 1.001])
            style_fig(fig, height=300)
        st.caption("SVM uses a 15,000-row sample; the other models use 30,000 rows. Values are real cross-validation results.")
    else:
        st.info("Model comparison table not found.")

    section("Feature analysis", "top ranked URL-string features")
    if not ranking.empty:
        top = ranking.head(12).sort_values("rf_importance")
        fig = go.Figure(
            go.Bar(
                x=top["rf_importance"],
                y=top["feature"],
                orientation="h",
                marker_color=ACCENT,
                hovertemplate="%{y}: %{x:.4f}<extra></extra>",
            )
        )
        fig.update_layout(xaxis_title="Random-forest importance")
        style_fig(fig, height=340)
    else:
        st.info("Feature ranking table not found.")


# --------------------------------------------------------------------------- #
# Threat pages
# --------------------------------------------------------------------------- #
def render_threats(query: str) -> None:
    query = render_topbar("Detected Threats", "Real phishing predictions from the live session and held-out sample.", "Threat Intelligence")
    records = filtered_records(combined_records(), query)
    threats = records[records["predicted_label"] == "Phishing"] if not records.empty else pd.DataFrame()
    c1, c2, c3, c4 = st.columns(4, gap="small")
    with c1:
        st.markdown(stat_card("Detected Threats", f"{len(threats):,}", "matching records", "△", "danger"), unsafe_allow_html=True)
    with c2:
        high = int((threats["risk_level"] == "High").sum()) if not threats.empty else 0
        st.markdown(stat_card("High Risk", f"{high:,}", "probability ≥ threshold", "◈", "danger"), unsafe_allow_html=True)
    with c3:
        live = int((threats["detection_source"] == "Live scan").sum()) if not threats.empty else 0
        st.markdown(stat_card("Live Scans", f"{live:,}", "this session", "◷"), unsafe_allow_html=True)
    with c4:
        avg = float(threats["confidence"].mean()) if not threats.empty else 0.0
        st.markdown(stat_card("Mean Confidence", pct(avg, 1), "for detected threats", "◎"), unsafe_allow_html=True)

    section("Threat records", "URLs are shown as text only")
    if threats.empty:
        st.markdown('<div class="pg-empty">No detected threats match this view.</div>', unsafe_allow_html=True)
        return
    st.markdown(table_html(record_rows(threats, 20), [
        "Classification", "URL / Domain", "Threat Type", "Date",
        "Detection Source", "Confidence", "Action",
    ]), unsafe_allow_html=True)
    st.caption("Benchmark rows are real model outputs from the untouched test partition; live rows are this session's scans.")


def render_domains(query: str) -> None:
    query = render_topbar("Suspicious Domains", "Domain-level view of medium and high risk records.", "Threat Intelligence")
    records = filtered_records(combined_records(), query)
    if records.empty:
        st.markdown('<div class="pg-empty">No domain records are available.</div>', unsafe_allow_html=True)
        return
    domain = (
        records.groupby("host", as_index=False)
        .agg(
            records=("record_id", "count"),
            max_probability=("phishing_probability", "max"),
            mean_confidence=("confidence", "mean"),
            risk=("risk_level", lambda s: "High" if "High" in set(s) else ("Medium" if "Medium" in set(s) else "Low")),
        )
        .sort_values(["max_probability", "records"], ascending=False)
    )
    suspicious = domain[domain["risk"].isin(["High", "Medium"])]
    c1, c2, c3 = st.columns(3, gap="small")
    with c1:
        st.markdown(stat_card("Suspicious Domains", f"{len(suspicious):,}", "medium or high risk", "◎", "warn"), unsafe_allow_html=True)
    with c2:
        st.markdown(stat_card("High-Risk Domains", f"{int((domain['risk'] == 'High').sum()):,}", "at least one high-risk record", "△", "danger"), unsafe_allow_html=True)
    with c3:
        st.markdown(stat_card("Domains Seen", f"{len(domain):,}", "in the current sample", "◈"), unsafe_allow_html=True)

    section("Domain risk table", "aggregated from real model outputs")
    if suspicious.empty:
        st.markdown('<div class="pg-empty">No medium or high risk domains in this view.</div>', unsafe_allow_html=True)
        return
    rows = []
    for _, row in suspicious.head(30).iterrows():
        rows.append(
            {
                "Classification": risk_badge(row["risk"]),
                "URL / Domain": row["host"] or "—",
                "Threat Type": "Elevated URL risk",
                "Date": f"{int(row['records'])} record(s)",
                "Detection Source": "Aggregated",
                "Confidence": f"{float(row['mean_confidence']) * 100:.0f}%",
                "Action": "Review",
            }
        )
    st.markdown(table_html(rows, [
        "Classification", "URL / Domain", "Threat Type", "Date",
        "Detection Source", "Confidence", "Action",
    ]), unsafe_allow_html=True)


def render_history(query: str) -> None:
    query = render_topbar("Detection History", "Persisted scans plus the real held-out activity sample.", "Threat Intelligence")
    records = filtered_records(combined_records(), query)
    session = session_frame()
    c1, c2, c3 = st.columns(3, gap="small")
    with c1:
        st.markdown(stat_card("History Records", f"{len(records):,}", "matching the current filter", "◷"), unsafe_allow_html=True)
    with c2:
        st.markdown(stat_card("Persisted Scans", f"{len(session):,}", "stored in local history", "◎"), unsafe_allow_html=True)
    with c3:
        st.markdown(stat_card("Benchmark Rows", f"{len(load_activity()):,}", "held-out activity sample", "▤"), unsafe_allow_html=True)

    section("Detection history", "newest first")
    if records.empty:
        st.markdown('<div class="pg-empty">No history records match this view.</div>', unsafe_allow_html=True)
    else:
        st.markdown(table_html(record_rows(records, 30), [
            "Classification", "URL / Domain", "Threat Type", "Date",
            "Detection Source", "Confidence", "Action",
        ]), unsafe_allow_html=True)
        if not session.empty:
            st.download_button(
                "Download scan history (CSV)",
                data=session.to_csv(index=False).encode("utf-8"),
                file_name="phishguard_session_history.csv",
                mime="text/csv",
            )
            if st.button("Clear scan history", key="clear_history_page"):
                clear_history()
                st.rerun()


def render_reports(query: str) -> None:
    query = render_topbar("Threat Reports", "Adversarial evidence, data quality and the final report.", "Threat Intelligence", show_search=False)
    rq3 = read_csv(str(TABLES / "rq3_adversarial_robustness.csv"))
    quality = read_json(str(METRICS / "data_quality.json"))
    c1, c2, c3 = st.columns(3, gap="small")
    with c1:
        st.markdown(stat_card("Report Rows", f"{len(rq3):,}", "adversarial transformations", "▤"), unsafe_allow_html=True)
    with c2:
        st.markdown(stat_card("Cleaned URLs", f"{int(quality.get('cleaned_dataset', {}).get('rows', 0)):,}", "after de-duplication", "◈"), unsafe_allow_html=True)
    with c3:
        st.markdown(stat_card("Duplicate URLs", f"{int(quality.get('raw_dataset', {}).get('duplicate_url_rows', 0)):,}", "removed before splitting", "◎"), unsafe_allow_html=True)

    section("Adversarial robustness", "RQ3 — cue-adding vs cue-reducing edits")
    if not rq3.empty:
        show = rq3[[
            "transformation", "family", "modified_recall", "recall_drop",
            "evasion_rate", "legit_modified_fpr",
        ]].copy()
        show = show.rename(
            columns={
                "transformation": "Transformation",
                "family": "Family",
                "modified_recall": "Modified recall",
                "recall_drop": "Recall drop",
                "evasion_rate": "Evasion rate",
                "legit_modified_fpr": "Legit FPR",
            }
        )
        st.dataframe(show.round(4), hide_index=True, use_container_width=True, height=420)
        st.download_button(
            "Download adversarial results (CSV)",
            data=rq3.to_csv(index=False).encode("utf-8"),
            file_name="phishguard_rq3_adversarial.csv",
            mime="text/csv",
        )
    else:
        st.info("RQ3 results not found.")

    section("Project report")
    report_path = ROOT / "report" / "PhishGuard_Report.md"
    if report_path.exists():
        st.download_button(
            "Download academic report (Markdown)",
            data=report_path.read_bytes(),
            file_name="PhishGuard_Report.md",
            mime="text/markdown",
        )
        with st.expander("Preview report structure"):
            preview = report_path.read_text(encoding="utf-8").splitlines()
            for line in preview[:40]:
                if line.startswith("#"):
                    st.markdown(line)
    else:
        st.info("Report file not found.")


# --------------------------------------------------------------------------- #
# Model performance
# --------------------------------------------------------------------------- #
def render_performance(query: str) -> None:
    query = render_topbar("Model Performance", "Held-out metrics, confusion matrix and robust-vs-standard evidence.", "Operations", show_search=False)
    test = metrics()
    standard = read_json(str(METRICS / "standard_test_metrics.json"))
    stress = read_json(str(METRICS / "final_shape_stress.json"))

    c1, c2, c3, c4 = st.columns(4, gap="small")
    for col, label, value, note, icon in [
        (c1, "ROC-AUC", num(test.get("roc_auc", 0), 5), "held-out test", "◔"),
        (c2, "PR-AUC", num(test.get("pr_auc", 0), 5), "held-out test", "◈"),
        (c3, "Phishing Recall", pct(test.get("recall", 0), 2), f"{int(test.get('fn', 0))} missed", "△"),
        (c4, "False Alarms", f"{int(test.get('fp', 0)):,}", "legitimate URLs flagged", "◎"),
    ]:
        with col:
            st.markdown(stat_card(label, value, note, icon), unsafe_allow_html=True)

    section("Confusion matrix", f"threshold {test.get('threshold', threshold):.2f}")
    left, right = st.columns([1, 1.15], gap="small")
    with left:
        with st.container(border=True):
            style_fig(confusion_figure(test), height=300)
    with right:
        with st.container(border=True):
            st.markdown(panel_header("Robust vs standard", "The deployment trade-off is deliberate.", "AUDIT"), unsafe_allow_html=True)
            rows = pd.DataFrame(
                [
                    {
                        "Model": "Robust (deployed)",
                        "ROC-AUC": test.get("roc_auc", 0),
                        "Recall": test.get("recall", 0),
                        "F1": test.get("f1", 0),
                        "Deep-link FPR": stress.get("legit_deep_link_fpr", 0),
                    },
                    {
                        "Model": "Standard (diagnostic)",
                        "ROC-AUC": standard.get("roc_auc", 0),
                        "Recall": standard.get("recall", 0),
                        "F1": standard.get("f1", 0),
                        "Deep-link FPR": read_json(str(METRICS / "standard_shape_stress.json")).get("legit_deep_link_fpr", 0),
                    },
                ]
            )
            st.dataframe(rows.round(6), hide_index=True, use_container_width=True)
            st.caption(
                "The robust model trades a small in-distribution gain for a large reduction in benign deep-link false alarms. "
                "The standard bundle is retained for audit only."
            )

    section("Evaluation curves", "saved from the final pipeline")
    img_col1, img_col2 = st.columns(2, gap="small")
    roc = FIGURES / "final_confusion_roc.png"
    pr = FIGURES / "final_precision_recall.png"
    if roc.exists():
        img_col1.image(str(roc), caption="Confusion matrix and ROC curve", use_container_width=True)
    if pr.exists():
        img_col2.image(str(pr), caption="Precision–recall curve", use_container_width=True)

    section("Threshold behaviour", "validation-tuned F2 policy")
    threshold_table = read_csv(str(TABLES / "threshold_table.csv"))
    if not threshold_table.empty:
        st.dataframe(threshold_table.round(5), hide_index=True, use_container_width=True, height=300)
    else:
        st.info("Threshold table not found.")


# --------------------------------------------------------------------------- #
# Research insights
# --------------------------------------------------------------------------- #
def render_research(query: str) -> None:
    query = render_topbar("Research Insights", "RQ1-RQ3, clustering and domain-grouped generalisation.", "Operations", show_search=False)
    rq1 = read_csv(str(TABLES / "rq1_feature_count.csv"))
    rq2 = read_csv(str(TABLES / "rq2_model_comparison.csv"))
    rq3 = read_csv(str(TABLES / "rq3_adversarial_robustness.csv"))
    clusters = read_csv(str(TABLES / "cluster_profiles.csv"))
    grouped = read_csv(str(TABLES / "domain_grouped_comparison.csv"))

    section("RQ1 — Feature efficiency", "how few features are enough?")
    if not rq1.empty:
        left, right = st.columns([1, 1.35], gap="small")
        with left:
            st.dataframe(
                rq1[["k", "roc_auc", "recall_at_0.5", "f1_at_0.5", "deep_link_fpr"]].round(5),
                hide_index=True,
                use_container_width=True,
                height=260,
            )
        with right:
            fig = go.Figure(
                go.Scatter(
                    x=rq1["k"],
                    y=rq1["roc_auc"],
                    mode="lines+markers",
                    line=dict(color=ACCENT, width=2.2, shape="spline"),
                    marker=dict(size=6, color=ACCENT),
                    fill="tozeroy",
                    fillcolor="rgba(0,217,196,0.08)",
                    hovertemplate="k=%{x}: ROC-AUC %{y:.5f}<extra></extra>",
                )
            )
            fig.update_layout(xaxis_title="Number of features", yaxis_title="ROC-AUC")
            style_fig(fig, height=260)
        answer = read_json(str(RQ / "rq1_feature_efficiency.json")).get("answer", "")
        if answer:
            st.success(answer)

    section("RQ2 — URL-only vs page-content", "what is available before a visit?")
    if not rq2.empty:
        st.dataframe(rq2.round(5), hide_index=True, use_container_width=True, height=240)
        answer = read_json(str(RQ / "rq2_url_only_vs_page_content.json")).get("answer", "")
        if answer:
            st.info(answer)

    section("RQ3 — Adversarial robustness", "cue-adding vs cue-reducing edits")
    if not rq3.empty:
        st.dataframe(
            rq3[["transformation", "family", "modified_recall", "recall_drop", "evasion_rate", "legit_modified_fpr"]].round(4),
            hide_index=True,
            use_container_width=True,
            height=330,
        )
        answer = read_json(str(RQ / "rq3_adversarial_robustness.json")).get("answer", "")
        if answer:
            st.warning(answer)

    section("Clustering", "exploratory K-means groups, not ground truth")
    if not clusters.empty:
        st.dataframe(clusters.round(4), hide_index=True, use_container_width=True, height=220)
        st.caption("Clusters are exploratory groupings. They are not phishing categories.")

    section("Domain-grouped generalisation", "separate stress test")
    if not grouped.empty:
        st.dataframe(grouped.round(5), hide_index=True, use_container_width=True)
        st.caption("Domain-disjoint split. This is a generalisation stress test, not the deployed evaluation.")


# --------------------------------------------------------------------------- #
# Settings and profile
# --------------------------------------------------------------------------- #
def render_settings(query: str) -> None:
    query = render_topbar("Settings", "Threshold policy, local data controls and safety rules.", "Administration", show_search=False)
    left, right = st.columns([1.1, 1], gap="small")
    with left:
        with st.container(border=True):
            st.markdown(panel_header("Decision threshold", "Lower catches more phishing; higher reduces false alarms.", "SESSION"), unsafe_allow_html=True)
            new_threshold = st.slider(
                "Threshold",
                min_value=0.01,
                max_value=0.99,
                value=float(st.session_state.threshold),
                step=0.01,
                label_visibility="collapsed",
            )
            if new_threshold != float(st.session_state.threshold):
                st.session_state.threshold = float(new_threshold)
                st.rerun()
            st.caption(f"Saved model threshold: **{DEFAULT_THRESHOLD:.2f}**. Current session: **{float(st.session_state.threshold):.2f}**.")
            if st.button("Reset to saved threshold"):
                st.session_state.threshold = DEFAULT_THRESHOLD
                st.rerun()
    with right:
        with st.container(border=True):
            st.markdown(panel_header("Local data controls", "Scan history is stored locally; no external server or API is used.", "SAFE"), unsafe_allow_html=True)
            if st.button("Refresh dashboard data", use_container_width=True):
                st.cache_data.clear()
                reload_history()
                st.session_state.last_refresh = datetime.now(timezone.utc)
                st.rerun()
            if st.button("Clear scan history", use_container_width=True):
                clear_history()
                st.rerun()
            st.caption("Scan history is stored in a local JSONL file and can be cleared at any time.")

    section("Safety rules", "enforced by the application")
    st.markdown(
        """
        - URLs are treated as **plain text**.
        - The app **never opens, requests, resolves or scrapes** a submitted URL.
        - URLs are **never rendered as clickable links**.
        - Malformed input is caught so the app cannot crash.
        - Batch files are processed locally in memory.
        """
    )


def render_profile(query: str) -> None:
    query = render_topbar("Profile", "Team, roles and the research-to-product handoff.", "Administration", show_search=False)
    st.markdown(
        f"""
        <div class="pg-panel" style="padding:22px;">
          <div class="pg-panel-title" style="font-size:1.05rem;">PhishGuard · Group 4</div>
          <div class="pg-panel-sub">DS-311 Data Mining · BS Artificial Intelligence · Semester 5</div>
          <div style="display:flex;gap:10px;flex-wrap:wrap;margin-top:18px;">
            <span class="pg-pill live">Ayesha Alam · Data Lead</span>
            <span class="pg-pill">Sara Ilyas · Mining Lead</span>
            <span class="pg-pill">Hassaan Adil · Product Lead</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    section("Role handoff", "data → models → product")
    c1, c2, c3 = st.columns(3, gap="small")
    with c1:
        st.markdown(
            card(
                "Ayesha · Data Lead",
                "Cleaning + EDA",
                "Data-quality report, hypothesis tests, dictionary and baseline models. Hands clean splits and evidence to Sara.",
            ),
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            card(
                "Sara · Mining Lead",
                "Models + evaluation",
                "Feature selection, 5-fold CV, RQ1–RQ3, clustering and domain-grouped generalisation. Hands the robust bundle to Hassaan.",
            ),
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            card(
                "Hassaan · Product Lead",
                "App + report",
                "Final model selection, explainability, Streamlit product, tests and the academic report.",
            ),
            unsafe_allow_html=True,
        )
    section("Project facts", "no fabricated values")
    st.markdown(
        f"""
        - **Dataset:** PhiUSIIL Phishing URL Dataset, UCI ID 967, CC BY 4.0.
        - **Clean rows:** {int(pipeline_summary().get('splits', {}).get('sizes', {}).get('train', 0)) + int(pipeline_summary().get('splits', {}).get('sizes', {}).get('val', 0)) + int(pipeline_summary().get('splits', {}).get('sizes', {}).get('test', 0)):,}
        - **Deployed model:** robust URL-text ensemble, {metadata.get('n_features', 45)} URL features + character 3–5 TF-IDF.
        - **Threshold:** {DEFAULT_THRESHOLD:.2f} (validation-tuned F2 policy).
        - **Test partition:** evaluated once; never used for tuning.
        - **Safety:** URL-text only; no network requests; no active links.
        """
    )
    st.caption("Notebooks: ayesha.ipynb → sara_mining_work.ipynb → product.ipynb")


# --------------------------------------------------------------------------- #
# Router
# --------------------------------------------------------------------------- #
page = st.session_state.get("page", "Dashboard")
renderers = {
    "Dashboard": render_dashboard,
    "Analytics": render_analytics,
    "Detected Threats": render_threats,
    "Suspicious Domains": render_domains,
    "Detection History": render_history,
    "Threat Reports": render_reports,
    "Model Performance": render_performance,
    "Research Insights": render_research,
    "Settings": render_settings,
    "Profile": render_profile,
}
if page not in renderers:
    # A stale session may still point at a removed page (for example the old
    # URL Scanner). Fall back to the Dashboard instead of rendering nothing.
    page = "Dashboard"
    st.session_state.page = page
renderer = renderers[page]
renderer("")
footer()
