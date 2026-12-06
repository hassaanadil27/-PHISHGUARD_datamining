"""Premium dark-teal visual theme for PhishGuard.

The palette follows the reference brief: deep teal surfaces, charcoal-teal
panels, a bright turquoise accent and restrained amber/red threat states.
No third-party branding appears anywhere in the interface.
"""
from __future__ import annotations

from string import Template

# --------------------------------------------------------------------------- #
# Palette
# --------------------------------------------------------------------------- #
BG = "#062D2B"
BG_DEEP = "#04211F"
SIDEBAR = "#042522"
PANEL = "#112A29"
PANEL_2 = "#0D2422"
CARD = "#0E2927"
CARD_HOVER = "#143532"
BORDER = "rgba(0, 217, 196, 0.15)"
BORDER_SOFT = "rgba(229, 242, 240, 0.08)"
TEXT = "#E5F2F0"
MUTED = "#8BA6A1"
SUBTLE = "#5F7F7A"

ACCENT = "#00D9C4"
ACCENT_BRIGHT = "#2AF0DC"
ACCENT_DARK = "#00A98F"
ACCENT_DIM = "#0B6B61"
DANGER = "#FF5C6C"
DANGER_SOFT = "#FF8A95"
WARNING = "#F5B942"
INFO = "#56C8FF"

# Backwards-compatible aliases used across the app.
CRIMSON = DANGER
EMERALD = ACCENT_DARK
AMBER = WARNING
CYAN = INFO

_TEMPLATE = Template(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
  --pg-bg: $BG;
  --pg-deep: $BG_DEEP;
  --pg-sidebar: $SIDEBAR;
  --pg-panel: $PANEL;
  --pg-card: $CARD;
  --pg-border: $BORDER;
  --pg-text: $TEXT;
  --pg-muted: $MUTED;
  --pg-accent: $ACCENT;
  --pg-danger: $DANGER;
  --pg-warning: $WARNING;
}

@keyframes pgFadeUp {
  from { opacity: 0; transform: translateY(10px); }
  to   { opacity: 1; transform: translateY(0); }
}
@keyframes pgPulse {
  0%, 100% { box-shadow: 0 0 0 0 rgba(0, 217, 196, 0.18); }
  50%      { box-shadow: 0 0 0 9px rgba(0, 217, 196, 0.00); }
}
@keyframes pgScan {
  0%   { transform: translateX(-100%); }
  100% { transform: translateX(260%); }
}
@keyframes pgShimmer {
  0%   { background-position: 0% 50%; }
  100% { background-position: 200% 50%; }
}

html, body, [class*="css"] {
  font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
}

[data-testid="stAppViewContainer"] {
  background:
    radial-gradient(900px 500px at 78% -14%, rgba(0, 217, 196, 0.10), transparent 62%),
    radial-gradient(700px 420px at 8% 18%, rgba(0, 169, 143, 0.06), transparent 58%),
    linear-gradient(180deg, $BG 0%, $BG_DEEP 100%);
  color: $TEXT;
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { right: 1rem; }
[data-testid="stMainMenu"] { display: none !important; }
[data-testid="stAppDeployButton"], .stDeployButton, [data-testid="stStatusWidget"] { display: none !important; }
[data-testid="stSidebar"] {
  background:
    linear-gradient(180deg, rgba(0, 217, 196, 0.035), transparent 28%),
    $SIDEBAR;
  border-right: 1px solid rgba(0, 217, 196, 0.10);
}
@media (min-width: 761px) {
  [data-testid="stSidebar"] {
    width: 264px !important;
    min-width: 264px !important;
    max-width: 264px !important;
  }
}
[data-testid="stSidebar"] > div:first-child { padding-top: 0.4rem; }
[data-testid="stSidebar"] * { color: $TEXT; }
[data-testid="stSidebar"] hr { border-color: rgba(229, 242, 240, 0.07); }

.block-container {
  padding-top: 1.25rem;
  padding-bottom: 4rem;
  max-width: 1500px;
}

h1, h2, h3, h4 { color: $TEXT; letter-spacing: -0.03em; font-weight: 750; }
p, li, span, label { color: $TEXT; }
small, .muted { color: $MUTED; }
a { color: $ACCENT; }
::selection { background: rgba(0, 217, 196, 0.28); }

/* ------------------------------------------------------------------ */
/* Sidebar                                                             */
/* ------------------------------------------------------------------ */
.pg-brand {
  display: flex; align-items: center; gap: 11px;
  padding: 0.3rem 0 1.1rem 0;
}
.pg-brand-mark {
  width: 38px; height: 38px; border-radius: 11px;
  display: inline-flex; align-items: center; justify-content: center;
  background: linear-gradient(145deg, $ACCENT, $ACCENT_DARK);
  box-shadow: 0 0 24px rgba(0, 217, 196, 0.20);
  color: #032B29; font-weight: 900; font-size: 1rem;
}
.pg-brand-name { font-size: 1.15rem; font-weight: 800; letter-spacing: -0.04em; line-height: 1.05; }
.pg-brand-sub { color: $MUTED; font-size: 0.66rem; letter-spacing: 0.12em; text-transform: uppercase; margin-top: 2px; }

.pg-nav-label {
  color: $SUBTLE; font-size: 0.62rem; font-weight: 800;
  letter-spacing: 0.18em; text-transform: uppercase;
  margin: 1.05rem 0 0.35rem 0.2rem;
}
[data-testid="stSidebar"] .stButton > button {
  width: 100% !important;
  justify-content: flex-start !important;
  text-align: left !important;
  background: transparent !important;
  border: 1px solid transparent !important;
  border-radius: 9px !important;
  color: $MUTED !important;
  font-weight: 600 !important;
  font-size: 0.82rem !important;
  padding: 0.48rem 0.72rem !important;
  min-height: 2.25rem !important;
  transition: background 0.18s ease, color 0.18s ease, border-color 0.18s ease, transform 0.18s ease;
}
[data-testid="stSidebar"] .stButton > button > div {
  width: 100% !important;
  justify-content: flex-start !important;
}
[data-testid="stSidebar"] .stButton > button p {
  text-align: left !important;
  font-size: 0.82rem !important;
  font-weight: 600 !important;
  white-space: nowrap;
  color: $MUTED !important;
}
[data-testid="stSidebar"] .stButton > button:hover p,
[data-testid="stSidebar"] .stButton > button[kind="primary"] p {
  color: $TEXT !important;
}
[data-testid="stSidebar"] .stButton > button [data-testid="stIconMaterial"] {
  color: $MUTED !important;
  font-size: 1.05rem !important;
}
[data-testid="stSidebar"] .stButton > button[kind="primary"] [data-testid="stIconMaterial"] {
  color: $ACCENT !important;
}
[data-testid="stSidebar"] .stButton > button:hover {
  background: rgba(0, 217, 196, 0.07);
  border-color: rgba(0, 217, 196, 0.16);
  color: $TEXT;
  transform: translateX(2px);
}
[data-testid="stSidebar"] .stButton > button[kind="primary"] {
  background: linear-gradient(90deg, rgba(0, 217, 196, 0.16), rgba(0, 217, 196, 0.035)) !important;
  border-color: rgba(0, 217, 196, 0.40) !important;
  color: $TEXT !important;
  box-shadow: inset 3px 0 0 $ACCENT, 0 0 22px rgba(0, 217, 196, 0.07) !important;
}
[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover { transform: none; }

.pg-system {
  border: 1px solid rgba(0, 217, 196, 0.12);
  border-radius: 11px;
  background: rgba(0, 0, 0, 0.14);
  padding: 12px 13px;
  margin-top: 8px;
}
.pg-system-title {
  color: $MUTED; font-size: 0.62rem; font-weight: 800;
  letter-spacing: 0.16em; text-transform: uppercase; margin-bottom: 8px;
}
.pg-system-row {
  display: flex; align-items: center; justify-content: space-between;
  gap: 8px; font-size: 0.72rem; padding: 4px 0;
}
.pg-system-row span:first-child { color: $MUTED; }
.pg-status-dot {
  width: 7px; height: 7px; border-radius: 50%;
  display: inline-block; margin-right: 6px;
  background: $ACCENT; box-shadow: 0 0 8px rgba(0, 217, 196, 0.65);
}
.pg-status-dot.warn { background: $WARNING; box-shadow: 0 0 8px rgba(245, 185, 66, 0.55); }
.pg-status-dot.bad { background: $DANGER; box-shadow: 0 0 8px rgba(255, 92, 108, 0.55); }

/* ------------------------------------------------------------------ */
/* Top bar                                                             */
/* ------------------------------------------------------------------ */
.pg-topbar {
  display: flex; align-items: center; justify-content: space-between;
  gap: 16px; padding: 0.1rem 0 0.9rem 0;
  border-bottom: 1px solid rgba(229, 242, 240, 0.06);
  margin-bottom: 1.25rem;
}
.pg-crumb { color: $MUTED; font-size: 0.72rem; letter-spacing: 0.02em; }
.pg-crumb strong { color: $TEXT; font-weight: 650; }
.pg-page-title { font-size: 1.55rem; font-weight: 780; letter-spacing: -0.045em; margin: 0.18rem 0 0 0; }
.pg-page-sub { color: $MUTED; font-size: 0.78rem; margin-top: 0.18rem; }
.pg-top-actions { display: flex; align-items: center; gap: 8px; }
.pg-pill {
  display: inline-flex; align-items: center; gap: 6px;
  border: 1px solid rgba(0, 217, 196, 0.18);
  background: rgba(0, 217, 196, 0.05);
  color: $MUTED; border-radius: 999px;
  font-size: 0.66rem; letter-spacing: 0.10em; text-transform: uppercase;
  padding: 6px 10px; white-space: nowrap;
}
.pg-pill.live { color: $ACCENT; border-color: rgba(0, 217, 196, 0.35); }
.pg-avatar {
  width: 32px; height: 32px; border-radius: 50%;
  background: linear-gradient(145deg, $ACCENT, $ACCENT_DARK);
  color: #032B29; font-weight: 850; font-size: 0.72rem;
  display: inline-flex; align-items: center; justify-content: center;
}

/* ------------------------------------------------------------------ */
/* Cards, panels, metrics                                              */
/* ------------------------------------------------------------------ */
.pg-section {
  display: flex; align-items: baseline; justify-content: space-between;
  gap: 12px; margin: 1.55rem 0 0.7rem 0;
}
.pg-section-title { font-size: 1.02rem; font-weight: 750; letter-spacing: -0.025em; }
.pg-section-meta { color: $MUTED; font-size: 0.68rem; letter-spacing: 0.08em; text-transform: uppercase; }

.pg-stat {
  position: relative; overflow: hidden;
  border: 1px solid $BORDER;
  border-radius: 13px;
  background: linear-gradient(145deg, rgba(17, 42, 41, 0.98), rgba(11, 33, 32, 0.98));
  padding: 16px 17px 15px 17px;
  min-height: 116px;
  animation: pgFadeUp 0.45s ease both;
  transition: border-color 0.2s ease, transform 0.2s ease, box-shadow 0.2s ease;
}
.pg-stat:hover {
  border-color: rgba(0, 217, 196, 0.34);
  transform: translateY(-2px);
  box-shadow: 0 16px 36px rgba(0, 0, 0, 0.18);
}
.pg-stat:after {
  content: ""; position: absolute; right: -24px; top: -36px;
  width: 110px; height: 110px; border-radius: 50%;
  background: radial-gradient(circle, rgba(0, 217, 196, 0.10), transparent 66%);
}
.pg-stat-icon {
  width: 32px; height: 32px; border-radius: 9px;
  display: inline-flex; align-items: center; justify-content: center;
  background: rgba(0, 217, 196, 0.10);
  border: 1px solid rgba(0, 217, 196, 0.18);
  color: $ACCENT; font-size: 0.9rem; margin-bottom: 12px;
}
.pg-stat-label { color: $MUTED; font-size: 0.68rem; letter-spacing: 0.09em; text-transform: uppercase; font-weight: 650; }
.pg-stat-value { color: $ACCENT; font-size: 1.85rem; font-weight: 800; letter-spacing: -0.055em; line-height: 1.15; margin-top: 3px; }
.pg-stat-note { color: $MUTED; font-size: 0.68rem; margin-top: 5px; }
.pg-stat-note .up { color: $ACCENT; }
.pg-stat-note .down { color: $DANGER; }

.pg-panel {
  border: 1px solid $BORDER;
  border-radius: 14px;
  background: linear-gradient(160deg, rgba(17, 42, 41, 0.98), rgba(11, 31, 30, 0.98));
  padding: 16px 17px 10px 17px;
  animation: pgFadeUp 0.5s ease both;
}
/* Streamlit renders st.container(border=True) as a plain stVerticalBlock.
   Target only the blocks that directly hold a panel header. */
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .pg-panel-head) {
  border: 1px solid $BORDER !important;
  border-radius: 14px !important;
  background: linear-gradient(160deg, rgba(17, 42, 41, 0.98), rgba(11, 31, 30, 0.98)) !important;
  box-shadow: 0 14px 34px rgba(0, 0, 0, 0.12);
  animation: pgFadeUp 0.5s ease both;
}
.pg-panel-head { display: flex; align-items: flex-start; justify-content: space-between; gap: 10px; }
.pg-panel-title { font-size: 0.88rem; font-weight: 700; letter-spacing: -0.02em; }
.pg-panel-sub { color: $MUTED; font-size: 0.68rem; margin-top: 2px; }
.pg-panel-chip {
  color: $ACCENT; border: 1px solid rgba(0, 217, 196, 0.24);
  background: rgba(0, 217, 196, 0.06); border-radius: 999px;
  font-size: 0.62rem; padding: 4px 8px; white-space: nowrap;
}
.pg-card {
  border: 1px solid $BORDER;
  border-radius: 13px;
  background: linear-gradient(145deg, rgba(17, 42, 41, 0.96), rgba(10, 30, 29, 0.96));
  padding: 16px 18px;
  animation: pgFadeUp 0.45s ease both;
}
.pg-card-title { color: $MUTED; font-size: 0.66rem; letter-spacing: 0.12em; text-transform: uppercase; font-weight: 750; }
.pg-card-value { color: $TEXT; font-size: 1.35rem; font-weight: 750; letter-spacing: -0.035em; margin-top: 4px; }
.pg-card-note { color: $MUTED; font-size: 0.73rem; margin-top: 5px; line-height: 1.5; }

/* ------------------------------------------------------------------ */
/* Badges and verdicts                                                 */
/* ------------------------------------------------------------------ */
.pg-badge {
  display: inline-flex; align-items: center; gap: 5px;
  border-radius: 999px; padding: 3px 9px;
  font-size: 0.64rem; font-weight: 700; letter-spacing: 0.02em;
  white-space: nowrap; border: 1px solid transparent;
}
.pg-badge.phish { color: #FFB6BC; background: rgba(255, 92, 108, 0.10); border-color: rgba(255, 92, 108, 0.30); }
.pg-badge.safe { color: #8FF5E8; background: rgba(0, 217, 196, 0.09); border-color: rgba(0, 217, 196, 0.28); }
.pg-badge.suspicious { color: #FFD98C; background: rgba(245, 185, 66, 0.10); border-color: rgba(245, 185, 66, 0.28); }
.pg-badge.neutral { color: $MUTED; background: rgba(139, 166, 161, 0.08); border-color: rgba(139, 166, 161, 0.18); }

.pg-verdict {
  border-radius: 15px; padding: 22px 24px; margin: 0.4rem 0 1rem 0;
  border: 1px solid $BORDER; animation: pgFadeUp 0.45s ease both;
}
.pg-verdict.phish {
  background: linear-gradient(120deg, rgba(255, 92, 108, 0.16), rgba(10, 30, 29, 0.75));
  border-color: rgba(255, 92, 108, 0.38);
  animation: pgFadeUp 0.45s ease both, pgPulse 3.4s ease-in-out infinite;
}
.pg-verdict.safe {
  background: linear-gradient(120deg, rgba(0, 217, 196, 0.13), rgba(10, 30, 29, 0.75));
  border-color: rgba(0, 217, 196, 0.34);
}
.pg-verdict.warn {
  background: linear-gradient(120deg, rgba(245, 185, 66, 0.14), rgba(10, 30, 29, 0.75));
  border-color: rgba(245, 185, 66, 0.38);
}
.pg-verdict-label { color: $MUTED; font-size: 0.62rem; letter-spacing: 0.18em; text-transform: uppercase; font-weight: 800; }
.pg-verdict-title { font-size: 1.65rem; font-weight: 820; letter-spacing: -0.045em; margin: 6px 0 3px 0; }
.pg-verdict.phish .pg-verdict-title { color: #FF9AA4; }
.pg-verdict.safe .pg-verdict-title { color: $ACCENT; }
.pg-verdict.warn .pg-verdict-title { color: #FFD98C; }
.pg-verdict-desc { color: $MUTED; font-size: 0.8rem; line-height: 1.55; }

/* ------------------------------------------------------------------ */
/* Table                                                               */
/* ------------------------------------------------------------------ */
.pg-table-wrap {
  border: 1px solid $BORDER; border-radius: 13px; overflow: hidden;
  background: rgba(10, 30, 29, 0.55);
}
.pg-table { width: 100%; border-collapse: collapse; font-size: 0.73rem; }
.pg-table th {
  text-align: left; color: $MUTED; font-size: 0.62rem;
  letter-spacing: 0.10em; text-transform: uppercase; font-weight: 700;
  padding: 10px 12px; background: rgba(4, 37, 34, 0.75);
  border-bottom: 1px solid rgba(229, 242, 240, 0.07); white-space: nowrap;
}
.pg-table td {
  padding: 10px 12px; border-bottom: 1px solid rgba(229, 242, 240, 0.055);
  color: $TEXT; vertical-align: middle;
}
.pg-table tr:last-child td { border-bottom: none; }
.pg-table tbody tr { transition: background 0.16s ease; }
.pg-table tbody tr:hover { background: rgba(0, 217, 196, 0.045); }
.pg-table .pg-url { max-width: 310px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: $TEXT; }
.pg-table .pg-mono { font-family: "Cascadia Code", "SFMono-Regular", Consolas, monospace; font-size: 0.68rem; }
.pg-confidence { display: inline-flex; align-items: center; gap: 7px; min-width: 78px; }
.pg-confidence-bar { width: 42px; height: 4px; border-radius: 999px; background: rgba(229, 242, 240, 0.10); overflow: hidden; }
.pg-confidence-bar span { display: block; height: 100%; border-radius: 999px; background: linear-gradient(90deg, $ACCENT_DARK, $ACCENT); }
.pg-table-action { color: $ACCENT; font-size: 0.68rem; font-weight: 650; white-space: nowrap; }

/* ------------------------------------------------------------------ */
/* Triangle distribution                                               */
/* ------------------------------------------------------------------ */
.pg-triangle-wrap { display: flex; align-items: center; justify-content: center; min-height: 238px; padding: 2px 0 8px 0; }
.pg-triangle { width: 100%; max-width: 330px; height: auto; filter: drop-shadow(0 12px 26px rgba(0, 0, 0, 0.25)); }
.pg-triangle-legend { display: flex; justify-content: center; gap: 14px; flex-wrap: wrap; padding: 4px 0 8px 0; }
.pg-legend-item { display: inline-flex; align-items: center; gap: 6px; color: $MUTED; font-size: 0.68rem; }
.pg-legend-dot { width: 7px; height: 7px; border-radius: 2px; }

/* ------------------------------------------------------------------ */
/* Streamlit controls                                                  */
/* ------------------------------------------------------------------ */
.stTextInput > div > div > input,
.stTextArea textarea,
.stNumberInput input {
  background: rgba(4, 33, 31, 0.72) !important;
  color: $TEXT !important;
  border: 1px solid rgba(0, 217, 196, 0.18) !important;
  border-radius: 10px !important;
  padding: 11px 13px !important;
  font-size: 0.84rem !important;
}
.stTextArea textarea { border-radius: 11px !important; }
.stTextInput > div > div > input:focus,
.stTextArea textarea:focus {
  border-color: rgba(0, 217, 196, 0.65) !important;
  box-shadow: 0 0 0 3px rgba(0, 217, 196, 0.10) !important;
}
.stTextInput > div > div > input::placeholder { color: $SUBTLE !important; }

.stButton > button {
  border-radius: 9px !important;
  border: 1px solid rgba(0, 217, 196, 0.28) !important;
  background: rgba(0, 217, 196, 0.08) !important;
  color: $TEXT !important;
  font-weight: 650 !important;
  font-size: 0.78rem !important;
  padding: 0.5rem 1rem !important;
  white-space: nowrap !important;
  transition: transform 0.16s ease, background 0.16s ease, border-color 0.16s ease, box-shadow 0.16s ease !important;
}
.stButton > button:hover {
  background: rgba(0, 217, 196, 0.16) !important;
  border-color: rgba(0, 217, 196, 0.55) !important;
  transform: translateY(-1px);
  box-shadow: 0 10px 24px rgba(0, 0, 0, 0.20);
}
.stButton > button[kind="primary"] {
  background: linear-gradient(135deg, $ACCENT, $ACCENT_DARK) !important;
  border-color: transparent !important;
  color: #032B29 !important;
  box-shadow: 0 10px 24px rgba(0, 217, 196, 0.16);
}
.stButton > button[kind="primary"]:hover { background: linear-gradient(135deg, $ACCENT_BRIGHT, $ACCENT) !important; }
.stDownloadButton > button { border-radius: 9px !important; }

.stSelectbox [data-baseweb="select"] > div,
.stMultiSelect [data-baseweb="select"] > div {
  background: rgba(4, 33, 31, 0.72) !important;
  border-color: rgba(0, 217, 196, 0.18) !important;
  color: $TEXT !important;
  border-radius: 9px !important;
}
.stSlider [data-baseweb="slider"] { padding-top: 6px; }

.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: none; }
.stTabs [data-baseweb="tab"] {
  background: rgba(17, 42, 41, 0.75); color: $MUTED;
  border-radius: 8px; padding: 7px 13px; font-weight: 650; font-size: 0.74rem;
  border: 1px solid transparent;
}
.stTabs [data-baseweb="tab"]:hover { color: $TEXT; border-color: rgba(0, 217, 196, 0.18); }
.stTabs [aria-selected="true"] {
  color: $TEXT !important; background: rgba(0, 217, 196, 0.10) !important;
  border-color: rgba(0, 217, 196, 0.32) !important;
}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }

[data-testid="stMetric"] {
  background: rgba(17, 42, 41, 0.88);
  border: 1px solid $BORDER;
  border-radius: 11px;
  padding: 13px 15px;
}
[data-testid="stMetricLabel"] { color: $MUTED !important; }
[data-testid="stMetricValue"] { color: $ACCENT !important; font-weight: 780; }
[data-testid="stMetricDelta"] { color: $ACCENT !important; }

[data-testid="stDataFrame"] {
  border: 1px solid $BORDER; border-radius: 11px; overflow: hidden;
}
[data-testid="stDataFrame"] * { color: $TEXT; }
code, pre {
  background: rgba(4, 33, 31, 0.72) !important;
  color: #9FF7EC !important;
  border: 1px solid rgba(0, 217, 196, 0.10) !important;
  border-radius: 8px !important;
}
[data-testid="stExpander"] {
  border: 1px solid $BORDER; border-radius: 11px;
  background: rgba(17, 42, 41, 0.55);
}
[data-testid="stAlert"] { border-radius: 10px; }
[data-testid="stFileUploader"] {
  border: 1px dashed rgba(0, 217, 196, 0.35);
  border-radius: 13px; background: rgba(0, 217, 196, 0.025);
  padding: 8px;
}
.js-plotly-plot { border-radius: 10px; overflow: hidden; }

.pg-footer {
  margin-top: 2.5rem; padding-top: 1rem;
  border-top: 1px solid rgba(229, 242, 240, 0.06);
  color: $SUBTLE; font-size: 0.68rem; text-align: center;
}
.pg-empty {
  border: 1px dashed rgba(0, 217, 196, 0.22);
  border-radius: 12px; padding: 22px; text-align: center;
  color: $MUTED; font-size: 0.78rem; background: rgba(0, 217, 196, 0.02);
}
.pg-scanline {
  height: 2px; width: 100%; overflow: hidden; border-radius: 999px;
  background: rgba(0, 217, 196, 0.10); margin: 8px 0 0 0;
}
.pg-scanline:after {
  content: ""; display: block; height: 100%; width: 38%;
  background: linear-gradient(90deg, transparent, $ACCENT, transparent);
  animation: pgScan 1.2s linear infinite;
}

/* ------------------------------------------------------------------ */
/* Responsive                                                          */
/* ------------------------------------------------------------------ */
@media (max-width: 1100px) {
  .block-container { padding-left: 1rem; padding-right: 1rem; }
  .pg-topbar { flex-direction: column; align-items: flex-start; gap: 8px; }
  .pg-top-actions { flex-wrap: wrap; }
  .pg-page-title { font-size: 1.3rem; }
  .pg-stat-value { font-size: 1.55rem; }
  .pg-table .pg-url { max-width: 220px; }
  [data-testid="stHorizontalBlock"]:has(.pg-stat) { flex-wrap: wrap !important; }
  [data-testid="stHorizontalBlock"]:has(.pg-stat) > [data-testid="stColumn"] {
    flex: 1 1 calc(50% - 0.5rem) !important;
    min-width: 200px !important;
  }
}
@media (max-width: 1000px) {
  [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .pg-panel-head) {
    flex-wrap: wrap !important;
  }
  [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .pg-panel-head) > [data-testid="stColumn"] {
    flex: 1 1 100% !important;
    min-width: 100% !important;
  }
}
@media (max-width: 760px) {
  .pg-topbar { flex-wrap: wrap; }
  .pg-top-actions { width: 100%; justify-content: flex-end; }
  .pg-page-title { font-size: 1.15rem; }
  .pg-stat { min-height: 100px; }
  .pg-table { font-size: 0.68rem; }
  .pg-table th, .pg-table td { padding: 8px; }
  .pg-table .pg-url { max-width: 140px; }
}
</style>
"""
)

CSS = _TEMPLATE.substitute(
    BG=BG,
    BG_DEEP=BG_DEEP,
    SIDEBAR=SIDEBAR,
    PANEL=PANEL,
    CARD=CARD,
    BORDER=BORDER,
    TEXT=TEXT,
    MUTED=MUTED,
    SUBTLE=SUBTLE,
    ACCENT=ACCENT,
    ACCENT_BRIGHT=ACCENT_BRIGHT,
    ACCENT_DARK=ACCENT_DARK,
    DANGER=DANGER,
    WARNING=WARNING,
    INFO=INFO,
)
