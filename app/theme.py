"""Look and feel for ChurnSynth AI: a calm, light, frosted-glass 'lab tool' interface.

All HTML goes through ``h()``, which strips indentation and blank lines, because Markdown treats
indented or blank-line-separated HTML as a code block. Glass cards are ``st.container(key="card_*")``
elements styled through the ``st-key-card_*`` class Streamlit attaches to keyed containers.
"""
from __future__ import annotations

from contextlib import contextmanager
from urllib.parse import quote

INK = "#16251D"
MUTED = "#5C6B62"
INDIGO = "#3B5BA9"
GREEN_DARK = "#14452F"

# Chart palette: indigo, green, amber, grey, red
PRIMARY = INDIGO
SECONDARY = "#3F8F6B"
ORANGE = "#C98A3B"
GREY = "#8A978F"
RED = "#B54A4A"
GREEN = "#3F8F6B"
PALETTE = [INDIGO, SECONDARY, ORANGE, GREY, RED, GREEN_DARK]

MONO = "JetBrains Mono, IBM Plex Mono, Consolas, monospace"
SANS = "Inter, Manrope, Segoe UI, system-ui, Helvetica, Arial, sans-serif"

PLOTLY_LAYOUT = dict(
    template="plotly_white",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(255,255,255,0.55)",
    font=dict(family=SANS, color=MUTED, size=12),
    title_font=dict(family=SANS, color=INK, size=14),
    xaxis=dict(gridcolor="rgba(20,60,40,0.08)", linecolor="rgba(20,60,40,0.18)",
               tickfont=dict(family=MONO, size=11, color=MUTED)),
    yaxis=dict(gridcolor="rgba(20,60,40,0.08)", linecolor="rgba(20,60,40,0.18)",
               tickfont=dict(family=MONO, size=11, color=MUTED)),
    legend=dict(bgcolor="rgba(255,255,255,0.6)", bordercolor="rgba(20,60,40,0.12)", borderwidth=1,
                font=dict(color=MUTED)),
    margin=dict(l=40, r=20, t=50, b=40),
)


def h(s: str) -> str:
    """Collapse an HTML snippet to one block with no indentation / blank lines."""
    return "\n".join(line.strip() for line in s.strip().splitlines() if line.strip())


def esc(x) -> str:
    import html
    return html.escape(str(x), quote=True)


# ---- thin line icons for the sidebar navigation (used as CSS masks) --------------------------
_ICONS = [
    "<path d='M4 6h9M17 6h3M4 12h3M11 12h9M4 18h11M19 18h1'/><circle cx='15' cy='6' r='2'/>"
    "<circle cx='9' cy='12' r='2'/><circle cx='17' cy='18' r='2'/>",                 # configure
    "<rect x='3.5' y='5' width='17' height='14' rx='2'/><path d='M3.5 10h17M9.5 5v14'/>",   # table
    "<path d='M5 20V11M11 20V5M17 20v-9M3 20h18'/>",                                      # chart
    "<circle cx='6' cy='6' r='2'/><circle cx='18' cy='6' r='2'/><circle cx='12' cy='18' r='2'/>"
    "<path d='M8 6h8M7 8l4 8M17 8l-4 8'/>",                                              # model
    "<path d='M12 4v11M7.5 10.5L12 15l4.5-4.5M5 20h14'/>",                               # export
    "<path d='M6 4h9l3 3v13H6zM9 11h6M9 15h6'/>",                                        # docs
]


def _mask(inner: str) -> str:
    svg = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' "
           "stroke-width='1.5' stroke-linecap='round' stroke-linejoin='round'>" + inner + "</svg>")
    return 'url("data:image/svg+xml,' + quote(svg, safe="/:=' ") + '")'


def _icon_css() -> str:
    out = []
    for i, inner in enumerate(_ICONS, 1):
        m = _mask(inner)
        out.append(f'[data-testid="stSidebar"] [role="radiogroup"] label:nth-child({i}) p::before '
                   f'{{ -webkit-mask: {m} center/contain no-repeat; mask: {m} center/contain no-repeat; }}')
    return "\n".join(out)


_CSS_BASE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');
html, body, [class*="css"] { font-family: Inter, Manrope, "Segoe UI", system-ui, Helvetica, Arial, sans-serif; }

/* ---------- page background ---------- */
.stApp {
  background:
    radial-gradient(900px 520px at 100% -10%, rgba(59,91,169,0.10), transparent 60%),
    linear-gradient(180deg, #F6F8F5 0%, #E9F0EA 100%);
  background-attachment: fixed;
  color: #16251D;
}
[data-testid="stAppViewContainer"], [data-testid="stMain"] { background: transparent; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.2rem; max-width: 1240px; }
h1, h2, h3, h4 { color: #16251D; letter-spacing: -0.2px; }
p, li, label, span { color: inherit; }

/* ---------- glass surfaces ---------- */
div[class*="st-key-card_"] {
  background: rgba(255,255,255,0.88);
  border: 1px solid rgba(255,255,255,0.75);
  border-radius: 20px;
  box-shadow: 0 8px 30px rgba(20,60,40,0.08);
  padding: 24px;
  margin-bottom: 18px;
}
@supports ((backdrop-filter: blur(1px)) or (-webkit-backdrop-filter: blur(1px))) {
  div[class*="st-key-card_"] {
    background: rgba(255,255,255,0.55);
    -webkit-backdrop-filter: blur(16px) saturate(120%);
    backdrop-filter: blur(16px) saturate(120%);
  }
}
.card-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; margin-bottom: 14px; }
.card-title { font-size: 20px; font-weight: 600; color: #16251D; margin-top: 2px; }
.idx { font-family: "JetBrains Mono", "IBM Plex Mono", Consolas, monospace; font-size: 11px; color: #3B5BA9;
       background: rgba(255,255,255,0.7); border: 1px solid rgba(20,60,40,0.10); border-radius: 8px;
       padding: 4px 8px; }
.mono { font-family: "JetBrains Mono", "IBM Plex Mono", Consolas, monospace; font-size: 11px; font-weight: 500;
        letter-spacing: 0.08em; text-transform: uppercase; color: #3B5BA9; }
.mono.muted { color: #5C6B62; }

/* ---------- top bar ---------- */
.topbar { display: flex; align-items: center; gap: 12px; padding: 2px 0 10px; }
.brand-mark { width: 38px; height: 38px; border-radius: 11px; display: flex; align-items: center; justify-content: center;
              font-weight: 700; font-size: 14px; color: #fff; background: #14452F; box-shadow: 0 4px 12px rgba(20,69,47,0.25); }
.brand-name { font-size: 18px; font-weight: 700; color: #16251D; line-height: 1.15; }
.pill { display: inline-flex; align-items: center; gap: 8px; float: right; margin-top: 8px;
        font-family: "JetBrains Mono", Consolas, monospace; font-size: 11px; letter-spacing: 0.08em; text-transform: uppercase;
        color: #16251D; padding: 6px 12px; border-radius: 999px; background: rgba(255,255,255,0.65);
        border: 1px solid rgba(255,255,255,0.8); box-shadow: 0 2px 10px rgba(20,60,40,0.06); }
.pill i { width: 7px; height: 7px; border-radius: 50%; background: #2E8B57; display: inline-block; }
.pill.idle i { background: #9AA79F; }

/* ---------- page heading ---------- */
.crumb { margin: 8px 0 6px; }
.page-title { font-size: 38px; line-height: 1.1; font-weight: 700; color: #16251D; letter-spacing: -0.8px; margin: 0 0 6px; }
.page-sub { font-size: 15px; color: #5C6B62; margin: 0 0 22px; }

/* ---------- sidebar = module navigation ---------- */
[data-testid="stSidebar"] { background: rgba(255,255,255,0.45); border-right: 1px solid rgba(255,255,255,0.7); }
@supports ((backdrop-filter: blur(1px)) or (-webkit-backdrop-filter: blur(1px))) {
  [data-testid="stSidebar"] { -webkit-backdrop-filter: blur(16px); backdrop-filter: blur(16px); }
}
[data-testid="stSidebar"] [data-testid="stSidebarHeader"] { display: none; }
.side-cap { margin: 8px 6px 10px; }
[data-testid="stSidebar"] [role="radiogroup"] { gap: 4px; counter-reset: nav; }
[data-testid="stSidebar"] [role="radiogroup"] label {
  counter-increment: nav; display: flex; align-items: center; gap: 12px; width: 100%;
  padding: 10px 12px; border-radius: 12px; border: 1px solid transparent; cursor: pointer;
  transition: background .15s ease, border-color .15s ease; }
[data-testid="stSidebar"] [role="radiogroup"] label::before {
  content: counter(nav, decimal-leading-zero); font-family: "JetBrains Mono", Consolas, monospace;
  font-size: 10px; color: #8A978F; }
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child { display: none; }
[data-testid="stSidebar"] [role="radiogroup"] label p { display: flex; align-items: center; gap: 10px;
  font-size: 14px; font-weight: 500; color: #3C4A42; margin: 0; }
[data-testid="stSidebar"] [role="radiogroup"] label p::before { content: ""; width: 18px; height: 18px;
  background-color: currentColor; display: inline-block; flex: none; }
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: rgba(255,255,255,0.6); }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
  background: rgba(255,255,255,0.8); border-color: rgba(255,255,255,0.9); box-shadow: 0 2px 10px rgba(20,60,40,0.07); }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p { color: #3B5BA9; font-weight: 600; }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:focus-visible) { box-shadow: 0 0 0 3px rgba(59,91,169,0.25); }
.side-foot { margin: 26px 8px 0; padding-top: 14px; border-top: 1px solid rgba(20,60,40,0.10); font-size: 12px; color: #5C6B62; }
.side-foot .dot { width: 7px; height: 7px; border-radius: 50%; background: #2E8B57; display: inline-block; margin-right: 8px; }
.side-foot .m { margin: 4px 0 0 15px; color: #7B887F; }

/* ---------- inputs ---------- */
[data-testid="stWidgetLabel"] p { font-size: 13px; font-weight: 500; color: #16251D; }
[data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="select"] > div, [data-baseweb="textarea"] {
  background: rgba(255,255,255,0.7) !important; border-radius: 12px !important; border-color: rgba(20,60,40,0.12) !important; }
[data-baseweb="input"]:focus-within, [data-baseweb="select"] > div:focus-within, [data-baseweb="textarea"]:focus-within {
  box-shadow: 0 0 0 3px rgba(59,91,169,0.25) !important; border-color: #3B5BA9 !important; }
textarea, input { color: #16251D !important; }
[data-testid="stSlider"] [data-baseweb="slider"] > div > div:first-child { background: rgba(20,60,40,0.12); border-radius: 6px; }
[data-testid="stSlider"] [role="slider"] { background: #14452F; box-shadow: 0 0 0 3px rgba(20,69,47,0.15); }
[data-testid="stSlider"] [data-testid="stTickBarMin"], [data-testid="stSlider"] [data-testid="stTickBarMax"] {
  font-family: "JetBrains Mono", Consolas, monospace; font-size: 11px; color: #5C6B62; }
[data-testid="stExpander"] { background: rgba(255,255,255,0.45); border: 1px solid rgba(20,60,40,0.10); border-radius: 14px; }
[data-testid="stExpander"] summary { font-weight: 600; font-size: 14px; }

/* ---------- buttons ---------- */
.stButton > button, .stDownloadButton > button { width: 100%; border-radius: 12px; font-weight: 600; min-height: 42px;
  transition: transform .15s ease, box-shadow .15s ease, background .15s ease, border-color .15s ease; }
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {
  background: #14452F; color: #fff; border: 1px solid #14452F; box-shadow: 0 4px 14px rgba(20,69,47,0.22); }
.stButton > button[kind="primary"]:hover { background: #103A28; border-color: #103A28; color: #fff; transform: translateY(-1px); }
.stButton > button:not([kind="primary"]), .stDownloadButton > button:not([kind="primary"]) {
  background: rgba(255,255,255,0.65); color: #16251D; border: 1px solid rgba(20,60,40,0.14); }
.stButton > button:not([kind="primary"]):hover, .stDownloadButton > button:not([kind="primary"]):hover {
  background: rgba(255,255,255,0.9); border-color: #3B5BA9; color: #3B5BA9; transform: translateY(-1px); }
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible { outline: none; box-shadow: 0 0 0 3px rgba(59,91,169,0.35); }

/* ---------- KPI tiles, panels, notes ---------- */
.kpi { background: rgba(255,255,255,0.88); border: 1px solid rgba(255,255,255,0.75); border-radius: 16px; padding: 14px 16px;
       box-shadow: 0 8px 30px rgba(20,60,40,0.06); height: 100%; }
@supports ((backdrop-filter: blur(1px)) or (-webkit-backdrop-filter: blur(1px))) {
  .kpi { background: rgba(255,255,255,0.55); -webkit-backdrop-filter: blur(16px); backdrop-filter: blur(16px); }
}
.kpi .v { font-size: 28px; font-weight: 700; color: #16251D; margin-top: 4px; letter-spacing: -0.5px; }
.kpi .s { font-size: 12px; color: #5C6B62; margin-top: 2px; }
.mono-panel { font-family: "JetBrains Mono", "IBM Plex Mono", Consolas, monospace; font-size: 12px; line-height: 1.7;
              color: #16251D; background: rgba(255,255,255,0.65); border: 1px solid rgba(20,60,40,0.10);
              border-radius: 12px; padding: 14px 16px; white-space: pre-wrap; word-break: break-word; min-height: 150px; margin: 0; }
.note { font-size: 12px; color: #3C4A42; padding: 8px 12px; background: rgba(255,255,255,0.55);
        border-left: 3px solid #3B5BA9; border-radius: 0 10px 10px 0; margin: 6px 0 10px; line-height: 1.55; }
.caption { font-size: 12px; color: #5C6B62; margin: -6px 0 14px; }
.summary { font-size: 13px; color: #5C6B62; margin: 0 0 16px; }
.summary b { color: #16251D; font-weight: 600; }
.badge { display: inline-block; font-size: 12px; padding: 4px 10px; border-radius: 999px; margin: 4px 0 10px;
         border: 1px solid rgba(20,60,40,0.12); background: rgba(255,255,255,0.65); color: #3C4A42; }
.badge.on { border-color: rgba(46,139,87,0.35); background: rgba(46,139,87,0.10); color: #1E6B45; }
.pipe { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }
.pipe .s { background: rgba(255,255,255,0.6); border: 1px solid rgba(20,60,40,0.10); border-radius: 14px; padding: 14px 16px; }
.pipe .n { font-family: "JetBrains Mono", Consolas, monospace; font-size: 11px; color: #3B5BA9; }
.pipe .t { font-size: 15px; font-weight: 600; color: #16251D; margin: 4px 0 2px; }
.pipe .d { font-size: 12px; color: #5C6B62; line-height: 1.5; }
.pipe .st { font-family: "JetBrains Mono", Consolas, monospace; font-size: 10px; letter-spacing: .08em; margin-top: 8px; color: #8A978F; }
.pipe .done .st { color: #1E6B45; }
.footer-line { margin: 30px 2px 4px; font-size: 12px; color: #7B887F; }
.footer-line a { color: #3B5BA9; }

/* ---------- tables, tabs ---------- */
[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; border: 1px solid rgba(20,60,40,0.10); }
[data-testid="stTabs"] [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid rgba(20,60,40,0.12); }
[data-testid="stTabs"] [data-baseweb="tab"] { background: transparent; color: #5C6B62; font-weight: 500; font-size: 14px; padding: 8px 16px; }
[data-testid="stTabs"] [aria-selected="true"] { color: #3B5BA9; font-weight: 600; }

/* ---------- small screens ---------- */
@media (max-width: 900px) {
  .pipe { grid-template-columns: 1fr 1fr; }
  .page-title { font-size: 30px; }
}
@media (max-width: 560px) {
  .pipe { grid-template-columns: 1fr; }
  div[class*="st-key-card_"] { padding: 16px; }
  .pill { float: none; margin-top: 0; }
}
</style>
"""

CSS = _CSS_BASE.replace("</style>", _icon_css() + "\n</style>")


# ---- HTML builders ----------------------------------------------------------------------------
def brand() -> str:
    return h("""
    <div class="topbar">
      <div class="brand-mark">CS</div>
      <div><div class="brand-name">ChurnSynth AI</div>
      <div class="mono muted">Synthetic churn data lab</div></div>
    </div>""")


def status_pill(loaded: bool) -> str:
    return h(f'<div class="pill{"" if loaded else " idle"}"><i></i>{"Dataset loaded" if loaded else "Ready"}</div>')


def side_caption(text: str) -> str:
    return h(f'<div class="mono muted side-cap">{esc(text)}</div>')


def side_footer() -> str:
    return h("""
    <div class="side-foot"><span class="dot"></span>Synthetic data only
    <div class="m">Choose a module to begin</div></div>""")


def page_head(crumb: str, title: str, sub: str) -> str:
    return h(f'<div class="mono crumb">{esc(crumb)}</div><div class="page-title">{esc(title)}</div>'
             f'<div class="page-sub">{esc(sub)}</div>')


def card_header(label: str, title: str, index: str = "") -> str:
    idx = f'<div class="idx">{esc(index)}</div>' if index else ""
    return h(f'<div class="card-head"><div><div class="mono">{esc(label)}</div>'
             f'<div class="card-title">{esc(title)}</div></div>{idx}</div>')


@contextmanager
def glass_card(st, key: str, label: str, title: str, index: str = ""):
    """A frosted-glass card (keyed container) with a mono label, title and index badge."""
    with st.container(key=f"card_{key}"):
        st.markdown(card_header(label, title, index), unsafe_allow_html=True)
        yield


def kpi(label: str, value: str, sub: str = "") -> str:
    return h(f'<div class="kpi"><div class="mono muted">{esc(label)}</div><div class="v">{esc(value)}</div>'
             f'<div class="s">{esc(sub)}</div></div>')


def mono_panel(text: str) -> str:
    return f'<pre class="mono-panel">{esc(text)}</pre>'


def pipeline(steps: list[tuple[str, str]], done: bool) -> str:
    cells = "".join(
        f'<div class="s {"done" if done else ""}"><div class="n">{i:02d}</div><div class="t">{esc(t)}</div>'
        f'<div class="d">{esc(d)}</div><div class="st">{"DONE" if done else "PENDING"}</div></div>'
        for i, (t, d) in enumerate(steps, 1))
    return h(f'<div class="pipe">{cells}</div>')


def note(text: str) -> str:
    return h(f'<div class="note">{esc(text)}</div>')


def caption(text: str) -> str:
    return h(f'<div class="caption">{esc(text)}</div>')


def badge(ok: bool, text: str) -> str:
    return h(f'<div class="badge{" on" if ok else ""}">Text generation: <b>{esc(text)}</b></div>')


def footer(github_url: str = "") -> str:
    link = f' &middot; <a href="{esc(github_url)}" target="_blank">GitHub</a>' if github_url else ""
    return h(f'<div class="footer-line">ChurnSynth AI &middot; fully synthetic data, no real customers{link}</div>')
