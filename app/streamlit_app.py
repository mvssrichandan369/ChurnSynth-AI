from __future__ import annotations

import io
import os
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from app import theme as TH
from app.content import PRESETS, PRODUCT_TABLE, SCENARIO_INFO, SCENARIO_LABELS, SCHEMA_ROWS
from src.config import (CURRENCY_SYMBOL, FAMILY_LABELS, MARKETS, PRODUCT_CATALOG, SCENARIO_TYPES,
                        ScenarioConfig, default_price, product_family)
from src.evaluation import fidelity, model_eval, quality_checks, telco_compare
from src.generator.pipeline import generate_dataset
from src.llm.client import get_client, is_public_mode
from src.llm.scenario_parser import parse_scenario
from src.llm.text_gen import TextGenerator

st.set_page_config(page_title="ChurnSynth AI | Synthetic churn data lab", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown(TH.CSS, unsafe_allow_html=True)

# --------------------------------------------------------------------------------------
# Limits / constants (kept small so a free host with ~1 GB RAM survives several visitors)
# --------------------------------------------------------------------------------------
MAX_CUSTOMERS = int(os.getenv("CHURNSYNTH_MAX_CUSTOMERS", "20000"))
MAX_BASE_CHURN = 0.40
PUBLIC_MODE = is_public_mode()
GITHUB_URL = os.getenv("GITHUB_URL", "").strip()
PAGES = ["Configure", "Data preview", "Analytics", "Model test", "Export", "Docs"]
MARKET_CURRENCY = {"US": "USD", "India": "INR"}
MODEL_CHOICES = {"Logistic Regression": "logreg", "Random Forest": "rf", "Gradient Boosting": "xgb"}

# widget name -> (min, max, step) for numeric sliders
SLIDERS = {
    "n_customers": (200, MAX_CUSTOMERS, 200),
    "n_months": (8, 36, 1),
    "base_churn_rate": (0.02, MAX_BASE_CHURN, 0.01),
    "price_hike_pct": (0.0, 60.0, 1.0),
    "price_hike_month": (1, 35, 1),
    "disruption_start": (0, 35, 1),
    "disruption_length": (1, 8, 1),
    "disruption_severity": (0.0, 1.0, 0.05),
    "promo_share": (0.05, 0.95, 0.05),
    "promo_discount": (0.05, 0.7, 0.05),
    "promo_months": (1, 6, 1),
}
DEFAULTS = ScenarioConfig().to_dict()


# --------------------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------------------
def init_state() -> None:
    ss = st.session_state
    ss.setdefault("page", "Configure")
    for k in SLIDERS:
        ss.setdefault(f"w_{k}", DEFAULTS[k])
    ss["w_n_customers"] = int(min(max(ss["w_n_customers"], SLIDERS["n_customers"][0]), MAX_CUSTOMERS))
    ss.setdefault("w_scenario_type", "baseline")
    ss.setdefault("w_seed", 42)
    ss.setdefault("w_family", "box")
    ss.setdefault("w_category", "Snack Box")
    ss.setdefault("w_product_name", "Snack Box")
    ss.setdefault("w_market", "US")
    ss.setdefault("w_base_price", default_price("box", "USD"))
    ss.setdefault("w_use_llm", True)
    ss.setdefault("w_preset", list(PRESETS)[0])
    ss.setdefault("personas", ScenarioConfig(product_name="Snack Box").personas)
    ss.setdefault("nl_text", "")
    ss.setdefault("parse_info", None)
    ss.setdefault("byo_provider", "anthropic")
    ss.setdefault("byo_key", "")
    # Streamlit drops widget state for widgets not rendered in a run (e.g. while another module is
    # open). Re-assigning every widget key each run keeps the settings when navigating.
    for k in list(ss.keys()):
        if k.startswith(("w_", "byo_")):
            ss[k] = ss[k]
    n = int(ss["w_n_months"])
    ss["w_price_hike_month"] = int(min(max(ss["w_price_hike_month"], 1), n - 1))
    ss["w_disruption_start"] = int(min(max(ss["w_disruption_start"], 0), n - 1))


def currency() -> str:
    return MARKET_CURRENCY.get(st.session_state.w_market, "USD")


def sym() -> str:
    return CURRENCY_SYMBOL[currency()]


# ---- callbacks (run before the next script run, so they may set widget keys) --------------
def _apply_product() -> None:
    ss = st.session_state
    fam, cat = ss.w_family, ss.w_category
    if cat not in PRODUCT_CATALOG[fam]:
        cat = list(PRODUCT_CATALOG[fam])[0]
        ss.w_category = cat
    name = PRODUCT_CATALOG[fam][cat]
    ss.w_product_name = name
    ss.w_base_price = default_price(fam, currency())
    ss.personas = ScenarioConfig(product_name=name).personas


def on_family_change() -> None:
    st.session_state.w_category = list(PRODUCT_CATALOG[st.session_state.w_family])[0]
    _apply_product()


def on_name_change() -> None:
    st.session_state.personas = ScenarioConfig(product_name=st.session_state.w_product_name).personas


def on_market_change() -> None:
    st.session_state.w_base_price = default_price(product_family(st.session_state.w_product_name), currency())


def go_to(page: str) -> None:
    st.session_state.page = page


def apply_preset(name: str, generate: bool = False) -> None:
    ss, p = st.session_state, PRESETS[name]
    ss.w_market = p["market"]
    ss.w_family, ss.w_category = p["family"], p["category"]
    _apply_product()
    ss.w_scenario_type = p["scenario"]
    for k in SLIDERS:
        if k in p:
            ss[f"w_{k}"] = p[k]
    ss.w_n_customers = min(ss.w_n_customers, MAX_CUSTOMERS)
    ss.page = "Configure"
    if generate:
        ss["_autogen"] = True


def load_selected_example() -> None:
    apply_preset(st.session_state.w_preset)


def reset_all() -> None:
    """Back to defaults; clears any generated dataset."""
    ss = st.session_state
    for k in SLIDERS:
        ss[f"w_{k}"] = DEFAULTS[k]
    ss.w_n_customers = min(5000, MAX_CUSTOMERS)
    ss.w_scenario_type, ss.w_seed, ss.w_market = "baseline", 42, "US"
    ss.w_family, ss.w_category = "box", "Snack Box"
    _apply_product()
    ss.nl_text, ss.parse_info = "", None
    for k in ("ds", "ds_id", "model_res", "dl_ready"):
        ss.pop(k, None)


def apply_nl_prompt() -> None:
    ss = st.session_state
    text = ss.get("nl_text", "").strip()
    if not text:
        return
    res = parse_scenario(text, active_client(), current_config())
    cfg = res.config
    for k, (lo, hi, _) in SLIDERS.items():
        if k in res.updates:
            ss[f"w_{k}"] = type(lo)(min(max(getattr(cfg, k), lo), hi))
    if "scenario_type" in res.updates:
        ss.w_scenario_type = cfg.scenario_type
    if "market" in res.updates:
        ss.w_market = cfg.market
    if "product_name" in res.updates:
        ss.w_product_name = cfg.product_name
        for fam, cats in PRODUCT_CATALOG.items():           # keep the dropdowns in sync
            for cat, nm in cats.items():
                if nm == cfg.product_name:
                    ss.w_family, ss.w_category = fam, cat
        ss.personas = cfg.personas
    if "base_price" in res.updates or "product_name" in res.updates or "market" in res.updates:
        ss.w_base_price = float(cfg.base_price)
    ss.parse_info = (res.mode, res.notes, sorted(res.updates))


# --------------------------------------------------------------------------------------
# Config + LLM client
# --------------------------------------------------------------------------------------
def current_config() -> ScenarioConfig:
    ss = st.session_state
    d = {k: ss[f"w_{k}"] for k in SLIDERS}
    d.update(scenario_type=ss.w_scenario_type, seed=int(ss.w_seed), product_name=ss.w_product_name.strip() or "Snack Box",
             market=ss.w_market, currency=currency(), base_price=float(ss.w_base_price),
             personas=ss.personas)
    return ScenarioConfig.from_dict(d)


def active_client():
    """User's own key (BYO) wins; otherwise the server key unless PUBLIC_MODE is on."""
    ss = st.session_state
    key = (ss.get("byo_key") or "").strip()
    try:
        return get_client(ss.get("byo_provider"), key) if key else get_client()
    except Exception:
        return None


# --------------------------------------------------------------------------------------
# Cached heavy work (keyed by dataset id; the dataset itself is not hashed)
# --------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=4)
def c_quality(ds_id, _tables):
    return quality_checks.run_all(_tables)


@st.cache_data(show_spinner=False, max_entries=4)
def c_leak(ds_id, _flat):
    return quality_checks.check_leakage(_flat)


@st.cache_data(show_spinner=False, max_entries=4)
def c_survival(ds_id, _subs, last_month):
    return fidelity.survival_curve(_subs, last_month)


@st.cache_data(show_spinner=False, max_entries=4)
def c_events(ds_id, _subs):
    return fidelity.monthly_churn_events(_subs)


@st.cache_data(show_spinner=False, max_entries=4)
def c_cohort(ds_id, _subs, last_month):
    return fidelity.cohort_retention(_subs, last_month)


@st.cache_data(show_spinner=False, max_entries=4)
def c_files(ds_id, _tables):
    """name -> (csv_bytes, parquet_bytes_or_None). Built only when the user asks for downloads."""
    out = {}
    for name, df in _tables.items():
        pq = None
        try:
            buf = io.BytesIO()
            df.to_parquet(buf, index=False)
            pq = buf.getvalue()
        except Exception:
            pass
        out[name] = (df.to_csv(index=False).encode(), pq)
    return out


@st.cache_data(show_spinner=False, max_entries=4)
def c_zip(ds_id, _tables, _cfg_json):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, df in _tables.items():
            z.writestr(f"{name}.csv", df.to_csv(index=False))
        z.writestr("scenario_config.json", _cfg_json)
    return buf.getvalue()


def style(fig, **kw):
    fig.update_layout(**{**TH.PLOTLY_LAYOUT, **kw})
    return fig


# --------------------------------------------------------------------------------------
# Shared layout pieces
# --------------------------------------------------------------------------------------
def render_topbar():
    left, right = st.columns([4, 1], vertical_alignment="center")
    with left:
        st.markdown(TH.brand(), unsafe_allow_html=True)
    with right:
        return st.empty()          # status pill is filled in at the end of the run (fresh state)


def render_nav() -> None:
    with st.sidebar:
        st.markdown(TH.side_caption("Workflow"), unsafe_allow_html=True)
        st.radio("Module", PAGES, key="page", label_visibility="collapsed")
        st.markdown(TH.side_footer(), unsafe_allow_html=True)


def render_footer() -> None:
    st.markdown(TH.footer(GITHUB_URL), unsafe_allow_html=True)


def require_dataset():
    """Returns (ds, ds_id) or shows an empty-state card and returns (None, None)."""
    ds = st.session_state.get("ds")
    if ds is None:
        with TH.glass_card(st, "empty", "No data", "No dataset yet", "--"):
            st.markdown("Configure a scenario and press **Generate dataset** first.")
            st.button("Go to Configure", on_click=go_to, args=("Configure",), key="empty_go")
        return None, None
    return ds, st.session_state.ds_id


def summary_line(ds) -> None:
    cfg = ds.cfg
    st.markdown(
        f'<div class="summary"><b>{SCENARIO_LABELS[cfg.scenario_type]}</b> &middot; {TH.esc(cfg.product_name)} '
        f'({FAMILY_LABELS[cfg.family]}) &middot; {cfg.market} / {cfg.currency} &middot; '
        f'{cfg.n_customers:,} customers &middot; {cfg.n_months} months &middot; seed {cfg.seed}</div>',
        unsafe_allow_html=True)


def head(crumb: str, title: str, sub: str) -> None:
    st.markdown(TH.page_head(crumb, title, sub), unsafe_allow_html=True)


def scenario_controls(sc: str) -> None:
    n_months = int(st.session_state.w_n_months)
    S = lambda k: SLIDERS[k]

    def sl(label, key, **kw):
        lo, hi, step = S(key)
        return st.slider(label, lo, hi, step=step, key=f"w_{key}", **kw)

    if sc == "price_hike":
        sl("Price increase (%)", "price_hike_pct")
        st.slider("Hike takes effect in month", 1, max(2, n_months - 1), key="w_price_hike_month")
    elif sc == "promo_heavy":
        sl("Share of customers on promo", "promo_share")
        sl("Discount depth", "promo_discount")
        sl("Promo length (months)", "promo_months")
    elif sc == "free_trial_conversion":
        sl("Share of customers starting on a trial", "promo_share")
        sl("Trial discount depth", "promo_discount")
        sl("Trial length (months)", "promo_months")
    elif sc == "supply_chain_disruption":
        st.slider("Disruption starts in month", 0, n_months - 1, key="w_disruption_start")
        sl("Duration (months)", "disruption_length")
        sl("Severity", "disruption_severity")
    elif sc == "competitor_launch":
        st.slider("Competitor launches in month", 0, n_months - 1, key="w_disruption_start")
        sl("Competitor strength", "disruption_severity")
    elif sc == "content_library_refresh":
        st.slider("Refresh happens in month", 0, n_months - 1, key="w_disruption_start")
        sl("Refresh impact", "disruption_severity")
    elif sc == "feature_removal":
        st.slider("Feature removed in month", 0, n_months - 1, key="w_disruption_start")
        sl("Share of customers affected", "promo_share")
        sl("Severity", "disruption_severity")
    elif sc == "new_product_launch":
        st.markdown(TH.note("Launch effects (early-tenure churn and extra service issues) are applied "
                            "automatically at the start of the simulation."), unsafe_allow_html=True)


# --------------------------------------------------------------------------------------
# 01 CONFIGURE
# --------------------------------------------------------------------------------------
PIPELINE_STEPS = [("Calibrate", "Match the base churn rate in a no-shock world"),
                  ("Simulate", "Month-by-month customer lifecycles"),
                  ("Build tables", "Relational tables and the ML table"),
                  ("Quality checks", "Leakage, range and integrity checks")]


def run_generation() -> None:
    cfg = current_config()
    client = active_client()
    use_llm = bool(st.session_state.w_use_llm and client is not None)
    try:
        with st.status("Generating dataset...", expanded=True) as status:
            st.write("Step 1 of 4: preparing text (" + ("AI" if use_llm else "templates") + ")")
            tg = TextGenerator(client if use_llm else None, cfg.product_name, family=cfg.family,
                               cache_path=ROOT / "data" / "text_cache.json")
            tg.build_pool()
            status.update(label="Calibrating and simulating...")
            st.write("Step 2 of 4: calibrating the baseline and simulating customers")
            ds = generate_dataset(cfg, text_gen=tg)
            status.update(label="Building tables...")
            st.write("Step 3 of 4: building tables")
            ds_id = f"{time.time_ns()}"
            status.update(label="Running quality checks...")
            st.write("Step 4 of 4: quality checks")
            c_quality(ds_id, ds.tables)
            st.session_state.ds, st.session_state.ds_id = ds, ds_id
            st.session_state.model_res = None
            st.session_state.pop("dl_ready", None)
            status.update(label="Done", state="complete", expanded=False)
    except Exception as e:  # never show a raw stack trace to a visitor
        st.error("Generation failed. Try fewer customers or a different seed. "
                 "If it keeps happening, please report it.")
        with st.expander("Technical details"):
            st.code(f"{type(e).__name__}: {e}")


def result_text() -> str:
    ss = st.session_state
    lines = []
    if ss.parse_info:
        mode, notes, updated = ss.parse_info
        lines += [f"parsed by    : {mode}", f"fields set   : {', '.join(updated) if updated else 'none'}"]
        lines += [f"note         : {n}" for n in notes]
        lines.append("")
    ds = ss.get("ds")
    if ds is None:
        lines.append("No dataset yet. Configure a scenario and generate.")
        return "\n".join(lines)
    cfg, m = ds.cfg, ds.meta
    lines += [
        f"scenario     : {cfg.scenario_type}",
        f"product      : {cfg.product_name} ({cfg.family})",
        f"market       : {cfg.market} / {cfg.currency}",
        f"customers    : {len(ds.tables['customers']):,}",
        f"months       : {cfg.n_months}",
        f"seed         : {cfg.seed}",
        f"churn rate   : {m['achieved_rate']:.1%}",
        f"baseline     : {m['calibrated_baseline_rate']:.1%} (target {cfg.base_churn_rate:.0%})",
        f"text mode    : {m['text_mode']}",
        "status       : dataset ready",
    ]
    lines += [f"adjusted     : {a}" for a in m.get("adjustments", [])]
    if abs(m["calibrated_baseline_rate"] - cfg.base_churn_rate) > 0.05:
        lines.append("warning      : requested base churn not reachable; see baseline")
    return "\n".join(lines)


def render_configure() -> None:
    ss = st.session_state
    client = active_client()
    head("PROJECT / SYNTHETIC CHURN", "Configure", "Set up a product, a market and a scenario, then generate the dataset.")

    left, right = st.columns([1.75, 1], gap="medium")
    go_gen = False
    with left:
        with TH.glass_card(st, "configure", "Configure", "Create a scenario", "01"):
            st.text_area("Describe it in plain English (optional)", key="nl_text", height=80,
                         placeholder="e.g. A competitor launches for our streaming service in India, 8000 customers")
            st.button("Fill settings from text", on_click=apply_nl_prompt, key="nl_btn")

            st.markdown('<div class="mono muted" style="margin:14px 0 6px">Product and market</div>', unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            c1.selectbox("Product type", list(PRODUCT_CATALOG), format_func=FAMILY_LABELS.get,
                         key="w_family", on_change=on_family_change)
            cats = list(PRODUCT_CATALOG[ss.w_family])
            if ss.w_category not in cats:
                ss.w_category = cats[0]
            c2.selectbox("Category", cats, key="w_category", on_change=_apply_product)
            c3.text_input("Product name", key="w_product_name", on_change=on_name_change)
            c4, c5, c6 = st.columns(3)
            c4.selectbox("Market", MARKETS, key="w_market", on_change=on_market_change,
                         help="Sets the city / region list and currency (US = USD, India = INR).")
            c5.number_input(f"Monthly list price ({sym()})", min_value=1.0, max_value=50000.0, step=1.0,
                            format="%.2f", key="w_base_price")
            fam = product_family(ss.w_product_name)
            c6.markdown(f'<div class="caption" style="margin-top:30px">Detected type: <b>{FAMILY_LABELS[fam]}</b></div>',
                        unsafe_allow_html=True)

            st.markdown('<div class="mono muted" style="margin:14px 0 6px">Scenario</div>', unsafe_allow_html=True)
            st.selectbox("Scenario", SCENARIO_TYPES, format_func=SCENARIO_LABELS.get, key="w_scenario_type")
            desc, _, effect = SCENARIO_INFO[ss.w_scenario_type]
            st.markdown(TH.note(f"{desc} {effect}"), unsafe_allow_html=True)
            scenario_controls(ss.w_scenario_type)

            st.markdown('<div class="mono muted" style="margin:14px 0 6px">Population and timeline</div>', unsafe_allow_html=True)
            p1, p2, p3 = st.columns(3)
            lo, hi, step = SLIDERS["n_customers"]
            p1.slider("Customers", lo, hi, step=step, key="w_n_customers",
                      help=f"Capped at {MAX_CUSTOMERS:,} to keep the hosted app responsive.")
            lo, hi, step = SLIDERS["n_months"]
            p2.slider("Months simulated", lo, hi, step=step, key="w_n_months")
            lo, hi, step = SLIDERS["base_churn_rate"]
            p3.slider("Target base churn rate", lo, hi, step=step, key="w_base_churn_rate",
                      help="Share of customers who churn in the no-shock baseline world.")

            with st.expander("Advanced options", expanded=False):
                a1, a2 = st.columns(2)
                a1.number_input("Random seed", min_value=0, max_value=2**31 - 1, step=1, key="w_seed")
                a2.checkbox("Use AI for ticket and cancellation text", key="w_use_llm",
                            disabled=client is None, help="Needs an API key. Otherwise built-in templates are used.")
                st.markdown(TH.badge(client is not None, f"AI ({getattr(client, 'name', 'connected')})"
                                     if client is not None else "built-in templates"), unsafe_allow_html=True)
                if PUBLIC_MODE:
                    st.caption("This server does not share its own key. Paste yours to enable AI text.")
                k1, k2 = st.columns([1, 2])
                k1.selectbox("Provider", ["anthropic", "openai", "gemini"], key="byo_provider")
                k2.text_input("Your API key (optional)", type="password", key="byo_key",
                              help="Kept only in this session's memory; never written to disk or shared.")
                st.markdown('<div class="mono muted" style="margin:10px 0 6px">Customer personas</div>', unsafe_allow_html=True)
                pdf = pd.DataFrame(ss.personas)[["name", "share"]].copy()
                pdf["share"] = (pdf["share"] * 100).round(0).astype(int).astype(str) + "%"
                st.dataframe(pdf, hide_index=True, width="stretch")

            st.selectbox("Example scenario", list(PRESETS), key="w_preset")
            b1, b2, b3 = st.columns([1.4, 1.4, 1])
            go_gen = b1.button("Generate dataset", type="primary", key="gen_btn")
            b2.button("Load example scenario", on_click=load_selected_example, key="load_example_btn")
            b3.button("Reset", on_click=reset_all, key="reset_btn")

    with right:
        if st.session_state.pop("_autogen", False) or go_gen:
            run_generation()
        with TH.glass_card(st, "result", "Simulation feedback", "Latest result", "02"):
            st.markdown(TH.mono_panel(result_text()), unsafe_allow_html=True)

    with TH.glass_card(st, "pipeline", "Pipeline", "Step-by-step pipeline", "03"):
        st.markdown(TH.pipeline(PIPELINE_STEPS, st.session_state.get("ds") is not None), unsafe_allow_html=True)


# --------------------------------------------------------------------------------------
# 02 DATA PREVIEW
# --------------------------------------------------------------------------------------
def render_kpis(ds, ds_id) -> None:
    tables, subs, last = ds.tables, ds.tables["subscriptions"], ds.meta["last_month"]
    sv = c_survival(ds_id, subs, last)
    row6 = sv[sv["tenure_month"] <= 6]
    ret6 = float(row6["survival"].iloc[-1]) if len(row6) else float("nan")
    res = st.session_state.get("model_res")
    best_auc = f"{res['metrics']['roc_auc'].max():.2f}" if res else "n/a"
    k = st.columns(5)
    k[0].markdown(TH.kpi("Customers", f"{len(tables['customers']):,}", f"{len(tables['payments']):,} payments"), unsafe_allow_html=True)
    k[1].markdown(TH.kpi("Churn rate", f"{ds.meta['achieved_rate']:.1%}", "label in ML table"), unsafe_allow_html=True)
    k[2].markdown(TH.kpi("6-month retention", f"{ret6:.0%}" if ret6 == ret6 else "n/a", "Kaplan-Meier"), unsafe_allow_html=True)
    k[3].markdown(TH.kpi("Support tickets", f"{len(tables['support_tickets']):,}", f"text: {ds.meta['text_mode']}"), unsafe_allow_html=True)
    k[4].markdown(TH.kpi("Best model AUC", best_auc, "see Model test"), unsafe_allow_html=True)
    st.write("")


def render_preview() -> None:
    head("PROJECT / DATA PREVIEW", "Data preview", "Inspect the generated tables, sample text and the quality report.")
    ds, ds_id = require_dataset()
    if ds is None:
        return
    summary_line(ds)
    for a in ds.meta.get("adjustments", []):
        st.warning(f"Adjusted: {a}")
    calib = ds.meta["calibrated_baseline_rate"]
    if abs(calib - ds.cfg.base_churn_rate) > 0.05:
        st.warning(f"The requested base churn rate ({ds.cfg.base_churn_rate:.0%}) could not be reached with this "
                   f"population and time window; the calibrated baseline is {calib:.0%}.")
    render_kpis(ds, ds_id)
    render_overview(ds, ds_id)


def render_overview(ds, ds_id) -> None:
    tables, flat = ds.tables, ds.flat
    names = list(tables)
    with TH.glass_card(st, "tables", "Tables", "Table preview", "01"):
        pick = st.selectbox("Table", names, index=names.index("ml_flat"), key="preview_table")
        df = tables[pick]
        st.caption(f"{len(df):,} rows x {df.shape[1]} columns")
        st.dataframe(df.head(200), width="stretch", height=320)

    with TH.glass_card(st, "sample", "Text", "Sample support text and cancellation feedback", "02"):
        t = tables["support_tickets"]
        if len(t):
            sample = t.sample(min(5, len(t)), random_state=1)[["category", "sentiment", "message"]]
            st.dataframe(sample, hide_index=True, width="stretch")
        fb = tables["subscriptions"]
        fb = fb[fb["cancellation_feedback"].fillna("") != ""]
        if len(fb):
            st.dataframe(fb.sample(min(4, len(fb)), random_state=2)[["churn_reason", "cancellation_feedback"]],
                         hide_index=True, width="stretch")

    with TH.glass_card(st, "quality", "Validation", "Data quality report", "03"):
        q = c_quality(ds_id, tables)
        a, b, c = st.columns(3)
        a.metric("Max single-feature AUC", f"{q['max_univariate_auc']:.3f}")
        b.metric("Leakage suspects", len(q["leakage_suspects"]))
        c.metric("Integrity issues", len(q["integrity_issues"]))
        st.json(q, expanded=False)
        leak = c_leak(ds_id, flat)
        st.dataframe(leak.sort_values("univariate_auc", ascending=False).head(12), hide_index=True, width="stretch")
        if q["leakage_suspects"]:
            st.error("Suspicious features found; review the table above.")
        else:
            st.success("No leakage suspects: no single feature predicts churn suspiciously well.")


def render_analytics_page() -> None:
    head("PROJECT / ANALYTICS", "Analytics", "Retention, cohorts and the drivers behind churn.")
    ds, ds_id = require_dataset()
    if ds is None:
        return
    summary_line(ds)
    sv = c_survival(ds_id, ds.tables["subscriptions"], ds.meta["last_month"])
    render_analytics(ds, ds_id, sv)


def render_analytics(ds, ds_id, sv) -> None:
    flat, subs, last = ds.flat, ds.tables["subscriptions"], ds.meta["last_month"]

    with TH.glass_card(st, "retention", "Retention", "Retention and cancellations", "01"):
        a, b = st.columns(2)
        with a:
            fig = px.line(sv, x="tenure_month", y="survival", title="Retention (Kaplan-Meier) curve")
            fig.update_traces(line=dict(color=TH.PRIMARY, width=3))
            fig.update_yaxes(range=[0, 1.02], tickformat=".0%")
            st.plotly_chart(style(fig), width="stretch")
            st.markdown(TH.caption("Share of customers still subscribed after each month of tenure."), unsafe_allow_html=True)
        with b:
            ev = c_events(ds_id, subs)
            fig = px.bar(ev, x="month", y="churn_events", title="Cancellations per month")
            fig.update_traces(marker_color=TH.SECONDARY)
            st.plotly_chart(style(fig), width="stretch")
            st.markdown(TH.caption("Spikes show the effect of the scenario (price hike, disruption, competitor...)."),
                        unsafe_allow_html=True)

    with TH.glass_card(st, "cohort", "Cohorts", "Cohort retention", "02"):
        ret = c_cohort(ds_id, subs, last)
        fig = px.imshow(ret.astype(float), aspect="auto", color_continuous_scale="Greens", zmin=0, zmax=1,
                        labels=dict(x="Months since signup", y="Signup cohort", color="Retained"))
        st.plotly_chart(style(fig, margin=dict(l=60, r=20, t=30, b=40)), width="stretch")
        st.markdown(TH.caption("Each row is a signup month; colour is the share still subscribed."), unsafe_allow_html=True)

    with TH.glass_card(st, "drivers", "Drivers", "Churn drivers", "03"):
        group_cols = [c for c in ("plan_type", "acquisition_channel", "region", "gender", "discount_used") if c in flat]
        c1, c2 = st.columns([1, 3])
        with c1:
            by = st.selectbox("Churn rate by", group_cols, key="by_col")
        with c2:
            g = fidelity.churn_by_group(flat, by)
            fig = px.bar(g, x=by, y="churn_rate", text="n", title=f"Churn rate by {by}")
            fig.update_traces(marker_color=TH.PRIMARY, texttemplate="n=%{text}", textposition="outside")
            fig.update_yaxes(tickformat=".0%")
            st.plotly_chart(style(fig), width="stretch")

    skip = {"cutoff_month", "cohort", "age", "gender", "region", "acquisition_channel", "plan_type", "price",
            "discount_used"}
    nums = [c for c in fidelity.feature_columns(flat)
            if c not in skip and pd.api.types.is_numeric_dtype(flat[c])]
    with TH.glass_card(st, "features", "Features", "Feature distributions and sanity checks", "04"):
        d1, d2 = st.columns(2)
        with d1:
            feat = st.selectbox("Feature", nums, key="feat_col")
            fig = px.histogram(flat, x=feat, color=flat["churned"].map({0: "retained", 1: "churned"}), nbins=40,
                               barmode="overlay", opacity=0.7, color_discrete_sequence=[TH.PRIMARY, TH.ORANGE],
                               title=f"{feat} by outcome")
            st.plotly_chart(style(fig), width="stretch")
        with d2:
            dc = fidelity.directional_checks(flat)
            st.markdown("**Sanity checks** (does each feature move churn the expected way?)")
            st.dataframe(dc, hide_index=True, width="stretch")
            st.caption(f"{int(dc['passed'].sum())} of {len(dc)} directional checks pass.")

    reasons = subs[subs["churn_reason"].fillna("") != ""]["churn_reason"].value_counts().reset_index()
    reasons.columns = ["reason", "count"]
    if len(reasons):
        with TH.glass_card(st, "reasons", "Reasons", "Cancellation reasons", "05"):
            fig = px.bar(reasons, x="count", y="reason", orientation="h", title="Cancellation reasons")
            fig.update_traces(marker_color=TH.SECONDARY)
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(style(fig), width="stretch")


def render_model_page() -> None:
    head("PROJECT / MODEL TEST", "Model test", "Train baseline classifiers on the ML table to confirm the data is learnable.")
    ds, _ = require_dataset()
    if ds is None:
        return
    summary_line(ds)
    render_model(ds)


def render_model(ds) -> None:
    flat = ds.flat
    st.markdown(TH.note("A quick sandbox to confirm the data is learnable. Models are trained on the ML table; "
                        "move the threshold to trade precision for recall without retraining."),
                unsafe_allow_html=True)
    c1, c2, c3 = st.columns([3, 2, 1])
    chosen = c1.multiselect("Models", list(MODEL_CHOICES), default=list(MODEL_CHOICES), key="model_pick")
    split = c2.radio("Split", ["stratified", "time"], horizontal=True, key="split_pick",
                     help="'time' trains on earlier cutoffs and tests on later ones.")
    run = c3.button("Train", type="primary", key="train_btn")
    if run and chosen:
        with st.spinner("Training..."):
            try:
                st.session_state.model_res = model_eval.train_and_evaluate(
                    flat, tuple(MODEL_CHOICES[m] for m in chosen), split, int(st.session_state.w_seed))
            except Exception as e:
                st.error(f"Training failed: {e}")
    res = st.session_state.get("model_res")
    if not res:
        st.info("Pick models and click **Train**.")
        return

    thr = st.slider("Decision threshold", 0.05, 0.95, 0.50, 0.05, key="thr",
                    help="Customers with predicted churn probability above this are flagged as churners.")
    m = model_eval.metrics_at_threshold(res["y_test"], res["scores"], thr)
    st.dataframe(m, hide_index=True, width="stretch")
    st.caption(f"Train rows {res['n_train']:,} / test rows {res['n_test']:,}; positives: "
               f"train {res['train_pos_rate']:.1%}, test {res['test_pos_rate']:.1%}.")
    if res["split"] == "time":
        st.caption("In a time split the test set contains only late cutoffs, so its churn rate can differ from "
                   "training. That is expected, not a bug.")

    a, b = st.columns(2)
    with a:
        fig = go.Figure()
        for i, (label, (fpr, tpr)) in enumerate(res["roc"].items()):
            fig.add_trace(go.Scatter(x=fpr, y=tpr, name=label, mode="lines",
                                     line=dict(color=TH.PALETTE[i % len(TH.PALETTE)], width=3)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="chance", mode="lines",
                                 line=dict(color="#6e7681", dash="dash")))
        fig.update_layout(title="ROC curves", xaxis_title="False positive rate", yaxis_title="True positive rate")
        st.plotly_chart(style(fig), width="stretch")
    with b:
        label = st.selectbox("Feature importance for", list(res["importance"]), key="imp_pick")
        imp = res["importance"][label].sort_values(ascending=False).head(12)
        idf = pd.DataFrame({"feature": imp.index, "importance": imp.values})
        fig = px.bar(idf, x="importance", y="feature", orientation="h", title="Top drivers")
        fig.update_traces(marker_color=TH.PRIMARY)
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(style(fig), width="stretch")

    with st.expander("Optional: compare with the real IBM Telco dataset"):
        st.caption("Upload `WA_Fn-UseC_-Telco-Customer-Churn.csv`. The file stays in memory for this session only. "
                   "Telco is in USD, so use the US market for a meaningful comparison.")
        up = st.file_uploader("Telco CSV", type="csv", key="telco_up")
        if up is not None:
            telco = telco_compare.parse_telco(pd.read_csv(up))
            if telco is None:
                st.error("That does not look like the IBM Telco CSV (expected columns missing).")
            else:
                st.json(telco_compare.compare_to_telco(flat, telco))


def render_export_page() -> None:
    head("PROJECT / EXPORT", "Export", "Download the tables as CSV or Parquet, or everything as one ZIP.")
    ds, ds_id = require_dataset()
    if ds is None:
        return
    summary_line(ds)
    with TH.glass_card(st, "export", "Files", "Generated tables", "01"):
        render_downloads(ds, ds_id)


def render_downloads(ds, ds_id) -> None:
    tables = ds.tables
    info = pd.DataFrame({"table": list(tables), "rows": [len(t) for t in tables.values()],
                         "columns": [t.shape[1] for t in tables.values()]})
    st.dataframe(info, hide_index=True, width="stretch")
    if st.session_state.get("dl_ready") != ds_id:
        st.button("Prepare download files", type="primary", key="prep_btn",
                  on_click=lambda: st.session_state.update(dl_ready=ds_id))
        st.caption("Files are built on demand so the page stays fast.")
        return
    files = c_files(ds_id, tables)
    for name, (csv, pq) in files.items():
        a, b, c = st.columns([3, 1, 1])
        a.markdown(f"**{name}**")
        b.download_button("CSV", csv, f"{name}.csv", "text/csv", key=f"dl_csv_{name}")
        if pq:
            c.download_button("Parquet", pq, f"{name}.parquet", key=f"dl_pq_{name}")
    st.write("")
    import json
    st.download_button("Download all (ZIP)", c_zip(ds_id, tables, json.dumps(ds.cfg.to_dict(), default=str)),
                       "churnsynth_dataset.zip", "application/zip", key="dl_zip", type="primary")


def render_docs_page() -> None:
    head("PROJECT / DOCS", "Docs", "What the generator produces, how to use it, and what it is for.")
    with TH.glass_card(st, "docs", "Documentation", "Guide and reference", "01"):
        t1, t2, t3, t4, t5 = st.tabs(["Quick start", "Scenarios", "Data schema", "Code and CLI", "About"])
        with t1:
            render_docs_quickstart()
        with t2:
            render_docs_scenarios()
        with t3:
            render_docs_schema()
        with t4:
            render_docs_code()
        with t5:
            render_about()


def render_docs_quickstart() -> None:
    st.markdown("""
1. Open **Configure** and pick a product type, category and market.
2. Choose a scenario and tune its sliders, or describe it in plain English and click *Fill settings from text*.
3. Press **Generate dataset**. Then use **Data preview**, **Analytics** and **Model test**, and finish in **Export**.

**Tips**
- The same seed always gives identical data, so results are reproducible.
- *Target base churn rate* applies to the no-shock world; the scenario then moves churn away from it.
- AI text is optional. Without a key, built-in templates are used, matched to the product type.
""")


def render_docs_scenarios() -> None:
    rows = [{"Scenario": SCENARIO_LABELS[k], "What it models": v[0], "Effect on the data": v[2]}
            for k, v in SCENARIO_INFO.items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def render_docs_schema() -> None:
    st.dataframe(pd.DataFrame(SCHEMA_ROWS, columns=["Table", "Columns"]), hide_index=True, width="stretch")
    st.markdown("**Product-specific labels**")
    st.dataframe(pd.DataFrame(PRODUCT_TABLE, columns=["Product type", "Ticket categories (examples)",
                                                      "Churn reasons (examples)"]),
                 hide_index=True, width="stretch")
    st.caption("`units_delivered`, `skips` and `late_events` mean boxes shipped / skipped / late for box "
               "products, and billing cycles served / unused / degraded-service events for digital products.")


def render_docs_code() -> None:
    st.markdown("**Python**")
    st.code("""from src.config import preset
from src.generator.pipeline import generate_dataset

ds = generate_dataset(preset("competitor_launch", n_customers=5000,
                             product_name="Movie Streaming", market="India",
                             currency="INR", base_price=299.0, seed=7))
flat = ds.flat            # ML-ready table
print(ds.meta["achieved_rate"])""", language="python")
    st.markdown("**Command line**")
    st.code('python -m src.cli --scenario price_hike --customers 5000 --out data/run1\n'
            'python -m src.cli --prompt "feature removal on our SaaS tool, 8000 customers"', language="bash")


def render_about() -> None:
    st.markdown("""
ChurnSynth AI is a synthetic-data generator for **subscription churn** research and ML prototyping.
Instead of copying real records, it **simulates** customers month by month: hidden traits (price sensitivity,
engagement, loyalty), renewals, payments, support interactions and cancellations drive a hazard model whose
base level is calibrated to the churn rate you choose.

**Where AI fits.** A language model may turn a plain-English description into a validated scenario and write
realistic ticket and cancellation text. It never generates the numbers: all values come from the seeded simulator,
and every parsed value is clamped to safe ranges. With no API key the app uses template text.

**Intended use.** Prototyping pipelines, teaching churn modelling, testing dashboards and stress-testing ML code.

**Limitations.** Relationships are plausible, not measured from real customers. One scenario per run, coarse
personas, and two markets (US, India). Do not use the output for real business decisions.

**Stack.** Python, NumPy, pandas, scikit-learn, Streamlit, Plotly; Anthropic, OpenAI or Gemini are optional.
""")
    if GITHUB_URL:
        st.link_button("View source on GitHub", GITHUB_URL)


# --------------------------------------------------------------------------------------
# Router
# --------------------------------------------------------------------------------------
init_state()
pill_slot = render_topbar()
render_nav()
ROUTES = {"Configure": render_configure, "Data preview": render_preview, "Analytics": render_analytics_page,
          "Model test": render_model_page, "Export": render_export_page, "Docs": render_docs_page}
ROUTES[st.session_state.page]()
pill_slot.markdown(TH.status_pill(st.session_state.get("ds") is not None), unsafe_allow_html=True)
render_footer()
