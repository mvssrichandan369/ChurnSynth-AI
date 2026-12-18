# 📉 ChurnSynth AI: Synthetic Subscription Churn Generator

Generate realistic, **fully synthetic** subscription customer lifecycles for **boxes, streaming services and SaaS**:
a relational schema, an ML-ready churn table, GenAI-assisted scenarios and text, built-in validation and a
website-style Streamlit app. Use it to stress-test churn models and retention playbooks **before** real churn data exists.

> Screenshots: add `home.png`, `generator.png` and `analytics.png` to `docs/screenshots/` and embed them here with `![Home](docs/screenshots/home.png)`.

## Features
- **9 scenarios:** baseline, new product launch, price hike, promo-heavy, supply-chain/service disruption, **content refresh, competitor launch, free-trial conversion, feature removal**.
- **3 product types:** box, streaming & digital, SaaS, each with its own ticket categories, cancellation reasons and wording.
- **2 markets:** US (USD) and India (INR) with their own city/region sets and price scale.
- **Calibrated churn:** pick a base churn rate; the engine calibrates to it, then applies the scenario shock.
- **Quality built in:** leakage detector, range / integrity / duplicate checks, directional sanity tests, model sandbox with a live decision threshold.
- **Lab-style UI:** a light frosted-glass interface with a six-module sidebar (Configure, Data preview, Analytics, Model test, Export, Docs), KPI tiles, example scenarios and CSV / Parquet / ZIP exports.

## Why this design?
| Idea | Why |
|---|---|
| Simulate behaviour, *derive* the label | Churn emerges from drivers (service problems, skips, failed payments, support, price), so a model learns structure, not noise. |
| Latent traits + noisy observed proxies | Realistic ceiling (ROC-AUC about 0.75-0.80, not 0.99). |
| Calibrated logistic hazard | Bisection on the intercept hits your target class imbalance. |
| Snapshot table: window features, future label | No temporal leakage by construction. |
| LLM never touches numbers | The LLM writes *config* (clamped by validation) and *text*; the numeric engine stays deterministic and seedable. |
| Template fallback | Everything runs offline with no API key. |

## Architecture
```
 Streamlit UI (app/) ── sidebar + NL box ──┐
 CLI (src/cli.py) ─────────────────────────┤
                                           ▼
   ┌── LLM layer (src/llm) ──────────────────────────────┐
   │ scenario_parser: text -> ScenarioConfig (clamped)    │  no key / bad JSON
   │ text_gen: ticket + cancellation text (pooled+cached) │ ───────────────► rules + templates
   └───────────────┬─────────────────────────────────────┘
                   ▼ ScenarioConfig (+ personas)
   ┌── Generator (src/generator) ──────────────────────────────────────────┐
   │ customers.py  demographics, channel, plan, price, latent traits        │
   │ simulator/    logistic hazard + stage machine + scenario shocks        │
   │               (calibrate b0 on the no-shock world, then apply shock)   │
   │ tables.py     subscriptions · monthly_activity · payments · tickets    │
   │ features.py   snapshot window features + churned label                 │
   └───────────────┬───────────────────────────────────────────────────────┘
                   ▼
   ┌── Evaluation (src/evaluation) ────────────────────────────────────────┐
   │ fidelity (survival, cohorts, directional checks, KS/JS)               │
   │ model_eval (LogReg · RF · XGBoost)   quality_checks (leakage/dupes/FK)│
   │ telco_compare (optional public-data benchmark, TSTR)                  │
   └────────────────────────────────────────────────────────────────────────┘
```

## Setup (about 2 minutes)
```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
cp .env.example .env                                      # optional: add ONE LLM key
```
Only `numpy pandas scipy scikit-learn` are required for the generator, CLI and tests. Streamlit (>= 1.50) and Plotly are needed for the UI,
`pyarrow` for Parquet; `xgboost` is optional (falls back to scikit-learn's HistGradientBoosting).

## Usage
**UI**
```bash
streamlit run app/streamlit_app.py
```
In **Configure**, pick an example and click **Load example scenario**, or type *"a competitor launches for our movie streaming service in India"* and click **Fill settings from text**, then press **Generate dataset**.

**CLI**
```bash
python -m src.cli --scenario price_hike --customers 5000 --out data/run1
python -m src.cli --scenario competitor_launch --product "Movie Streaming" --market India
python -m src.cli --prompt "feature removal on our SaaS tool, 8000 customers"
```

**Python**
```python
from src.config import preset
from src.generator.pipeline import generate_dataset

ds = generate_dataset(preset("competitor_launch", n_customers=5000, product_name="Movie Streaming",
                             market="India", currency="INR", base_price=299.0, seed=7))
flat = ds.flat                      # ML-ready table
print(ds.meta["achieved_rate"])
```

## Scenarios (5 000 customers, 18 months, seed 42, base churn target 15 %)
| Scenario | Churn in ML table |
|---|---|
| baseline | 15.3 % |
| new_product_launch | 16.7 % |
| price_hike (+15 %) | 21.1 % |
| promo_heavy | 18.8 % |
| supply_chain_disruption | 21.5 % |
| content_library_refresh | 12.9 % |
| competitor_launch | 18.5 % |
| free_trial_conversion | 20.0 % |
| feature_removal | 18.7 % |

## Data schema
| Table | Key columns |
|---|---|
| `customers` | customer_id, age, gender, city, region, signup_date, acquisition_channel, plan_type, price, currency, discount_used |
| `subscriptions` | subscription_id, customer_id, spell, start/end date, status, churn_reason, cancellation_feedback |
| `payments` | payment_id, customer_id, payment_date, amount, currency, payment_type (charge/refund), status, attempt |
| `monthly_activity` | customer_id, month, lifecycle_stage, units_delivered, skips, late_events, logins, app_usage_minutes, customization_changes |
| `support_tickets` | ticket_id, customer_id, created_at, category, message, sentiment, sentiment_score, resolution_hours, refund_amount |
| `ml_flat` | one row per customer-cutoff: static attributes + windowed features + `churned` label |

`units_delivered`, `skips` and `late_events` mean boxes shipped / skipped / late for box products, and billing cycles served / unused / degraded-service events for digital products.

## Deploy
**Streamlit Community Cloud** (free)
1. Push this folder to a GitHub repo (the `.gitignore` already excludes `.venv`, `.env` and caches).
2. On share.streamlit.io choose the repo, branch `main`, main file `app/streamlit_app.py`, Python 3.11 or newer.
3. In *Advanced settings > Secrets* add `PUBLIC_MODE = "1"` so visitors can never spend your API key
   (they can still paste their own key in the sidebar). Optionally add `GITHUB_URL`.

**Hugging Face Spaces:** create a *Streamlit* Space, upload the repo, set the same secrets/variables.

Notes for hosting: the customer slider is capped at 20,000 (override with `CHURNSYNTH_MAX_CUSTOMERS`) to keep memory modest;
generated text is cached in `data/text_cache.json` when the disk is writable and silently skipped when it is not.

## Tests
```bash
python -m pytest -q        # 63 tests
```
Includes a regression guard that the five original scenarios keep their churn numbers, direction-of-effect tests for the four digital
scenarios, determinism for every scenario, and checks that streaming / SaaS data contains no box language.

## Status and limitations
- The engine, CLI and tests were executed. The Streamlit app was smoke-tested against a mocked Streamlit API (all pages and flows run without errors) but should be opened in a real browser once before you publish.
- Relationships are plausible, not measured from real customers; do not use the output for real business decisions.
- One scenario per run, coarse personas, two markets.
- Template text is repetitive; GenAI mode improves variety but is only unit-tested with a mock client.

## Repo layout
`src/` engine (config, generator, simulator, llm, evaluation) · `app/` Streamlit app (`streamlit_app.py`, `theme.py` for all styling, `content.py`) · `tests/` · `docs/` · `data/sample/` sample CSVs · `notebooks/` demo.
