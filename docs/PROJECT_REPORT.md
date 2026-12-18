# ChurnSynth AI — Project Report

## 1. Problem
Subscription businesses (boxes, streaming, SaaS) launch new product lines constantly, but a new line has little or no churn history.
Teams therefore cannot test churn-prediction pipelines, retention playbooks or monitoring *before* rollout, and real customer data raises privacy concerns.

## 2. Approach
Build a **synthetic data generator that simulates customer lifecycles** instead of sampling a label, so churn emerges from behaviour:

1. **Customer factory** – demographics, acquisition channel, plan (monthly/quarterly/annual), price, discount, and *hidden* traits (price sensitivity, engagement, satisfaction, payment risk). Observed columns are only noisy proxies of these traits.
2. **Lifecycle engine** – a monthly loop. Behaviour (skips, late deliveries, logins, app minutes, customisation), billing (failure → retry → involuntary churn) and support tickets are generated, satisfaction is updated, then a **logistic hazard** `P(churn) = σ(b0 + price + lateness + skips + support + engagement + satisfaction + seasonality + scenario shock + unobserved noise)` decides churn. Decisions occur only at renewal points (annual customers cannot leave mid-term). Stages (onboarding → engaged ⇄ at-risk → churned → reactivated) are derived from the hazard.
3. **Calibration** – bisection on `b0` in the *no-shock* world so the ML-table positive rate matches the user's target (the class-imbalance control). Scenarios (price hike, promo-heavy, supply-chain disruption, new launch, content refresh, competitor launch, free-trial conversion, feature removal) are then applied as shocks, so their effect is a measurable **lift** over base churn.
4. **ML table** – one snapshot per customer: features from a 3-month window, label = churn in the next 2 months. This prevents temporal leakage by construction.
5. **GenAI layer** – (a) natural language → validated `ScenarioConfig` + personas; (b) support-ticket and cancellation text with matching sentiment, generated as a cached pool per category×sentiment to limit API cost. Rule-based parser and templates provide a full offline fallback. The LLM never produces numeric data.
6. **Validation** – face-validity (directional) checks, survival/cohort curves, three baseline models, leakage/range/duplicate/referential checks, optional Telco comparison.

## 3. Architecture
See the diagram in `README.md`. Modules: `config` → `generator` (+`simulator`) → `llm` (parser, text) → `evaluation` → `app`/`cli`.

## 4. Results (seed 42, 5 000 customers, 18 months, template text)
- **Calibration:** targets 5 %, 15 %, 30 % → achieved 5.2 %, 15.3 %, 31.0 %.
- **Scenario lift (ML churn rate):** baseline 15.3 % → launch 16.7 %, promo-heavy 18.8 %, price hike +15 % 21.1 %, supply-chain disruption 21.5 % (late-delivery rate 5.6 % → 12.2 %).
- **Face validity:** 9/9 expected directions hold (e.g. higher late-rate and skip-rate ↔ more churn; more logins/app minutes/customisation ↔ less churn).
- **Baseline models (default scenario):** Logistic Regression ROC-AUC 0.773 (recall 0.76, precision 0.28), Random Forest 0.747, gradient boosting 0.764. Time-based split gives slightly lower AUC (≈ 0.69 for LR in an early run), as expected.
- **Quality:** no leakage suspects (max single-feature AUC ≈ 0.65), 0 range issues, 0 integrity issues, 0 duplicate rows. An injected leak is caught by the detector in the unit tests.
- **Digital scenarios (n = 5 000, seed 42):** content refresh 12.9 %, competitor launch 18.5 %, free-trial conversion 20.0 %, feature removal 18.7 %. Severity sliders move churn monotonically (e.g. competitor 14.6 % → 19.3 % → 23.8 % at severity 0 / 0.5 / 1).
- **Tests:** 63 tests pass, including a regression guard that the five original scenarios keep their churn numbers, direction-of-effect tests for the four digital scenarios, and checks that streaming / SaaS data contains no box language.

Interpretation: AUC near 0.75–0.80 is deliberate — hidden traits and noise cap achievable accuracy, which is more realistic for testing than an "easy" dataset.

## 5. Limitations
- Structure encodes *assumed* mechanisms; it cannot prove real-world performance and may miss patterns in real customers.
- Single scenario per run; coarse personas; two markets (US, India).
- Template text is repetitive (≈ 64 % duplicates); LLM mode helps but was only unit-tested with a mock client; the Streamlit UI was smoke-tested with a mocked Streamlit API, so run it once in a real browser before publishing.
- Telco comparison covers three shared concepts only; telecom ≠ subscription boxes.
- Parameter weights are hand-set, not fitted to proprietary data.

## 6. Future work
Fit hazard weights to a client's aggregated statistics; stacked/overlapping scenarios; customer-level discrete-choice for plan switching; uplift/what-if simulation of retention offers; privacy metrics (nearest-neighbour distance, membership inference) if seeded from real data; richer LLM personas with consistency checks; drift-simulation for monitoring tests.
