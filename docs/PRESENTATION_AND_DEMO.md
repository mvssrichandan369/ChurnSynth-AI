# Presentation outline (5 slides) + demo script + viva cheat-sheet

## Slides
**1. The problem & the idea** — New subscription lines have no churn history; real data is scarce and sensitive. *ChurnSynth AI* simulates customer lifecycles to produce realistic, fully synthetic churn data for testing models early. Visual: before/after (empty table → generated tables).

**2. How it works (architecture)** — NL prompt → LLM/rules → `ScenarioConfig` → customer factory → monthly hazard simulation → relational tables → ML snapshot table → validation → UI. Callouts: "LLM never touches numbers", "label derived from behaviour", "template fallback".

**3. The simulation engine** — Latent traits + noisy proxies; drivers (price, late deliveries, skips, payment failures, support, engagement, seasonality); stage machine; renewal-point decisions; calibrated intercept; four scenario shocks. Visual: hazard formula + stage diagram.

**4. Results & validation** — Calibration (5/15/30 % → 5.2/15.3/31.0 %); scenario lift table; 9/9 directional checks; AUC ≈ 0.75–0.80; leakage/range/duplicate/FK checks all clean; 63 tests. Visual: retention curves per scenario + metrics table.

**5. Limitations & next steps** — Assumed (not learned) structure; one scenario per run; template-text repetition. Next: fit to aggregate client stats, stacked scenarios, retention-offer what-ifs, privacy metrics.

## Demo script (≈ 6 min)
1. *(0:00)* Open the app; point out the **GenAI badge** ("template fallback" or provider name).
2. *(0:30)* Type **"simulate a price hike of 15% on a new vegan snack box"** → *Fill settings from text*. Show sliders auto-filled (price hike 15 %, product "Vegan Snack Box") and the persona note.
3. *(1:30)* Set 5 000 customers, seed 42 → **Generate**. Mention calibration happens first.
4. *(2:00)* **Data Preview:** KPI tiles (baseline 15 % → achieved ≈ 20 %), open `support_tickets` to show text matching sentiment, open `ml_flat`, expand the quality report (no leakage).
5. *(3:00)* **Visual Analytics:** retention curve, cohort heatmap (note the dip after the hike month), churn reasons (price share rises), feature histogram (`logins_win` by churn).
6. *(4:15)* **Model Test:** train all three models; read AUC/recall; switch to *time* split and explain the small drop; show leakage table.
7. *(5:15)* Change scenario to **supply-chain disruption** → Generate → show late-delivery spike and higher churn.
8. *(5:45)* **Download:** ZIP of all tables. Close with limitations.

Fallback if the live demo fails: `python -m src.cli --scenario price_hike --out data/demo` and walk through the printed summary and CSVs.

## Viva cheat-sheet (likely questions)
- **Why simulate instead of just sampling a churn label?** So correlations arise from causal-looking mechanisms; a random label would give models nothing real to learn.
- **How do you control class imbalance?** Bisection on the hazard intercept against a target positive rate computed exactly as the ML table builds it; base rate is calibrated before scenario shocks.
- **Why is AUC only ~0.77?** Hidden traits + noise; a 0.99 AUC would indicate leakage or an unrealistically easy dataset.
- **How do you prevent leakage?** Features only from the observation window; label strictly in the following H months; churned-before-cutoff customers excluded; automated leakage detector (single-feature AUC, correlation, suspicious names) plus a test that injects a leak.
- **What does the LLM do and not do?** It parses scenarios into a clamped config and writes text. It never generates numbers; failures fall back to rules/templates.
- **How is realism validated without real data?** Directional face-validity checks, survival/cohort shapes, range and integrity checks, optional Telco comparison (KS, TSTR) — acknowledging it is a plausibility benchmark.
- **Why a logistic hazard?** Standard discrete-time survival form: interpretable, composable, easily calibrated.
- **Why renewal-point decisions?** Annual/quarterly customers cannot leave mid-term; hazard is compounded over the term.
- **Biggest weakness?** Mechanisms and weights are assumptions; use the data for pipeline/stress testing, not as proof of real performance.
- **Privacy?** No real data is used or learned from; all values come from parametric distributions and a simulator.
