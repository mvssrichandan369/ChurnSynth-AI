"""Static content for the app: scenario labels, presets, docs text."""
from __future__ import annotations

SCENARIO_LABELS = {
    "baseline": "Baseline (business as usual)",
    "new_product_launch": "New product launch",
    "price_hike": "Price hike",
    "promo_heavy": "Promo-heavy acquisition",
    "supply_chain_disruption": "Supply-chain / service disruption",
    "content_library_refresh": "Content / feature refresh",
    "competitor_launch": "Competitor launch",
    "free_trial_conversion": "Free-trial conversion",
    "feature_removal": "Feature removal",
}

# short description, who it fits, what it does to the data
SCENARIO_INFO = {
    "baseline": ("Steady state with no external shock.", "all",
                 "Reference world used to calibrate the base churn rate."),
    "new_product_launch": ("A fresh launch with early-tenure teething problems.", "all",
                           "Higher churn in the first months of life plus extra logistics/service issues."),
    "price_hike": ("List price rises at a chosen month.", "all",
                   "Price-sensitive customers churn most; higher renewal-time exits."),
    "promo_heavy": ("A big share of customers join on a discount.", "all",
                    "Discounted customers are less engaged and churn when the discount ends."),
    "supply_chain_disruption": ("Delivery delays (box) or outages / quality drops (digital).", "all",
                                "Late/failed events spike for a window; tickets and sentiment worsen."),
    "content_library_refresh": ("New catalogue / big feature release.", "digital",
                                "Engagement rises and churn drops for several months, then fades."),
    "competitor_launch": ("A rival launches a cheaper or better offer.", "all",
                          "Churn rises from the launch month; price-sensitive users defect first."),
    "free_trial_conversion": ("A share of customers start on a free / discounted trial.", "all",
                              "Elevated early churn and a spike when the trial converts to paid."),
    "feature_removal": ("A feature customers rely on is taken away.", "all",
                        "Affected users lose satisfaction and churn spikes, then slowly decays."),
}

# preset name -> widget values (family/category choose the product)
PRESETS = {
    "Streaming price hike": dict(
        family="streaming", category="Movie Streaming", market="US", scenario="price_hike",
        n_customers=4000, n_months=18, base_churn_rate=0.12, price_hike_pct=20.0, price_hike_month=9),
    "SaaS competitor launch": dict(
        family="saas", category="SaaS Platform", market="US", scenario="competitor_launch",
        n_customers=4000, n_months=18, base_churn_rate=0.10, disruption_start=8, disruption_severity=0.7),
    "Snack box promo": dict(
        family="box", category="Snack Box", market="US", scenario="promo_heavy",
        n_customers=4000, n_months=18, base_churn_rate=0.15, promo_share=0.6, promo_discount=0.3, promo_months=3),
    "India OTT free trial": dict(
        family="streaming", category="OTT / TV", market="India", scenario="free_trial_conversion",
        n_customers=4000, n_months=18, base_churn_rate=0.14, promo_share=0.5, promo_discount=0.5, promo_months=1),
}

FEATURE_CARDS = [
    ("Behaviour-based simulation",
     "Customers are simulated month by month with hidden traits, renewals, payments, support and engagement. Churn comes out of that behaviour."),
    ("Calibrated churn rate",
     "Choose a target base churn rate. The generator calibrates to it, then applies the selected scenario."),
    ("Box, streaming and SaaS",
     "Ticket categories, cancellation reasons and wording follow the product type."),
    ("Plain-English scenarios",
     "Describe a scenario in a sentence. A language model or a rule parser turns it into validated settings."),
    ("Built-in quality checks",
     "Leakage detection, range and integrity checks, directional sanity tests and a model sandbox."),
    ("Ready-to-use exports",
     "Five relational tables and one ML-ready table as CSV, Parquet or a single ZIP."),
]

STEPS = [
    ("Describe", "Choose a product, a market and a scenario, or just type what you want in plain English."),
    ("Generate", "The engine simulates customers month by month, then builds tables and text."),
    ("Evaluate", "Explore retention, churn drivers and train quick models to sanity-check the data."),
]

SCHEMA_ROWS = [
    ("customers", "customer_id, age, gender, city, region, signup_date, acquisition_channel, plan_type, price, currency, discount_used"),
    ("subscriptions", "subscription_id, customer_id, spell, start_date, end_date, status, churn_reason, cancellation_feedback"),
    ("payments", "payment_id, customer_id, payment_date, amount, currency, payment_type, status, attempt"),
    ("monthly_activity", "customer_id, month, lifecycle_stage, units_delivered, skips, late_events, logins, app_usage_minutes, customization_changes, is_paused"),
    ("support_tickets", "ticket_id, customer_id, created_at, category, message, sentiment, sentiment_score, resolution_hours, refund_amount"),
    ("ml_flat", "one row per customer-cutoff: static attributes + windowed behaviour/payment/support features + `churned` label"),
]

PRODUCT_TABLE = [
    ("Subscription box", "late_delivery, missing_item, quality_issue", "late_deliveries, repeated_skips"),
    ("Streaming & digital", "playback_issue, missing_content, content_quality", "playback_quality, low_usage, content_library"),
    ("SaaS / software", "downtime_outage, bug_report, missing_feature, integration_issue", "reliability_issues, low_usage"),
]
