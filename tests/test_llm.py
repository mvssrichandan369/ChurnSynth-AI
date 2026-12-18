"""Tests for the GenAI layer: scenario parsing (LLM + fallback) and text generation."""
import json
import os

import numpy as np

from src.llm.client import MockClient, get_client
from src.llm.scenario_parser import parse_scenario
from src.llm.text_gen import TextGenerator


def test_rule_based_parser_price_hike():
    r = parse_scenario("simulate a price hike of 15% on a new vegan snack box")
    assert r.mode == "rules"
    assert r.config.scenario_type == "price_hike" and r.config.price_hike_pct == 15.0
    assert r.config.product_name == "Vegan Snack Box"


def test_rule_based_parser_supply_chain_and_size():
    r = parse_scenario("Severe supply chain disruption for 10,000 customers over 24 months")
    assert r.config.scenario_type == "supply_chain_disruption"
    assert r.config.n_customers == 10000 and r.config.n_months == 24
    assert r.config.disruption_severity == 0.8


def test_rule_based_parser_promo():
    r = parse_scenario("promo-heavy cohort with 40% off, base churn rate of 20%")
    assert r.config.scenario_type == "promo_heavy"
    assert abs(r.config.promo_discount - 0.4) < 1e-9 and abs(r.config.base_churn_rate - 0.2) < 1e-9


def test_llm_parser_clamps_out_of_range_values():
    payload = {"scenario_type": "price_hike", "price_hike_pct": 900, "n_customers": 10,
               "base_churn_rate": 0.2, "bogus_key": 1}
    r = parse_scenario("anything", client=MockClient(json.dumps(payload)))
    assert r.mode == "llm"
    assert r.config.price_hike_pct == 100.0 and r.config.n_customers == 200
    assert r.config.adjustments


def test_llm_parser_handles_markdown_fences():
    raw = "```json\n{\"scenario_type\": \"promo_heavy\"}\n```"
    r = parse_scenario("x", client=MockClient(raw))
    assert r.mode == "llm" and r.config.scenario_type == "promo_heavy"


def test_llm_garbage_falls_back_to_rules():
    r = parse_scenario("price hike of 10%", client=MockClient("sorry I cannot"))
    assert r.mode == "rules" and r.config.price_hike_pct == 10.0
    assert any("LLM parsing failed" in n for n in r.notes)


def test_no_api_key_gives_no_client():
    for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY"):
        os.environ.pop(k, None)
    assert get_client("none") is None
    assert get_client("openai") is None


def test_template_text_always_available():
    tg = TextGenerator(None, "Vegan Snack Box")
    rng = np.random.default_rng(0)
    for cat in ("late_delivery", "billing", "cancellation_request", "unknown_cat"):
        for s in ("negative", "neutral", "positive"):
            assert len(tg.ticket_message(cat, s, rng)) > 5
    assert len(tg.cancellation_feedback("price", rng)) > 5
    assert tg.mode == "template"


def test_llm_text_pool_is_used_and_cached(tmp_path=None):
    import tempfile, pathlib
    reply = json.dumps({"negative": ["LLM_NEG"], "neutral": ["LLM_NEU"], "positive": ["LLM_POS"]})
    client = MockClient(reply)
    cache = pathlib.Path(tempfile.mkdtemp()) / "cache.json"
    tg = TextGenerator(client, "Box", cache_path=cache)
    tg.build_pool()
    assert tg.mode == "llm" and cache.exists()
    rng = np.random.default_rng(1)
    outs = {tg.ticket_message("billing", "negative", rng) for _ in range(40)}
    assert "LLM_NEG" in outs
    calls = client.calls
    TextGenerator(client, "Box", cache_path=cache).build_pool()   # second run: ticket cells cached
    from src.llm.templates import REASON_LABELS
    assert client.calls - calls <= len(REASON_LABELS["box"])   # only cancellation cells (not cached by the mock) may call
