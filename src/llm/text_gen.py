"""Support-ticket and cancellation-feedback text generation.

Cost-aware design: instead of one LLM call per ticket (thousands), we ask the LLM for a
small *pool* of messages per (category x sentiment) cell, cache it to disk, and sample
from the pool.  Templates fill any gap, so output is always produced.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from src.config import product_family
from src.llm.client import LLMClient
from src.llm import templates as T

CATEGORIES = T.CATEGORY_SLOTS["box"]          # kept for backwards compatibility
SENTIMENTS = ["negative", "neutral", "positive"]
REASONS = list(T.CANCEL_TEMPLATES)
_FAMILY_DESC = {"box": "physical subscription box company",
                "streaming": "streaming / digital content subscription service",
                "saas": "B2B/B2C software (SaaS) company"}


def _extract_json(text: str):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    m = re.search(r"(\{.*\}|\[.*\])", text, flags=re.S)
    return json.loads(m.group(1) if m else text)


class TextGenerator:
    def __init__(self, client: LLMClient | None = None, product: str = "box",
                 per_cell: int = 5, cache_path: str | Path | None = None, family: str | None = None):
        self.client, self.product, self.per_cell = client, product, per_cell
        self.family = family or product_family(product)
        self.cache_path = Path(cache_path) if cache_path else None
        self.pool: dict[str, list[str]] = {}
        self.mode = "template"
        self.llm_calls = 0
        if self.cache_path and self.cache_path.exists():
            try:
                self.pool = json.loads(self.cache_path.read_text())
            except Exception:
                self.pool = {}

    # -- pool building -----------------------------------------------------
    def build_pool(self) -> None:
        """Fill the pool with LLM text (no-op without a client)."""
        if self.client is None:
            return
        ok = 0
        desc = _FAMILY_DESC.get(self.family, _FAMILY_DESC["box"])
        for cat in T.CATEGORY_SLOTS[self.family]:
            key = f"ticket|{self.product}|{cat}"
            if f"{key}|negative" in self.pool:   # ticket pools are stored per sentiment
                ok += 1
                continue
            sys_p = (f"You write realistic, short customer-support messages for a {desc}. "
                     "Output ONLY JSON.")
            user = (f"Product: {self.product}. Category: {cat}. Write {self.per_cell} distinct "
                    f"messages for EACH sentiment (negative, neutral, positive), 1-3 sentences, "
                    f"informal, no real names or personal data. Return JSON: "
                    f'{{"negative": [...], "neutral": [...], "positive": [...]}}')
            self._ask(key, sys_p, user, ok_keys=SENTIMENTS)
            ok += key in self.pool
        for reason in T.REASON_LABELS[self.family]:
            key = f"cancel|{self.product}|{reason}"
            if key in self.pool:
                continue
            sys_p = (f"You write short, realistic cancellation feedback for a {desc}. "
                     "Output ONLY JSON.")
            user = (f"Product: {self.product}. Cancellation reason: {reason}. Write "
                    f"{self.per_cell} distinct feedback comments (1-2 sentences, mixed angry and "
                    f'polite, no personal data). Return JSON: {{"comments": [...]}}')
            self._ask(key, sys_p, user, ok_keys=["comments"])
        if any(k.startswith(("ticket|", "cancel|")) for k in self.pool):
            self.mode = "llm"
        if self.cache_path:
            try:   # read-only hosts (some cloud platforms) must not crash generation
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                self.cache_path.write_text(json.dumps(self.pool))
            except OSError:
                pass

    def _ask(self, key, system, user, ok_keys):
        try:
            self.llm_calls += 1
            data = _extract_json(self.client.complete(system, user, max_tokens=900))
            if all(isinstance(data.get(k), list) and data[k] for k in ok_keys):
                for k in ok_keys:  # store per-sentiment sub-pools
                    self.pool[key if ok_keys == ["comments"] else f"{key}|{k}"] = \
                        [str(x)[:400] for x in data[k]]
        except Exception:
            pass  # silent fallback to templates for this cell

    # -- sampling ----------------------------------------------------------
    def ticket_message(self, category: str, sentiment: str, rng: np.random.Generator) -> str:
        pool = self.pool.get(f"ticket|{self.product}|{category}|{sentiment}")
        if pool and rng.random() < 0.85:
            return str(rng.choice(pool))
        return T.render_ticket(category, sentiment, rng, self.product, self.family)

    def cancellation_feedback(self, reason: str, rng: np.random.Generator) -> str:
        pool = self.pool.get(f"cancel|{self.product}|{reason}")
        if pool and rng.random() < 0.85:
            return str(rng.choice(pool))
        return T.render_cancellation(reason, rng, self.product)
