"""Provider-agnostic LLM client (Claude / OpenAI / Gemini) + a mock for tests.

`get_client()` returns None when no key / SDK is available so callers can fall back to
the template mode.  Model names are read from env vars because vendors rename models.
"""
from __future__ import annotations

import os
from abc import ABC, abstractmethod

try:  # optional dependency
    from dotenv import load_dotenv
    load_dotenv()
except Exception:  # pragma: no cover
    pass


class LLMClient(ABC):
    name = "base"

    @abstractmethod
    def complete(self, system: str, user: str, max_tokens: int = 1000,
                 temperature: float = 0.7) -> str: ...


class ClaudeClient(LLMClient):
    name = "claude"

    def __init__(self, api_key: str, model: str):
        import anthropic  # lazy import
        self._c = anthropic.Anthropic(api_key=api_key)
        self.model = model

    def complete(self, system, user, max_tokens=1000, temperature=0.7):
        r = self._c.messages.create(model=self.model, max_tokens=max_tokens, system=system,
                                    temperature=temperature,
                                    messages=[{"role": "user", "content": user}])
        return "".join(b.text for b in r.content if getattr(b, "type", "") == "text")


class OpenAIClient(LLMClient):
    name = "openai"

    def __init__(self, api_key: str, model: str):
        from openai import OpenAI
        self._c = OpenAI(api_key=api_key)
        self.model = model

    def complete(self, system, user, max_tokens=1000, temperature=0.7):
        r = self._c.chat.completions.create(
            model=self.model, max_tokens=max_tokens, temperature=temperature,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        return r.choices[0].message.content or ""


class GeminiClient(LLMClient):
    name = "gemini"

    def __init__(self, api_key: str, model: str):
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        self._genai, self.model = genai, model

    def complete(self, system, user, max_tokens=1000, temperature=0.7):
        m = self._genai.GenerativeModel(self.model, system_instruction=system)
        r = m.generate_content(user, generation_config={"max_output_tokens": max_tokens,
                                                        "temperature": temperature})
        return r.text


class MockClient(LLMClient):
    """Returns a canned string; used in unit tests (no network)."""
    name = "mock"

    def __init__(self, response: str = "{}"):
        self.response, self.calls = response, 0

    def complete(self, system, user, max_tokens=1000, temperature=0.7):
        self.calls += 1
        return self.response


def is_public_mode() -> bool:
    """PUBLIC_MODE=1 -> never use the server's API keys for anonymous visitors."""
    return os.getenv("PUBLIC_MODE", "0").strip().lower() in ("1", "true", "yes", "on")


_CANDIDATES = {
    "anthropic": ("ANTHROPIC_API_KEY", "ANTHROPIC_MODEL", "claude-sonnet-5-5", ClaudeClient),
    "claude": ("ANTHROPIC_API_KEY", "ANTHROPIC_MODEL", "claude-sonnet-5-5", ClaudeClient),
    "openai": ("OPENAI_API_KEY", "OPENAI_MODEL", "gpt-4o-mini", OpenAIClient),
    "gemini": ("GOOGLE_API_KEY", "GEMINI_MODEL", "gemini-2.0-flash", GeminiClient),
}


def get_client(provider: str | None = None, api_key: str | None = None) -> LLMClient | None:
    """Create a client, or None (=> template fallback).

    * ``api_key`` given (user pasted their own key): use it with ``provider``; the server's env
      keys are never touched.
    * no ``api_key``: use the server's env keys unless PUBLIC_MODE is on.
    """
    provider = (provider or os.getenv("LLM_PROVIDER", "")).lower().strip()
    if provider in ("none", "off", "template"):
        return None
    if api_key:
        key_env, model_env, default_model, cls = _CANDIDATES.get(provider, _CANDIDATES["anthropic"])
        try:
            return cls(api_key.strip(), os.getenv(model_env, default_model))
        except Exception:  # SDK missing or bad key format
            return None
    if is_public_mode():
        return None
    order = [provider] if provider in _CANDIDATES else ["anthropic", "openai", "gemini"]
    for p in order:
        key_env, model_env, default_model, cls = _CANDIDATES[p]
        key = os.getenv(key_env)
        if not key:
            continue
        try:
            return cls(key, os.getenv(model_env, default_model))
        except Exception:  # SDK missing or bad config -> try next / fallback
            continue
    return None
