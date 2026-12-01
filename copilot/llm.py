"""Thin LLM wrapper. One interface; OpenAI by default, Gemini via its OpenAI-compatible endpoint."""
from __future__ import annotations

import os
from typing import Protocol


class LLMClient(Protocol):
    def complete(self, system: str, user: str) -> str: ...


# Model names change over time: override them in the sidebar or with COPILOT_MODEL.
PROVIDERS = {
    "openai": {"base_url": None, "model": "gpt-4o-mini", "key_env": "OPENAI_API_KEY"},
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "model": "gemini-2.0-flash",
        "key_env": "GEMINI_API_KEY",
    },
}


class OpenAICompatibleLLM:
    def __init__(self, provider: str = "openai", api_key: str | None = None, model: str | None = None):
        from openai import OpenAI  # imported lazily so tests run without the package

        cfg = PROVIDERS[provider]
        key = api_key or os.getenv(cfg["key_env"])
        if not key:
            raise RuntimeError(f"No API key found. Set {cfg['key_env']} or paste one in the sidebar.")
        self.model = model or os.getenv("COPILOT_MODEL") or cfg["model"]
        self._client = OpenAI(api_key=key, base_url=cfg["base_url"])

    def complete(self, system: str, user: str) -> str:
        resp = self._client.chat.completions.create(
            model=self.model,
            temperature=0,  # deterministic SQL
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        return resp.choices[0].message.content or ""
