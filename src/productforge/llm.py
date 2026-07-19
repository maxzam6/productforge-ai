from __future__ import annotations

import json
from typing import Any

from openai import OpenAI

from .config import Settings


class DeepSeekClient:
    def __init__(self, settings: Settings, offline: bool = False):
        self.settings = settings
        self.offline = offline or not settings.api_key
        self.calls = 0
        self.client = None if self.offline else OpenAI(api_key=settings.api_key, base_url=settings.base_url)

    def json_completion(self, system: str, user: str, fallback: dict[str, Any]) -> dict[str, Any]:
        if self.offline:
            return fallback
        if self.calls >= self.settings.max_model_calls:
            return fallback
        self.calls += 1
        try:
            response = self.client.chat.completions.create(
                model=self.settings.model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                response_format={"type": "json_object"},
                max_tokens=1800,
            )
            return json.loads(response.choices[0].message.content)
        except Exception as exc:
            result = dict(fallback)
            result["model_fallback_reason"] = type(exc).__name__
            return result

