"""LLM configuration from environment variables, or from root-level keys in ``.streamlit/secrets.toml``.

All settings are optional; defaults are shown. Environment variables take precedence over secrets.toml.

    BWORTH_LLM_PROVIDER          anthropic          anthropic | openai  (no automatic fallback between them)
    BWORTH_LLM_MODEL             per provider       anthropic: claude-opus-5-5   openai: gpt-6.3-astra
    BWORTH_LLM_EFFORT            high               identification, report, comparison, market research
    BWORTH_LLM_CHAT_EFFORT       medium             chat answers
    BWORTH_LLM_TIMEOUT_S         120
    BWORTH_LLM_MAX_RETRIES       2
    BWORTH_LLM_WEB_SEARCH        1                  0 disables market web research
    BWORTH_LLM_FALLBACKS         1                  Anthropic server-side refusal fallback; 0 disables (OpenAI: unused)

Effort values: low, medium, high, xhigh, max, or ``default`` (send no effort parameter; the model's own default).
Anthropic sends it as ``output_config.effort``; OpenAI as ``reasoning.effort``. Use ``default`` for a model that does
not accept a reasoning effort.

Credentials are never read here and never logged. They come from the provider's own variable: ANTHROPIC_API_KEY
(or an ``ant auth login`` profile) or OPENAI_API_KEY, in the environment or in ``.streamlit/secrets.toml``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping

EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max", "default")
DEFAULT_MODELS = {"anthropic": "claude-opus-5-5", "openai": "gpt-6.3-astra"}


def _flag(v: str | None, default: bool) -> bool:
    return default if v is None else v.strip().lower() not in ("0", "false", "no", "off", "")


def _effort(v: str | None, default: str) -> str:
    v = (v or default).strip().lower()
    return v if v in EFFORT_LEVELS else default


@dataclass(frozen=True)
class LLMConfig:
    provider: str = "anthropic"
    model: str = ""                       # empty: the provider's default from DEFAULT_MODELS
    effort: str = "high"
    chat_effort: str = "medium"
    timeout_s: float = 120.0
    max_retries: int = 2
    web_search: bool = True
    fallbacks: bool = True
    max_tokens: int = 16000
    # images sent to the LLM: re-encoded JPEG, long side capped (also strips EXIF/GPS metadata)
    image_max_side: int = 1568
    image_max_input_pixels: int = 60_000_000
    image_max_input_bytes: int = 25 * 1024 * 1024

    def __post_init__(self):
        if not self.model:
            object.__setattr__(self, "model", DEFAULT_MODELS.get(self.provider, ""))

    @classmethod
    def from_env(cls, overrides: Mapping[str, object] | None = None) -> "LLMConfig":
        """Read BWORTH_LLM_* settings. ``overrides`` (e.g. root-level Streamlit secrets) are used only for keys that
        are not set in the environment."""
        src = {k: str(v) for k, v in (overrides or {}).items() if k.startswith("BWORTH_LLM_")}
        src.update({k: v for k, v in os.environ.items() if k.startswith("BWORTH_LLM_")})

        def num(name, default, cast):
            try:
                return cast(src.get(name, default))
            except (TypeError, ValueError):
                return default

        provider = src.get("BWORTH_LLM_PROVIDER", "anthropic").strip().lower() or "anthropic"
        return cls(
            provider=provider,
            model=src.get("BWORTH_LLM_MODEL", "").strip(),
            effort=_effort(src.get("BWORTH_LLM_EFFORT"), "high"),
            chat_effort=_effort(src.get("BWORTH_LLM_CHAT_EFFORT"), "medium"),
            timeout_s=num("BWORTH_LLM_TIMEOUT_S", 120.0, float),
            max_retries=num("BWORTH_LLM_MAX_RETRIES", 2, int),
            web_search=_flag(src.get("BWORTH_LLM_WEB_SEARCH"), True),
            fallbacks=_flag(src.get("BWORTH_LLM_FALLBACKS"), True),
        )
