"""Provider registry, factory and the Anthropic (Claude) implementation.

The rest of the backend talks only to ``LLMProvider`` (``base.py``) with provider-neutral ``ImagePart`` / ``TextPart``
inputs. Providers: ``anthropic`` (below) and ``openai`` (``openai_provider.py``), selected by BWORTH_LLM_PROVIDER.
There is no automatic fallback between providers. Nothing here logs prompts, images or credentials.
"""

from __future__ import annotations

import base64
from typing import Any, Sequence

from pydantic import BaseModel, ValidationError

from backend.llm.base import (  # noqa: F401  (re-exported: the rest of the app imports these from here)
    ChatTurn, LLMAuthError, LLMConnectionError, LLMError, LLMNotConfiguredError, LLMProvider, LLMRateLimitError,
    LLMRefusalError, LLMResponseError, LLMTimeoutError, Part, ResearchResult, T, WebSource, log, log_failure,
)
from backend.llm.config import LLMConfig
from backend.llm.images import ImagePart
from backend.llm.openai_provider import OpenAIProvider


# --------------------------------------------------------------------------- Anthropic
FALLBACK_MODELS = {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}
FALLBACK_BETA = "server-side-fallback-2026-07-01"
WEB_SEARCH_TOOL = "web_search_20260318"


class AnthropicProvider:
    name = "anthropic"
    label = "Anthropic's Claude API"
    credential_env = "ANTHROPIC_API_KEY"

    def __init__(self, config: LLMConfig, api_key: str | None = None, client: Any = None):
        import anthropic

        self._anthropic = anthropic
        self.config = config
        self.model = config.model
        if client is not None:
            self._client = client
        else:
            try:
                # api_key=None lets the SDK resolve ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN / an `ant` profile.
                self._client = anthropic.Anthropic(api_key=api_key, timeout=config.timeout_s,
                                                   max_retries=config.max_retries)
            except anthropic.CredentialsError as exc:
                raise LLMNotConfiguredError(self.NOT_CONFIGURED) from exc
            # With no key, token or profile the SDK still constructs a client and only fails (TypeError) when a
            # request is made, so check that some credential source was actually resolved.
            if not (getattr(self._client, "api_key", None) or getattr(self._client, "auth_token", None)
                    or getattr(self._client, "credentials", None)):
                raise LLMNotConfiguredError(self.NOT_CONFIGURED)

    NOT_CONFIGURED = ("No Anthropic credentials found. Run `ant auth login`, or set ANTHROPIC_API_KEY in the "
                      "environment or in .streamlit/secrets.toml, then restart the app.")

    # ---- helpers
    def _base(self, effort: str | None) -> dict:
        kw: dict = {"model": self.model, "max_tokens": self.config.max_tokens}
        e = effort or self.config.effort
        if e != "default":                   # "default" = omit the parameter and use the model's own default
            kw["output_config"] = {"effort": e}
        if self.config.fallbacks and self.model in FALLBACK_MODELS:
            kw["betas"] = [FALLBACK_BETA]
            kw["fallbacks"] = "default"      # re-run on a fallback model if a safety classifier declines
        return kw

    @staticmethod
    def _blocks(parts: Sequence[Part]) -> list[dict]:
        out = []
        for p in parts:
            if isinstance(p, ImagePart):
                out.append({"type": "image", "source": {"type": "base64", "media_type": p.media_type,
                                                        "data": base64.standard_b64encode(p.data).decode("ascii")}})
            else:
                out.append({"type": "text", "text": p.text})
        return out

    def _call(self, fn, **kw):
        a = self._anthropic
        try:
            return fn(**kw)
        except (a.AuthenticationError, a.PermissionDeniedError) as exc:
            self._log(exc)
            raise LLMAuthError("The AI service rejected the credentials (authentication or permission error). "
                               "Check the API key or run `ant auth login` again.") from exc
        except a.RateLimitError as exc:
            self._log(exc)
            raise LLMRateLimitError("The AI service is rate-limiting requests. Wait a moment and try again.") from exc
        except a.APITimeoutError as exc:
            self._log(exc)
            raise LLMTimeoutError(f"The AI service did not respond within {self.config.timeout_s:.0f} s.") from exc
        except a.APIConnectionError as exc:
            self._log(exc)
            raise LLMConnectionError("Could not reach the AI service. Check the network connection.") from exc
        except a.BadRequestError as exc:
            self._log(exc)
            raise LLMResponseError(f"The AI service rejected the request: {exc.message}") from exc
        except a.APIStatusError as exc:
            self._log(exc)
            raise LLMError(f"The AI service returned an error (HTTP {exc.status_code}). Try again later.") from exc
        except ValidationError as exc:
            log.warning("LLM structured output failed validation: %d errors", exc.error_count())
            raise LLMResponseError("The AI response did not match the expected structure.") from exc

    @staticmethod
    def _log(exc) -> None:
        log_failure(exc)

    @staticmethod
    def _check_stop(resp) -> None:
        if resp.stop_reason == "refusal":
            raise LLMRefusalError("The AI model declined to answer this request.")
        if resp.stop_reason == "max_tokens":
            raise LLMResponseError("The AI response was cut off before it finished.")

    @staticmethod
    def _text(resp) -> str:
        return "".join(b.text for b in resp.content if getattr(b, "type", None) == "text").strip()

    # ---- interface
    def structured(self, *, system: str, parts: Sequence[Part], schema: type[T], effort: str | None = None) -> T:
        resp = self._call(self._client.beta.messages.parse, **self._base(effort), system=system,
                          messages=[{"role": "user", "content": self._blocks(parts)}], output_format=schema)
        self._check_stop(resp)
        parsed = getattr(resp, "parsed_output", None)
        if parsed is None:
            raise LLMResponseError("The AI response was empty or not valid JSON for the expected structure.")
        try:      # re-validate: never display anything that does not match the schema
            return schema.model_validate(parsed.model_dump() if isinstance(parsed, BaseModel) else parsed)
        except ValidationError as exc:
            raise LLMResponseError("The AI response did not match the expected structure.") from exc

    def chat(self, *, system: str, turns: Sequence[ChatTurn], effort: str | None = None) -> str:
        messages = [{"role": t.role, "content": self._blocks(t.parts)} for t in turns]
        resp = self._call(self._client.beta.messages.create, **self._base(effort or self.config.chat_effort),
                          system=system, messages=messages,
                          cache_control={"type": "ephemeral"})      # caches the image + context prefix across turns
        self._check_stop(resp)
        text = self._text(resp)
        if not text:
            raise LLMResponseError("The AI returned an empty answer.")
        return text

    def web_research(self, *, system: str, prompt: str, max_searches: int = 5,
                     effort: str | None = None) -> ResearchResult:
        messages: list[dict] = [{"role": "user", "content": prompt}]
        tools = [{"type": WEB_SEARCH_TOOL, "name": "web_search", "max_uses": max_searches}]
        result = ResearchResult(text="")
        texts: list[str] = []
        for _ in range(4):                                    # resume server-side loop on pause_turn
            resp = self._call(self._client.beta.messages.create, **self._base(effort), system=system,
                              messages=messages, tools=tools)
            for block in resp.content:
                btype = getattr(block, "type", None)
                if btype == "web_search_tool_result":
                    content = block.content
                    if isinstance(content, list):
                        for r in content:
                            result.sources.append(WebSource(url=r.url, title=getattr(r, "title", "") or "",
                                                            page_age=getattr(r, "page_age", None)))
                    else:                                     # error object, not a list
                        result.errors.append(str(getattr(content, "error_code", "web_search_error")))
                elif btype == "text":
                    texts.append(block.text)
                    for c in getattr(block, "citations", None) or []:
                        url = getattr(c, "url", None)
                        if url:
                            result.cited_urls.append(url)
            if resp.stop_reason != "pause_turn":
                break
            messages.append({"role": "assistant", "content": resp.content})
        if resp.stop_reason == "refusal":
            raise LLMRefusalError("The AI model declined the market-research request.")
        result.text = "\n".join(t for t in texts if t).strip()
        return result


# --------------------------------------------------------------------------- factory
PROVIDERS: dict[str, Any] = {"anthropic": AnthropicProvider, "openai": OpenAIProvider}


def credential_env_var(provider: str) -> str | None:
    """Name of the secret/env variable holding the selected provider's API key (never its value)."""
    return getattr(PROVIDERS.get(provider), "credential_env", None)


def provider_label(provider: str) -> str:
    return getattr(PROVIDERS.get(provider), "label", provider)


def create_provider(config: LLMConfig | None = None, api_key: str | None = None) -> LLMProvider:
    """Create exactly the configured provider. Unknown names or missing credentials raise LLMNotConfiguredError;
    there is no fallback to a different provider."""
    cfg = config or LLMConfig.from_env()
    cls = PROVIDERS.get(cfg.provider)
    if cls is None:
        raise LLMNotConfiguredError(f"Unknown LLM provider {cfg.provider!r}. Supported: {', '.join(PROVIDERS)}.")
    return cls(cfg, api_key=api_key or None)
