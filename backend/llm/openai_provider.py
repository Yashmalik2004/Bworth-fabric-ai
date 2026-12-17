"""OpenAI implementation of ``LLMProvider`` using the official ``openai`` SDK and the Responses API.

Provider-specific mapping (nothing Anthropic-specific is reused):
  * images      -> ``input_image`` content with a base64 data URL (already downscaled, EXIF-free JPEG)
  * structured  -> ``client.responses.parse(text_format=<Pydantic model>)`` (strict JSON-schema structured outputs),
                   then re-validated against the same Pydantic schema
  * effort      -> ``reasoning={"effort": ...}``; omitted when the configured effort is ``default``
  * chat        -> ``client.responses.create`` with the whole conversation sent each turn (stateless; OpenAI's
                   automatic prompt caching applies to the repeated image + context prefix; ``prompt_cache_key`` is a
                   hash so no content is used as a key)
  * web search  -> the Responses API ``web_search`` tool, with ``include=["web_search_call.action.sources"]`` so every
                   consulted URL is returned; answer citations come from ``url_citation`` annotations
  * privacy     -> ``store=False`` on every request (responses are not kept for later retrieval)

Credentials: ``OPENAI_API_KEY`` (environment, or passed in from ``.streamlit/secrets.toml``). Never logged.
"""

from __future__ import annotations

import base64
import hashlib
from typing import Any, Sequence

from pydantic import BaseModel, ValidationError

from backend.llm.base import (
    ChatTurn, LLMAuthError, LLMConnectionError, LLMError, LLMNotConfiguredError, LLMRateLimitError, LLMRefusalError,
    LLMResponseError, LLMTimeoutError, Part, ResearchResult, T, WebSource, log, log_failure,
)
from backend.llm.config import LLMConfig
from backend.llm.images import ImagePart

# OpenAI's reasoning guide recommends reserving at least 25,000 tokens for reasoning + output; max_output_tokens
# covers both, and only tokens actually generated are billed.
MIN_OUTPUT_TOKENS = 25_000
WEB_SEARCH_INCLUDE = "web_search_call.action.sources"


class OpenAIProvider:
    name = "openai"
    label = "the OpenAI API"
    credential_env = "OPENAI_API_KEY"
    NOT_CONFIGURED = ("No OpenAI API key found. Set OPENAI_API_KEY in .streamlit/secrets.toml or in the environment, "
                      "then restart the app.")

    def __init__(self, config: LLMConfig, api_key: str | None = None, client: Any = None):
        try:
            import openai
        except ImportError as exc:
            raise LLMNotConfiguredError("The `openai` package is not installed. Run "
                                        "`pip install -r requirements.txt`.") from exc
        self._sdk = openai
        self.config = config
        self.model = config.model
        if client is not None:
            self._client = client
            return
        try:
            # api_key=None lets the SDK read OPENAI_API_KEY; it raises immediately if no credential is available.
            self._client = openai.OpenAI(api_key=api_key or None, timeout=config.timeout_s,
                                         max_retries=config.max_retries)
        except openai.OpenAIError as exc:
            raise LLMNotConfiguredError(self.NOT_CONFIGURED) from exc

    # ---- helpers
    def _base(self, effort: str | None) -> dict:
        kw: dict = {"model": self.model, "max_output_tokens": max(self.config.max_tokens, MIN_OUTPUT_TOKENS),
                    "store": False}
        e = effort or self.config.effort
        if e != "default":
            kw["reasoning"] = {"effort": e}
        return kw

    @staticmethod
    def _content(parts: Sequence[Part]) -> list[dict]:
        out = []
        for p in parts:
            if isinstance(p, ImagePart):
                b64 = base64.standard_b64encode(p.data).decode("ascii")
                out.append({"type": "input_image", "image_url": f"data:{p.media_type};base64,{b64}", "detail": "high"})
            else:
                out.append({"type": "input_text", "text": p.text})
        return out

    @classmethod
    def _messages(cls, turns: Sequence[ChatTurn]) -> list[dict]:
        msgs = []
        for t in turns:
            if t.role == "assistant":     # assistant history is text only; sent as plain string content
                msgs.append({"role": "assistant",
                             "content": "\n".join(p.text for p in t.parts if not isinstance(p, ImagePart))})
            else:
                msgs.append({"role": "user", "content": cls._content(t.parts)})
        return msgs

    def _call(self, fn, **kw):
        o = self._sdk
        try:
            return fn(**kw)
        except (o.AuthenticationError, o.PermissionDeniedError) as exc:
            log_failure(exc)
            raise LLMAuthError("The AI service rejected the credentials (authentication or permission error). "
                               "Check OPENAI_API_KEY.") from exc
        except o.RateLimitError as exc:
            log_failure(exc)
            if getattr(exc, "code", None) == "insufficient_quota":
                raise LLMError("The OpenAI account has no available quota (insufficient_quota). Check billing and "
                               "credits for this API key's project.") from exc
            raise LLMRateLimitError("The AI service is rate-limiting requests. Wait a moment and try again.") from exc
        except o.APITimeoutError as exc:
            log_failure(exc)
            raise LLMTimeoutError(f"The AI service did not respond within {self.config.timeout_s:.0f} s.") from exc
        except o.APIConnectionError as exc:
            log_failure(exc)
            raise LLMConnectionError("Could not reach the AI service. Check the network connection.") from exc
        except o.NotFoundError as exc:
            log_failure(exc)
            raise LLMError(f"The model {self.model!r} was not found or is not available to this API key. "
                           "Set BWORTH_LLM_MODEL to a model your project can use.") from exc
        except o.BadRequestError as exc:
            log_failure(exc)
            raise LLMResponseError(f"The AI service rejected the request: {exc.message}") from exc
        except o.APIStatusError as exc:
            log_failure(exc)
            raise LLMError(f"The AI service returned an error (HTTP {exc.status_code}). Try again later.") from exc
        except o.ContentFilterFinishReasonError as exc:
            raise LLMRefusalError("The AI model declined to answer this request.") from exc
        except o.LengthFinishReasonError as exc:
            raise LLMResponseError("The AI response was cut off before it finished.") from exc
        except ValidationError as exc:
            log.warning("LLM structured output failed validation: %d errors", exc.error_count())
            raise LLMResponseError("The AI response did not match the expected structure.") from exc

    @staticmethod
    def _check(resp) -> None:
        status = getattr(resp, "status", None)
        if status == "incomplete":
            reason = getattr(getattr(resp, "incomplete_details", None), "reason", None)
            if reason == "content_filter":
                raise LLMRefusalError("The AI model declined to answer this request.")
            raise LLMResponseError(f"The AI response was cut off before it finished ({reason or 'incomplete'}).")
        if status == "failed":
            code = getattr(getattr(resp, "error", None), "code", None)
            raise LLMResponseError(f"The AI request failed ({code or 'unknown error'}).")
        for item in getattr(resp, "output", None) or []:
            if getattr(item, "type", None) == "message":
                for c in getattr(item, "content", None) or []:
                    if getattr(c, "type", None) == "refusal":
                        raise LLMRefusalError("The AI model declined to answer this request.")

    @staticmethod
    def _text(resp) -> str:
        parts = []
        for item in getattr(resp, "output", None) or []:
            if getattr(item, "type", None) == "message":
                parts += [c.text for c in item.content if getattr(c, "type", None) == "output_text"]
        return "".join(parts).strip()

    # ---- interface
    def structured(self, *, system: str, parts: Sequence[Part], schema: type[T], effort: str | None = None) -> T:
        resp = self._call(self._client.responses.parse, **self._base(effort), instructions=system,
                          input=[{"role": "user", "content": self._content(parts)}], text_format=schema)
        self._check(resp)
        parsed = getattr(resp, "output_parsed", None)
        if parsed is None:
            raise LLMResponseError("The AI response was empty or not valid JSON for the expected structure.")
        try:      # re-validate: never display anything that does not match the schema
            return schema.model_validate(parsed.model_dump() if isinstance(parsed, BaseModel) else parsed)
        except ValidationError as exc:
            raise LLMResponseError("The AI response did not match the expected structure.") from exc

    def chat(self, *, system: str, turns: Sequence[ChatTurn], effort: str | None = None) -> str:
        messages = self._messages(turns)
        first = turns[0].parts if turns else []
        digest = hashlib.sha256((system + "".join(p.text for p in first if not isinstance(p, ImagePart)))
                                .encode("utf-8")).hexdigest()[:24]
        resp = self._call(self._client.responses.create, **self._base(effort or self.config.chat_effort),
                          instructions=system, input=messages, prompt_cache_key=f"bworth-chat-{digest}")
        self._check(resp)
        text = self._text(resp)
        if not text:
            raise LLMResponseError("The AI returned an empty answer.")
        return text

    def web_research(self, *, system: str, prompt: str, max_searches: int = 5,
                     effort: str | None = None) -> ResearchResult:
        resp = self._call(self._client.responses.create, **self._base(effort), instructions=system,
                          input=[{"role": "user", "content": [{"type": "input_text", "text": prompt}]}],
                          tools=[{"type": "web_search"}], include=[WEB_SEARCH_INCLUDE], max_tool_calls=max_searches)
        self._check(resp)
        result = ResearchResult(text="")
        seen: dict[str, WebSource] = {}

        def add(url: str | None, title: str = "") -> None:
            if not url:
                return
            src = seen.get(url)
            if src is None:
                seen[url] = src = WebSource(url=url, title=title or "")
                result.sources.append(src)
            elif title and not src.title:
                src.title = title

        texts: list[str] = []
        for item in getattr(resp, "output", None) or []:
            itype = getattr(item, "type", None)
            if itype == "web_search_call":
                if getattr(item, "status", None) == "failed":
                    result.errors.append("web_search_failed")
                action = getattr(item, "action", None)
                atype = getattr(action, "type", None)
                if atype == "search":
                    for s in getattr(action, "sources", None) or []:
                        add(getattr(s, "url", None))
                elif atype in ("open_page", "find_in_page"):
                    add(getattr(action, "url", None))
                for r in getattr(item, "results", None) or []:
                    if getattr(r, "type", None) == "text_result":
                        add(getattr(r, "url", None), getattr(r, "title", "") or "")
            elif itype == "message":
                for c in getattr(item, "content", None) or []:
                    if getattr(c, "type", None) != "output_text":
                        continue
                    texts.append(c.text)
                    for a in getattr(c, "annotations", None) or []:
                        if getattr(a, "type", None) == "url_citation" and getattr(a, "url", None):
                            result.cited_urls.append(a.url)
                            add(a.url, getattr(a, "title", "") or "")
        result.text = "\n".join(t for t in texts if t).strip()
        return result
