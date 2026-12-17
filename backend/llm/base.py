"""Provider-neutral LLM interface shared by every provider: errors, input/output types and the Protocol.

Providers (``client.AnthropicProvider``, ``openai_provider.OpenAIProvider``) translate these neutral types into their
own SDK's request format. Nothing here logs prompts, images or credentials.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Protocol, Sequence, TypeVar, Union

from pydantic import BaseModel

from backend.llm.images import ImagePart, TextPart

log = logging.getLogger("bworth.llm")

T = TypeVar("T", bound=BaseModel)
Part = Union[ImagePart, TextPart]


# --------------------------------------------------------------------------- errors
class LLMError(RuntimeError):
    """Base class; ``str(exc)`` is safe to show to users (no secrets, no prompt content)."""


class LLMNotConfiguredError(LLMError):
    pass


class LLMAuthError(LLMError):
    pass


class LLMRateLimitError(LLMError):
    pass


class LLMTimeoutError(LLMError):
    pass


class LLMConnectionError(LLMError):
    pass


class LLMRefusalError(LLMError):
    pass


class LLMResponseError(LLMError):
    """The response was truncated, empty or did not match the expected schema."""


def log_failure(exc: BaseException) -> None:
    """Log an SDK failure by type, HTTP status and request id only (never the message body or credentials)."""
    log.warning("LLM call failed: %s status=%s request_id=%s", type(exc).__name__,
                getattr(exc, "status_code", None), getattr(exc, "request_id", None))


# --------------------------------------------------------------------------- interface
@dataclass
class ChatTurn:
    role: str                          # "user" | "assistant"
    parts: list[Part]


@dataclass
class WebSource:
    url: str
    title: str = ""
    page_age: str | None = None


@dataclass
class ResearchResult:
    text: str
    sources: list[WebSource] = field(default_factory=list)       # every search result returned to the model
    cited_urls: list[str] = field(default_factory=list)          # URLs the answer text cites
    errors: list[str] = field(default_factory=list)


class LLMProvider(Protocol):
    name: str
    model: str

    def structured(self, *, system: str, parts: Sequence[Part], schema: type[T], effort: str | None = None) -> T: ...

    def chat(self, *, system: str, turns: Sequence[ChatTurn], effort: str | None = None) -> str: ...

    def web_research(self, *, system: str, prompt: str, max_searches: int = 5,
                     effort: str | None = None) -> ResearchResult: ...
