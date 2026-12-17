"""OpenAI provider. The real ``openai`` SDK runs against a mocked HTTP transport, so request serialisation and
response parsing are exercised without network access; no API credits are used."""

from __future__ import annotations

import base64
import io
import json
import logging

import pytest
from PIL import Image

pytest.importorskip("openai")
import httpx2  # noqa: E402  (installed with openai)
import openai  # noqa: E402

from backend.llm import client as llm_client  # noqa: E402
from backend.llm.client import (  # noqa: E402
    AnthropicProvider, LLMAuthError, LLMError, LLMNotConfiguredError, LLMRateLimitError, LLMRefusalError,
    LLMResponseError, LLMTimeoutError, create_provider, credential_env_var, provider_label,
)
from backend.llm.comparison import compare_fabrics  # noqa: E402
from backend.llm.config import DEFAULT_MODELS, LLMConfig  # noqa: E402
from backend.llm.fabric_analyzer import identify_fabric  # noqa: E402
from backend.llm.fabric_chat import ask  # noqa: E402
from backend.llm.market import market_research  # noqa: E402
from backend.llm.openai_provider import WEB_SEARCH_INCLUDE, OpenAIProvider  # noqa: E402
from backend.llm.prompts import IDENTIFY_SYSTEM  # noqa: E402
from backend.llm.report_generator import generate_report  # noqa: E402
from backend.llm.schemas import FabricIdentification, FabricReport, MarketExtraction  # noqa: E402
from tests.test_llm import _record, comparable, comparison, ident, report  # noqa: E402

SECRET = "sk-proj-TEST-SECRET-should-never-appear"
URL = "https://api.openai.com/v1/responses"


# --------------------------------------------------------------------------- response builders
def message(text, annotations=()):
    return {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": list(annotations)}]}


def response(output, status="completed", incomplete=None):
    body = {"id": "resp_1", "object": "response", "created_at": 1, "status": status, "model": "gpt-6.3-astra",
            "output": output, "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
            "usage": {"input_tokens": 100, "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                      "output_tokens": 50, "output_tokens_details": {"reasoning_tokens": 20}, "total_tokens": 150}}
    if incomplete:
        body["incomplete_details"] = {"reason": incomplete}
    return body


def json_message(model):
    return response([message(model.model_dump_json())])


class Transport:
    """Queue of canned replies (dict body, (status, body, headers) tuple, or an exception class to raise)."""

    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []

    def __call__(self, request):
        self.requests.append({"url": str(request.url), "headers": dict(request.headers),
                              "body": json.loads(request.content)})
        r = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(r, type) and issubclass(r, Exception):
            raise r("simulated", request=request)
        if isinstance(r, tuple):
            status, body, headers = r
            return httpx2.Response(status, json=body, headers=headers)
        return httpx2.Response(200, json=r)

    @property
    def body(self):
        return self.requests[-1]["body"]


def provider(transport, **cfg):
    config = LLMConfig(provider="openai", max_retries=cfg.pop("max_retries", 0), **cfg)
    sdk = openai.OpenAI(api_key=SECRET, max_retries=config.max_retries, timeout=config.timeout_s,
                        http_client=httpx2.Client(transport=httpx2.MockTransport(transport)))
    return OpenAIProvider(config, client=sdk)


@pytest.fixture
def no_openai_env(monkeypatch):
    for k in ("OPENAI_API_KEY", "OPENAI_ADMIN_KEY", "OPENAI_BASE_URL", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID"):
        monkeypatch.delenv(k, raising=False)
    for k in [k for k in __import__("os").environ if k.startswith("BWORTH_LLM_")]:
        monkeypatch.delenv(k, raising=False)


# --------------------------------------------------------------------------- configuration and selection
def test_provider_selection_and_default_models(no_openai_env, monkeypatch):
    assert LLMConfig().provider == "anthropic" and LLMConfig().model == "claude-opus-5-5"     # unchanged default
    assert LLMConfig(provider="openai").model == DEFAULT_MODELS["openai"]
    monkeypatch.setenv("BWORTH_LLM_PROVIDER", "OpenAI")
    cfg = LLMConfig.from_env()
    assert (cfg.provider, cfg.model) == ("openai", DEFAULT_MODELS["openai"])
    monkeypatch.setenv("BWORTH_LLM_MODEL", "my-model")
    assert LLMConfig.from_env().model == "my-model"
    assert credential_env_var("openai") == "OPENAI_API_KEY" and credential_env_var("anthropic") == "ANTHROPIC_API_KEY"
    assert credential_env_var("nope") is None and provider_label("openai") == "the OpenAI API"
    assert isinstance(create_provider(cfg, api_key=SECRET), OpenAIProvider)


def test_secrets_settings_apply_only_where_env_is_unset(no_openai_env, monkeypatch):
    secrets = {"BWORTH_LLM_PROVIDER": "openai", "BWORTH_LLM_MODEL": "from-secrets", "OPENAI_API_KEY": SECRET}
    cfg = LLMConfig.from_env(secrets)
    assert (cfg.provider, cfg.model) == ("openai", "from-secrets") and SECRET not in repr(cfg)
    monkeypatch.setenv("BWORTH_LLM_MODEL", "from-env")
    assert LLMConfig.from_env(secrets).model == "from-env"


def test_missing_openai_key_is_a_configuration_error_without_fallback(no_openai_env, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-present")             # must not be used as a fallback
    monkeypatch.setattr(AnthropicProvider, "__init__", lambda *a, **k: pytest.fail("fell back to Anthropic"))
    monkeypatch.setenv("BWORTH_LLM_PROVIDER", "openai")
    with pytest.raises(LLMNotConfiguredError, match="OPENAI_API_KEY"):
        create_provider()
    with pytest.raises(LLMNotConfiguredError, match="Unknown LLM provider"):
        create_provider(LLMConfig(provider="gpt"))


def test_valid_key_creates_client_without_network(no_openai_env):
    p = create_provider(LLMConfig(provider="openai", timeout_s=33, max_retries=4), api_key=SECRET)
    assert p.model == DEFAULT_MODELS["openai"] and p._client.timeout == 33 and p._client.max_retries == 4
    assert SECRET not in repr(p.config)


# --------------------------------------------------------------------------- features through the real SDK
def test_identification_sends_image_and_strict_schema():
    t = Transport(json_message(ident()))
    p = provider(t)
    img = _record().image
    out = identify_fabric(p, img)
    assert out == ident()
    req = t.requests[0]
    assert req["url"] == URL and req["headers"]["authorization"] == f"Bearer {SECRET}"
    b = req["body"]
    assert b["model"] == DEFAULT_MODELS["openai"] and b["instructions"] == IDENTIFY_SYSTEM and b["store"] is False
    assert b["reasoning"] == {"effort": "high"} and b["max_output_tokens"] >= 25000
    assert b["text"]["format"]["type"] == "json_schema" and b["text"]["format"]["strict"] is True
    content = b["input"][0]["content"]
    image = next(c for c in content if c["type"] == "input_image")
    assert image["detail"] == "high" and image["image_url"].startswith("data:image/jpeg;base64,")
    raw = base64.b64decode(image["image_url"].split(",", 1)[1])
    assert raw == img.data and Image.open(io.BytesIO(raw)).size == Image.open(io.BytesIO(img.data)).size
    assert "high_cotton" not in json.dumps(b)                                # identification is image-only
    assert not any(k in b for k in ("output_config", "betas", "fallbacks", "thinking", "cache_control"))


def test_report_receives_exact_model_results():
    t = Transport(json_message(report()))
    rec = _record(identification=ident())
    assert generate_report(provider(t), rec) == report()
    text = " ".join(c.get("text", "") for c in t.body["input"][0]["content"])
    assert '"predicted": "high_cotton"' in text and "154.7" in text and '"status": "unavailable"' in text
    assert rec.model_results["gsm"]["estimated_gsm_g_per_m2"] == 154.7                 # unchanged


def test_chat_history_and_follow_up():
    t = Transport(response([message("First answer.")]), response([message("Second answer.")]))
    p, rec, history = provider(t), _record(identification=ident()), []
    assert ask(p, rec, history, "Is it good for T-shirts?") == "First answer."
    assert ask(p, rec, history, "And for summer?") == "Second answer."
    assert [m["role"] for m in history] == ["user", "assistant", "user", "assistant"]
    b = t.body
    roles = [m["role"] for m in b["input"]]
    assert roles[0] == "user" and roles[-1] == "user" and roles.count("assistant") >= 2
    assert any(m["role"] == "assistant" and m["content"] == "First answer." for m in b["input"])
    assert b["input"][0]["content"][0]["type"] == "input_image"                     # image stays in context
    assert b["reasoning"] == {"effort": "medium"} and b["prompt_cache_key"].startswith("bworth-chat-")
    assert t.requests[0]["body"]["prompt_cache_key"] == b["prompt_cache_key"]       # same fabric, same key


def test_comparison_sends_both_images():
    t = Transport(json_message(comparison()))
    a, b = _record("Fabric 1", identification=ident()), _record("Fabric 2", identification=ident("denim"))
    assert compare_fabrics(provider(t), a, b) == comparison()
    assert sum(c["type"] == "input_image" for c in t.body["input"][0]["content"]) == 2


def test_market_research_uses_web_search_sources_and_rejects_invented_urls():
    urls = [f"https://shop.example/{i}" for i in range(3)]
    search = response([
        {"type": "web_search_call", "id": "ws_1", "status": "completed",
         "action": {"type": "search", "query": "jersey fabric price", "sources": [{"type": "url", "url": u} for u in urls[:2]]}},
        message("Listings found.", [{"type": "url_citation", "start_index": 0, "end_index": 8, "url": urls[2],
                                     "title": "Shop 2"}]),
    ])
    extraction = MarketExtraction(comparables=[comparable(u, p) for u, p in zip(urls, [3.0, 4.0, 5.0])]
                                  + [comparable("https://invented.example/x", 9.0)], reasoning="r", limitations=[])
    t = Transport(search, json_message(extraction))
    m = market_research(provider(t), _record(identification=ident()))
    first = t.requests[0]["body"]
    assert first["tools"] == [{"type": "web_search"}] and first["include"] == [WEB_SEARCH_INCLUDE]
    assert first["max_tool_calls"] == 5 and "input_image" not in json.dumps(first)
    assert m.status == "indicative_range" and len(m.comparables) == 3 and m.rejected == 1
    assert m.price_range.low == 3.0 and m.price_range.high == 5.0 and m.sources_returned == 3


def test_market_research_without_sources_returns_no_results():
    t = Transport(response([message("Nothing found.")]))
    m = market_research(provider(t), _record(identification=ident()))
    assert m.status == "no_results" and m.price_range is None and len(t.requests) == 1


def test_effort_default_omits_reasoning_parameter():
    t = Transport(json_message(ident()))
    identify_fabric(provider(t, effort="default"), _record().image)
    assert "reasoning" not in t.body


# --------------------------------------------------------------------------- invalid responses
@pytest.mark.parametrize("body,expected", [
    (response([message("not json")]), LLMResponseError),
    (response([message('{"is_fabric_image": true}')]), LLMResponseError),
    (response([{"type": "message", "id": "m", "role": "assistant", "status": "completed",
                "content": [{"type": "refusal", "refusal": "I can't help with that."}]}]), LLMRefusalError),
    (response([message('{"is_fab')], status="incomplete", incomplete="max_output_tokens"), LLMResponseError),
    (response([], status="incomplete", incomplete="content_filter"), LLMRefusalError),
    (response([]), LLMResponseError),
])
def test_invalid_structured_responses(body, expected):
    with pytest.raises(expected):
        provider(Transport(body)).structured(system="s", parts=[], schema=FabricIdentification)


def test_empty_chat_answer_is_an_error():
    rec, history = _record(identification=ident()), []
    with pytest.raises(LLMResponseError):
        ask(provider(Transport(response([message("   ")]))), rec, history, "Hello?")
    assert history == []


# --------------------------------------------------------------------------- API errors, timeouts, retries
def _err(status, code=None):
    return (status, {"error": {"message": "simulated", "type": "x", "code": code, "param": None}}, {})


@pytest.mark.parametrize("reply,expected,match", [
    (_err(401), LLMAuthError, "OPENAI_API_KEY"),
    (_err(403), LLMAuthError, "OPENAI_API_KEY"),
    (_err(429, "rate_limit_exceeded"), LLMRateLimitError, "rate-limiting"),
    (_err(429, "insufficient_quota"), LLMError, "insufficient_quota"),
    (_err(404, "model_not_found"), LLMError, "BWORTH_LLM_MODEL"),
    (_err(400, "invalid_value"), LLMResponseError, "rejected the request"),
    (_err(500), LLMError, "HTTP 500"),
    (httpx2.ReadTimeout, LLMTimeoutError, "did not respond"),
    (httpx2.ConnectError, LLMError, "Could not reach"),
])
def test_api_errors_are_mapped_without_leaking_the_key(reply, expected, match, caplog):
    caplog.set_level(logging.DEBUG)
    with pytest.raises(expected, match=match) as ei:
        provider(Transport(reply)).structured(system="s", parts=[], schema=FabricIdentification)
    assert SECRET not in str(ei.value) and SECRET not in caplog.text


def test_rate_limit_is_retried_then_succeeds():
    t = Transport((429, {"error": {"message": "slow down", "type": "x", "code": None, "param": None}},
                   {"retry-after-ms": "1"}), json_message(ident()))
    assert provider(t, max_retries=2).structured(system="s", parts=[], schema=FabricIdentification) == ident()
    assert len(t.requests) == 2


def test_retries_are_bounded():
    t = Transport((500, {"error": {"message": "x", "type": "x", "code": None, "param": None}}, {"retry-after-ms": "1"}))
    with pytest.raises(LLMError, match="HTTP 500"):
        provider(t, max_retries=2).structured(system="s", parts=[], schema=FabricIdentification)
    assert len(t.requests) == 3                                                  # 1 try + 2 retries


# --------------------------------------------------------------------------- app
def test_app_with_openai_selected_and_no_key(no_openai_env, monkeypatch):
    from configs.config import DEFAULT_CHECKPOINT, GSM_CHECKPOINT, PROJECT_ROOT

    if not (DEFAULT_CHECKPOINT.is_file() and GSM_CHECKPOINT.is_file()):
        pytest.skip("composition or GSM checkpoint missing")
    secrets = PROJECT_ROOT / ".streamlit" / "secrets.toml"
    if secrets.is_file() and "OPENAI_API_KEY" in secrets.read_text(encoding="utf-8"):
        pytest.skip("a real OpenAI key is configured in .streamlit/secrets.toml")
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("BWORTH_LLM_PROVIDER", "openai")
    monkeypatch.setenv("BWORTH_LLM_MODEL", "gpt-test-no-key")                       # fresh provider cache entry
    at = AppTest.from_file(str(PROJECT_ROOT / "app" / "streamlit_app.py"), default_timeout=300).run()
    assert not at.exception, at.exception
    assert "the OpenAI API" in " ".join(m.value for m in at.sidebar.markdown)
    if not at.selectbox:
        pytest.skip("held-out samples not available")
    at.selectbox[0].set_value(0).run()
    at.button[0].click().run()
    assert not at.exception, at.exception
    assert any("No OpenAI API key found" in i.value for i in at.info)
    assert len(at.dataframe[0].value) == 13                                         # ML results unaffected
    assert next(b for b in at.button if b.label == "Generate AI fabric report").disabled
