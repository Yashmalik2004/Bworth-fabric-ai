"""LLM fabric-intelligence layer. Every external API call is mocked; no credits are used."""

from __future__ import annotations

import io
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PIL import Image

from backend.llm import client as llm_client
from backend.llm.client import (
    AnthropicProvider, ChatTurn, LLMAuthError, LLMConnectionError, LLMError, LLMNotConfiguredError,
    LLMRateLimitError, LLMRefusalError, LLMResponseError, LLMTimeoutError, ResearchResult, WebSource,
    create_provider,
)
from backend.llm.comparison import compare_fabrics, comparison_table
from backend.llm.config import LLMConfig
from backend.llm.context import FabricRecord, build_model_results
from backend.llm.fabric_analyzer import identify_fabric
from backend.llm.fabric_chat import ask
from backend.llm.images import ImagePart, LLMInputError, TextPart, prepare_image
from backend.llm.knowledge_base import gsm_plausibility
from backend.llm.market import indicative_range, market_research, validate
from backend.llm.pdf_report import build_pdf
from backend.llm.report_generator import generate_report
from backend.llm.schemas import (
    ComparisonNarrative, FabricIdentification, FabricReport, MarketComparable, MarketExtraction,
)
from inference.analysis import FabricAnalysis

SECRET = "sk-ant-TEST-SECRET-should-never-appear"


# --------------------------------------------------------------------------- canned data / fake provider
def ident(category="cotton single jersey knit", defects=()):
    return FabricIdentification(
        is_fabric_image=True, predicted_category=category,
        possible_materials=[{"material": "cotton", "likelihood": "likely", "visual_evidence": "matte, soft fibres"}],
        construction="knitted", weave_or_knit="single jersey", texture_description="smooth face loops",
        colour_description="solid heather grey", visible_characteristics=["fine gauge"],
        visible_defects=list(defects), possible_applications=["T-shirts"], image_quality_notes="sharp, even light",
        limitations=["no scale reference"], observations_requiring_lab_verification=["fibre content"])


def report():
    return FabricReport.model_validate({
        "identity": {"likely_category": "jersey", "visual_description": "grey knit", "construction_and_texture": "jersey"},
        "composition": {"interpretation": "band means high cotton", "uncertainty": "uncalibrated"},
        "gsm": {"interpretation": "mid-weight", "plausibility_comment": "typical for jersey"},
        "condition": {"visible_defects": [], "condition_concerns": ["none"], "recommended_physical_inspection": ["pilling"]},
        "applications": {"garment_suitability": "good for tees", "use_cases": ["T-shirts"], "limitations": ["stretch"]},
        "overall": {"summary": "A grey cotton-like jersey.", "key_uncertainties": ["fibre"], "recommended_tests": ["ISO 1833"]},
    })


def comparison():
    return ComparisonNarrative(key_differences=["weight"], similarities=["knit"], application_comparison="both tees",
                               caveats=["visual only"])


def comparable(url, price, currency="USD", unit="per yard", ptype="retail"):
    return MarketComparable(title="Jersey", url=url, source_name="shop", price=price, currency=currency, unit=unit,
                            price_type=ptype, market_region="US", date_observed=None, match_notes="similar")


class FakeProvider:
    name = "fake"
    model = "fake-model"

    def __init__(self, config=None, api_key=None, fail=None, research=None, extraction=None):
        self.calls, self.fail = [], fail
        self.research = research
        self.extraction = extraction

    def structured(self, *, system, parts, schema, effort=None):
        self.calls.append(("structured", schema, list(parts)))
        if self.fail:
            raise self.fail
        return {FabricIdentification: ident, FabricReport: report, ComparisonNarrative: comparison,
                MarketExtraction: lambda: self.extraction}[schema]()

    def chat(self, *, system, turns, effort=None):
        self.calls.append(("chat", list(turns)))
        if self.fail:
            raise self.fail
        return f"answer {sum(c[0] == 'chat' for c in self.calls)}"

    def web_research(self, *, system, prompt, max_searches=5, effort=None):
        self.calls.append(("web", prompt))
        return self.research


def _img(size=(200, 150), color=(120, 110, 100)):
    return Image.new("RGB", size, color)


def _analysis(comp=True, gsm=True):
    c = SimpleNamespace(predicted_class="high_cotton", score=0.7134,
                        probabilities={"medium_cotton": 0.1, "high_cotton": 0.7134, "very_high_cotton": 0.1866})
    g = SimpleNamespace(gsm=154.71751, model="EfficientNet-B3 GSM regressor")
    return FabricAnalysis(_img(), c if comp else None, None if comp else "boom", g if gsm else None,
                          None if gsm else "GSM model missing")


def _record(label="Fabric 1", comp=True, gsm=True, identification=None):
    rec = FabricRecord(label, "upload", prepare_image(_img()),
                       build_model_results(_analysis(comp, gsm), {"model": "3-class", "output_type": "cotton band",
                                                                  "notes": ["uncalibrated"]}))
    rec.identification = identification
    return rec


# --------------------------------------------------------------------------- configuration / credentials
def test_config_defaults_and_env(monkeypatch):
    for k in ("BWORTH_LLM_MODEL", "BWORTH_LLM_EFFORT", "BWORTH_LLM_WEB_SEARCH", "BWORTH_LLM_PROVIDER"):
        monkeypatch.delenv(k, raising=False)
    c = LLMConfig.from_env()
    assert (c.provider, c.model, c.effort, c.chat_effort, c.web_search) == ("anthropic", "claude-opus-5-5", "high",
                                                                             "medium", True)
    monkeypatch.setenv("BWORTH_LLM_MODEL", "claude-sonnet-5-5")
    monkeypatch.setenv("BWORTH_LLM_EFFORT", "bogus")
    monkeypatch.setenv("BWORTH_LLM_WEB_SEARCH", "0")
    monkeypatch.setenv("BWORTH_LLM_TIMEOUT_S", "not-a-number")
    c = LLMConfig.from_env()
    assert c.model == "claude-sonnet-5-5" and c.effort == "high" and not c.web_search and c.timeout_s == 120.0
    assert SECRET not in repr(c)


def _no_credentials(monkeypatch, tmp_path):
    for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE", "ANTHROPIC_FEDERATION_RULE_ID",
              "ANTHROPIC_IDENTITY_TOKEN", "ANTHROPIC_IDENTITY_TOKEN_FILE"):
        monkeypatch.delenv(k, raising=False)
    for k in ("APPDATA", "HOME", "USERPROFILE", "XDG_CONFIG_HOME"):   # no `ant` profile on disk
        monkeypatch.setenv(k, str(tmp_path))


def test_missing_credentials_gives_configuration_error(monkeypatch, tmp_path):
    """Real no-credentials state: the SDK builds a client anyway, so the provider must detect it."""
    _no_credentials(monkeypatch, tmp_path)
    with pytest.raises(LLMNotConfiguredError, match="ant auth login|ANTHROPIC_API_KEY"):
        create_provider(LLMConfig())


def test_missing_named_profile_gives_configuration_error(monkeypatch, tmp_path):
    _no_credentials(monkeypatch, tmp_path)
    monkeypatch.setenv("ANTHROPIC_PROFILE", "__bworth_test_missing_profile__")
    with pytest.raises(LLMNotConfiguredError, match="ant auth login|ANTHROPIC_API_KEY"):
        create_provider(LLMConfig())


def test_explicit_key_is_accepted_without_network(monkeypatch, tmp_path):
    _no_credentials(monkeypatch, tmp_path)
    p = create_provider(LLMConfig(), api_key=SECRET)
    assert p.model == "claude-opus-5-5" and SECRET not in repr(p.__dict__.get("config"))


def test_unknown_provider():
    with pytest.raises(LLMNotConfiguredError, match="Unknown LLM provider"):
        create_provider(LLMConfig(provider="nope"))


# --------------------------------------------------------------------------- Anthropic provider (mocked client)
def _provider(**cfg):
    mock = MagicMock()
    return AnthropicProvider(LLMConfig(**cfg), client=mock), mock


def _err(cls, status):
    import anthropic
    import httpx2

    req = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    if cls in (anthropic.APITimeoutError,):
        return cls(request=req)
    if cls is anthropic.APIConnectionError:
        return cls(request=req)
    return cls(f"error {status}", response=httpx2.Response(status, request=req), body=None)


@pytest.mark.parametrize("exc_name,status,expected", [
    ("APITimeoutError", 0, LLMTimeoutError), ("APIConnectionError", 0, LLMConnectionError),
    ("AuthenticationError", 401, LLMAuthError), ("PermissionDeniedError", 403, LLMAuthError),
    ("RateLimitError", 429, LLMRateLimitError), ("BadRequestError", 400, LLMResponseError),
    ("InternalServerError", 500, LLMError),
])
def test_api_failures_are_mapped(exc_name, status, expected, caplog):
    import anthropic

    p, mock = _provider()
    mock.beta.messages.parse.side_effect = _err(getattr(anthropic, exc_name), status)
    with caplog.at_level(logging.WARNING, logger="bworth.llm"), pytest.raises(expected) as ei:
        p.structured(system="s", parts=[TextPart("x")], schema=FabricIdentification)
    assert SECRET not in str(ei.value) and SECRET not in caplog.text
    assert exc_name in caplog.text                      # error type is logged ...
    assert "data" not in caplog.text                    # ... but no request content


def test_structured_request_shape_and_validation():
    p, mock = _provider()
    mock.beta.messages.parse.return_value = SimpleNamespace(stop_reason="end_turn", parsed_output=ident(), content=[])
    img = prepare_image(_img())
    out = p.structured(system="sys", parts=[img, TextPart("hi")], schema=FabricIdentification)
    assert isinstance(out, FabricIdentification)
    kw = mock.beta.messages.parse.call_args.kwargs
    assert kw["model"] == "claude-opus-5-5" and kw["output_format"] is FabricIdentification
    assert kw["fallbacks"] == "default" and kw["betas"] == [llm_client.FALLBACK_BETA]
    assert kw["output_config"] == {"effort": "high"}
    block = kw["messages"][0]["content"][0]
    assert block["type"] == "image" and block["source"]["media_type"] == "image/jpeg"
    assert "thinking" not in kw and "temperature" not in kw


def test_no_fallbacks_for_models_without_support():
    p, mock = _provider(model="claude-haiku-5-5")
    mock.beta.messages.parse.return_value = SimpleNamespace(stop_reason="end_turn", parsed_output=ident(), content=[])
    p.structured(system="s", parts=[TextPart("x")], schema=FabricIdentification)
    assert "fallbacks" not in mock.beta.messages.parse.call_args.kwargs


@pytest.mark.parametrize("resp,err", [
    (SimpleNamespace(stop_reason="refusal", parsed_output=None, content=[]), LLMRefusalError),
    (SimpleNamespace(stop_reason="max_tokens", parsed_output=None, content=[]), LLMResponseError),
    (SimpleNamespace(stop_reason="end_turn", parsed_output=None, content=[]), LLMResponseError),
    (SimpleNamespace(stop_reason="end_turn", parsed_output={"predicted_category": "x"}, content=[]), LLMResponseError),
])
def test_invalid_structured_responses_are_rejected(resp, err):
    p, mock = _provider()
    mock.beta.messages.parse.return_value = resp
    with pytest.raises(err):
        p.structured(system="s", parts=[TextPart("x")], schema=FabricIdentification)


def test_chat_request_uses_cache_and_returns_text():
    p, mock = _provider()
    mock.beta.messages.create.return_value = SimpleNamespace(
        stop_reason="end_turn", content=[SimpleNamespace(type="thinking", thinking=""),
                                         SimpleNamespace(type="text", text="It is jersey.")])
    out = p.chat(system="s", turns=[ChatTurn("user", [TextPart("q")])])
    kw = mock.beta.messages.create.call_args.kwargs
    assert out == "It is jersey." and kw["cache_control"] == {"type": "ephemeral"}
    assert kw["output_config"] == {"effort": "medium"}


def test_web_research_collects_sources_and_resumes_pause_turn():
    p, mock = _provider()
    result_block = SimpleNamespace(type="web_search_tool_result", content=[
        SimpleNamespace(url="https://a.example/x", title="A", page_age="2026-11-01")])
    text_block = SimpleNamespace(type="text", text="Found A at $5/yd",
                                 citations=[SimpleNamespace(url="https://a.example/x")])
    mock.beta.messages.create.side_effect = [
        SimpleNamespace(stop_reason="pause_turn", content=[result_block]),
        SimpleNamespace(stop_reason="end_turn", content=[text_block]),
    ]
    r = p.web_research(system="s", prompt="q")
    assert [s.url for s in r.sources] == ["https://a.example/x"] and r.cited_urls == ["https://a.example/x"]
    assert "Found A" in r.text and mock.beta.messages.create.call_count == 2
    assert mock.beta.messages.create.call_args_list[0].kwargs["tools"][0]["type"] == llm_client.WEB_SEARCH_TOOL


# --------------------------------------------------------------------------- images
def test_prepare_image_downscales_strips_metadata_and_keeps_original():
    big = Image.new("RGB", (4000, 3000), (10, 20, 30))
    exif = Image.Exif()
    exif[0x010F] = "PhoneMaker"                          # Make tag
    buf = io.BytesIO()
    big.save(buf, format="JPEG", exif=exif)
    src = Image.open(io.BytesIO(buf.getvalue()))
    part = prepare_image(src)
    out = Image.open(io.BytesIO(part.data))
    assert max(out.size) == 1568 and part.media_type == "image/jpeg"
    assert not out.getexif()                             # metadata removed
    assert src.size == (4000, 3000)                      # original untouched


def test_prepare_image_limits():
    with pytest.raises(LLMInputError, match="too large"):
        prepare_image(_img((400, 400)), LLMConfig(image_max_input_pixels=1000))
    with pytest.raises(LLMInputError, match="too small"):
        prepare_image(_img((10, 10)))
    with pytest.raises(LLMInputError):
        prepare_image(b"not an image")


# --------------------------------------------------------------------------- features
def test_identify_fabric_sends_image_without_model_results():
    fp = FakeProvider()
    out = identify_fabric(fp, prepare_image(_img()))
    _, schema, parts = fp.calls[0]
    assert schema is FabricIdentification and isinstance(parts[0], ImagePart)
    assert "estimated_gsm" not in " ".join(p.text for p in parts if isinstance(p, TextPart))
    assert out.construction == "knitted"


def test_context_from_composition_and_gsm_is_exact():
    mr = build_model_results(_analysis(), {"model": "3-class", "output_type": "cotton band", "notes": ["n"]},
                             label_fn=lambda c: c.upper())
    assert mr["composition"]["predicted"] == "HIGH_COTTON"
    assert mr["composition"]["top_class_probability_uncalibrated"] == 0.7134
    assert mr["composition"]["probabilities"]["VERY_HIGH_COTTON"] == 0.1866
    assert mr["gsm"]["estimated_gsm_g_per_m2"] == 154.7
    assert mr["defects"]["status"] == "unavailable"


def test_context_marks_failed_models_unavailable():
    mr = build_model_results(_analysis(comp=False, gsm=False), None)
    assert mr["composition"] == {"status": "unavailable", "reason": "boom"}
    assert mr["gsm"] == {"status": "unavailable", "reason": "GSM model missing"}


def test_report_receives_model_results_and_plausibility():
    fp = FakeProvider()
    rec = _record(identification=ident())
    rep = generate_report(fp, rec)
    text = " ".join(p.text for p in fp.calls[0][2] if isinstance(p, TextPart))
    assert '"estimated_gsm_g_per_m2": 154.7' in text and '"predicted": "high_cotton"' in text
    assert "gsm_plausibility_check" in text and "within" in text
    assert isinstance(fp.calls[0][2][0], ImagePart) and isinstance(rep, FabricReport)
    assert rec.model_results["gsm"]["estimated_gsm_g_per_m2"] == 154.7          # unchanged by the LLM step


def test_report_requires_identification():
    with pytest.raises(ValueError, match="identification"):
        generate_report(FakeProvider(), _record())


def test_gsm_plausibility_never_changes_value():
    assert gsm_plausibility("indigo denim, 3/1 twill", 400).status == "within"
    p = gsm_plausibility("cotton single jersey", 400)
    assert p.status == "above" and p.gsm == 400 and "WARNING" in p.message and "unchanged" in p.message
    assert gsm_plausibility("mystery cloth", 150).status == "no_reference"
    assert gsm_plausibility("denim", None).status == "unavailable"
    assert gsm_plausibility("ribbed jersey", 160).reference.startswith("single jersey")   # 'rib' != 'ribbed'


def test_chat_keeps_context_and_history():
    fp = FakeProvider()
    rec, other = _record(identification=ident()), _record("Fabric 2", gsm=False)
    history: list[dict] = []
    assert ask(fp, rec, history, "What does this GSM mean?", [other]) == "answer 1"
    ask(fp, rec, history, "Is it good for T-shirts?", [other])
    turns = fp.calls[1][1]
    first = turns[0]
    assert first.role == "user" and isinstance(first.parts[0], ImagePart)
    ctx = first.parts[1].text
    assert "154.7" in ctx and "Fabric 2" in ctx and '"status": "unavailable"' in ctx
    assert [t.parts[0].text for t in turns[2:]] == ["What does this GSM mean?", "answer 1", "Is it good for T-shirts?"]
    assert [m["role"] for m in history] == ["user", "assistant", "user", "assistant"]


def test_chat_failure_leaves_history_unchanged():
    history: list[dict] = []
    with pytest.raises(LLMTimeoutError):
        ask(FakeProvider(fail=LLMTimeoutError("slow")), _record(), history, "hi")
    assert history == []
    with pytest.raises(ValueError):
        ask(FakeProvider(), _record(), history, "   ")


def test_comparison_table_only_uses_available_values():
    a, b = _record("Fabric 1", identification=ident()), _record("Fabric 2", gsm=False)
    rows = {r["Attribute"]: r for r in comparison_table(a, b)}
    assert rows["Estimated GSM (model)"]["Fabric 1"] == "155 g/m²"
    assert rows["Estimated GSM (model)"]["Fabric 2"] == "unavailable"
    assert rows["Category (vision AI)"]["Fabric 2"] == "not generated"
    assert rows["Defect model"]["Fabric 1"] == "unavailable"


def test_compare_fabrics_sends_both_images():
    fp = FakeProvider()
    a, b = _record("Fabric 1"), _record("Fabric 2")
    res = compare_fabrics(fp, a, b)
    parts = fp.calls[0][2]
    assert sum(isinstance(p, ImagePart) for p in parts) == 2 and isinstance(res, ComparisonNarrative)
    with pytest.raises(ValueError):
        compare_fabrics(fp, a, a)


# --------------------------------------------------------------------------- market
def _research(*urls):
    return ResearchResult(text="notes", sources=[WebSource(u) for u in urls])


def test_market_validation_drops_unsourced_listings_and_needs_three():
    research = _research("https://a.example/1", "https://b.example/2/")
    ex = MarketExtraction(comparables=[comparable("https://a.example/1", 5.0), comparable("https://b.example/2", 6.0),
                                       comparable("https://invented.example/3", 4.0),
                                       comparable("https://a.example/1", 0.0)],
                          reasoning="r", limitations=[])
    kept, rejected = validate(ex, research)
    assert [c.price for c in kept] == [5.0, 6.0] and rejected == 2
    assert indicative_range(kept) is None                              # only 2 -> no range


def test_market_range_computed_in_code_from_matching_group():
    cs = [comparable(f"https://s.example/{i}", p) for i, p in enumerate([4.0, 6.0, 5.0])]
    cs.append(comparable("https://s.example/eur", 100.0, currency="EUR"))
    r = indicative_range(cs)
    assert (r.low, r.high, r.currency, r.n) == (4.0, 6.0, "USD", 3)


def test_market_research_end_to_end_without_image():
    urls = [f"https://s.example/{i}" for i in range(3)]
    fp = FakeProvider(research=_research(*urls), extraction=MarketExtraction(
        comparables=[comparable(u, p) for u, p in zip(urls, [3.0, 4.0, 5.0])], reasoning="close match", limitations=[]))
    rec = _record(identification=ident())
    m = market_research(fp, rec)
    assert m.status == "indicative_range" and m.price_range.low == 3.0 and m.price_range.high == 5.0
    prompt = fp.calls[0][1]
    assert "jersey" in prompt and "about 155 g/m²" in prompt and "unverified" in prompt
    assert not any(isinstance(p, ImagePart) for c in fp.calls if c[0] == "structured" for p in c[2])


def test_market_research_no_results():
    fp = FakeProvider(research=ResearchResult(text="", errors=["unavailable"]))
    m = market_research(fp, _record())
    assert m.status == "no_results" and m.price_range is None and m.comparables == []


# --------------------------------------------------------------------------- PDF
def test_pdf_with_and_without_ai_sections():
    bare = build_pdf(_record(comp=False, gsm=False))
    assert bare.startswith(b"%PDF") and len(bare) > 2000
    full = _record(identification=ident(defects=["small hole"]))
    full.report = report()
    urls = [f"https://s.example/{i}" for i in range(3)]
    full.market = market_research(FakeProvider(research=_research(*urls), extraction=MarketExtraction(
        comparables=[comparable(u, 4.0 + i) for i, u in enumerate(urls)], reasoning="r", limitations=[])), full)
    pdf = build_pdf(full)
    assert pdf.startswith(b"%PDF") and len(pdf) > len(bare)


def test_visible_defects_merge_identification_and_report():
    rec = _record(identification=ident(defects=["Small hole near edge"]))
    rep = report()
    rep.condition.visible_defects = ["small hole near edge", "stain"]
    rec.report = rep
    assert rec.visible_defects() == ["Small hole near edge", "stain"]
    rows = {r["Attribute"]: r for r in comparison_table(rec, _record("Fabric 2"))}
    assert rows["Visible defects (vision AI)"]["Fabric 1"] == "Small hole near edge; stain"
