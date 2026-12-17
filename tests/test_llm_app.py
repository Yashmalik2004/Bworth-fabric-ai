"""AI panel in the Streamlit app, driven through AppTest with a fake LLM provider (no API calls)."""

from __future__ import annotations

import uuid

import pytest

from backend.llm import client as llm_client
from configs.config import DEFAULT_CHECKPOINT, GSM_CHECKPOINT, PROJECT_ROOT
from tests.test_llm import FakeProvider

APP = str(PROJECT_ROOT / "app" / "streamlit_app.py")
pytestmark = pytest.mark.skipif(not (DEFAULT_CHECKPOINT.is_file() and GSM_CHECKPOINT.is_file()),
                                reason="composition or GSM checkpoint missing")

CALLS: list = []


class RecordingFake(FakeProvider):
    def __init__(self, config=None, api_key=None):
        super().__init__(config, api_key)
        self.calls = CALLS                       # shared so the test can see calls made inside the app run


def _app(monkeypatch, provider="fake"):
    from streamlit.testing.v1 import AppTest

    CALLS.clear()
    monkeypatch.setitem(llm_client.PROVIDERS, "fake", RecordingFake)
    monkeypatch.setenv("BWORTH_LLM_PROVIDER", provider)
    monkeypatch.setenv("BWORTH_LLM_MODEL", f"test-{uuid.uuid4().hex}")   # fresh provider cache entry per test
    at = AppTest.from_file(APP, default_timeout=300).run()
    assert not at.exception, at.exception
    if not at.selectbox:
        pytest.skip("held-out samples not available")
    at.selectbox[0].set_value(0).run()
    at.button[0].click().run()                                           # Analyse fabric
    assert not at.exception, at.exception
    return at


def _button(at, label):
    return next(b for b in at.button if b.label == label)


def _texts(at):
    return " ".join(m.value for m in at.markdown)


def test_ai_report_chat_and_download_with_fake_provider(monkeypatch):
    at = _app(monkeypatch)
    assert "3 · AI fabric intelligence" in _texts(at)
    assert len(at.dataframe[0].value) == 13                              # composition table still first and intact
    assert not CALLS                                                     # nothing sent before a click

    _button(at, "Generate AI fabric report").click().run()
    assert not at.exception, at.exception
    assert [c[1].__name__ for c in CALLS] == ["FabricIdentification", "FabricReport"]
    texts = _texts(at)
    assert "cotton single jersey knit" in texts and "g/m² (AI estimate)" in texts
    assert "Defect model:** unavailable" in texts
    assert any("A grey cotton-like jersey." in i.value for i in at.info)

    at.run()                                                             # plain rerun: no new API calls
    assert len(CALLS) == 2

    at.chat_input[0].set_value("Is this suitable for T-shirts?").run()
    assert not at.exception, at.exception
    assert CALLS[-1][0] == "chat" and len(CALLS) == 3
    msgs = [m for m in at.chat_message]
    assert len(msgs) == 2 and "answer" in msgs[1].markdown[0].value

    assert any(getattr(d, "label", "") == "Download PDF report" for d in at.get("download_button"))


def test_compare_needs_two_fabrics(monkeypatch):
    at = _app(monkeypatch)
    assert any("Analyse at least two fabrics" in i.value for i in at.info)
    at.selectbox[0].set_value(1).run()
    at.button[0].click().run()                                           # second fabric
    assert not at.exception, at.exception
    tables = [d.value for d in at.dataframe]
    cmp = next(t for t in tables if "Attribute" in t.columns)
    assert "Estimated GSM (model)" in set(cmp["Attribute"]) and cmp.shape[1] == 3
    _button(at, "Explain the differences with AI").click().run()
    assert not at.exception, at.exception
    assert CALLS[-1][1].__name__ == "ComparisonNarrative"


def test_app_without_llm_configuration_still_works(monkeypatch):
    at = _app(monkeypatch, provider="not-a-provider")
    assert any("AI features are not configured" in i.value for i in at.info)
    assert len(at.dataframe[0].value) == 13                              # ML results unaffected
    assert "g/m² (GSM)" in _texts(at)
    assert _button(at, "Generate AI fabric report").disabled
    assert any(getattr(d, "label", "") == "Download PDF report" for d in at.get("download_button"))
