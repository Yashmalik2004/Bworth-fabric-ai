"""AI fabric intelligence panel (LLM features) for the BWorth Streamlit app.

State (all in ``st.session_state``, this browser session only; nothing is persisted or uploaded elsewhere):
    fabrics          {record_id: FabricRecord}   every fabric analysed in this session, in order
    chats            {record_id: [{"role", "content"}, ...]}
    comparisons      {(id_a, id_b): ComparisonNarrative}
    pdf_cache        {record_id: (state_key, bytes)}

LLM calls happen only when the user clicks a button or sends a chat message; results are stored in the record, so
Streamlit reruns never repeat an API call. The ML predictions are rendered from the recorded model results, never
from LLM text.
"""

from __future__ import annotations

import logging

import pandas as pd
import streamlit as st

from backend.llm.client import LLMError
from backend.llm.comparison import compare_fabrics, comparison_table
from backend.llm.context import FabricRecord
from backend.llm.fabric_analyzer import identify_fabric
from backend.llm.fabric_chat import ask
from backend.llm.images import LLMInputError
from backend.llm.market import market_research
from backend.llm.pdf_report import build_pdf
from backend.llm.report_generator import generate_report

log = logging.getLogger("bworth.app")
HANDLED = (LLMError, LLMInputError, ValueError)


def _state(key, default):
    if key not in st.session_state:
        st.session_state[key] = default
    return st.session_state[key]


def register_record(record: FabricRecord) -> None:
    _state("fabrics", {})[record.record_id] = record


def _run(label: str, fn):
    """Run one LLM action; show a readable error instead of crashing. Returns the result or None."""
    try:
        return fn()
    except HANDLED as exc:
        st.error(f"{label} failed: {exc}", icon="🚫")
    except Exception:  # noqa: BLE001
        log.exception("Unexpected error during %s", label)
        st.error(f"{label} failed because of an unexpected error. Details are in the server log.", icon="🚫")
    return None


def _bullets(items, empty="None noted."):
    items = [i for i in (items or []) if str(i).strip()]
    st.markdown("\n".join(f"- {i}" for i in items) if items else f"_{empty}_")


# --------------------------------------------------------------------------- tabs
def _tab_report(record: FabricRecord, provider) -> None:
    st.caption("The vision model describes what it can see; the report then explains BWorth's model results. "
               "Model values below are the models' own outputs, not LLM text.")
    label = "Regenerate AI report" if record.report is not None else "Generate AI fabric report"
    if st.button(label, disabled=provider is None, key=f"ai_report_{record.record_id}"):
        with st.status("Running AI fabric analysis…", expanded=False) as status:
            status.update(label="Identifying fabric from the photo…")
            ident = _run("AI fabric identification", lambda: identify_fabric(provider, record.image))
            if ident is not None:
                record.identification = ident
                status.update(label="Writing the report…")
                rep = _run("AI report", lambda: generate_report(provider, record))
                if rep is not None:
                    record.report = rep
            status.update(label="AI analysis finished" if record.report else "AI analysis incomplete",
                          state="complete" if record.report else "error")

    ident, rep, mr = record.identification, record.report, record.model_results
    if ident is None:
        return
    if not ident.is_fabric_image:
        st.warning("The vision model does not think this photo shows a fabric surface. Results below may be "
                   "meaningless.", icon="⚠️")

    st.markdown("##### Fabric identity")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**Likely category (visual):** {ident.predicted_category}  \n"
                    f"**Construction:** {ident.construction} — {ident.weave_or_knit}  \n"
                    f"**Texture:** {ident.texture_description}  \n"
                    f"**Colour / pattern:** {ident.colour_description}")
    with c2:
        st.markdown("**Possible materials** (visual evidence only, not a composition measurement)")
        _bullets([f"{m.material} — *{m.likelihood}*: {m.visual_evidence}" for m in ident.possible_materials])
    if rep is not None:
        st.write(rep.identity.visual_description)

    st.markdown("##### Composition analysis")
    comp = mr["composition"]
    if comp["status"] == "available":
        st.markdown(f"**Model result:** {comp['predicted']} · score {comp['top_class_probability_uncalibrated']:.1%} "
                    "(uncalibrated)")
    else:
        st.markdown(f"**Model result:** unavailable — {comp.get('reason')}")
    if rep is not None:
        st.write(rep.composition.interpretation)
        st.caption(rep.composition.uncertainty)

    st.markdown("##### GSM analysis")
    gsm = mr["gsm"]
    if gsm["status"] == "available":
        st.markdown(f"**Model result:** {gsm['estimated_gsm_g_per_m2']:.0f} g/m² (AI estimate)")
        p = record.plausibility()
        if p is not None:
            (st.warning if p.status in ("below", "above") else st.caption)(p.message)
    else:
        st.markdown(f"**Model result:** unavailable — {gsm.get('reason')}")
    if rep is not None:
        st.write(rep.gsm.interpretation)
        st.caption(rep.gsm.plausibility_comment)

    st.markdown("##### Condition")
    st.markdown(f"**Defect model:** unavailable — {mr['defects']['reason']}")
    st.markdown("**Visible in the photo (vision AI):**")
    _bullets(record.visible_defects(), "No visible defects noted.")
    if rep is not None:
        st.markdown("**Concerns:**")
        _bullets(rep.condition.condition_concerns)
        st.markdown("**Recommended physical inspection:**")
        _bullets(rep.condition.recommended_physical_inspection)

    st.markdown("##### Potential applications")
    if rep is not None:
        st.write(rep.applications.garment_suitability)
        _bullets(rep.applications.use_cases)
        st.caption("Limitations: " + "; ".join(rep.applications.limitations))
    else:
        _bullets(ident.possible_applications)

    if rep is not None:
        st.markdown("##### Overall assessment")
        st.info(rep.overall.summary)
        a, b = st.columns(2)
        with a:
            st.markdown("**Key uncertainties**")
            _bullets(rep.overall.key_uncertainties)
        with b:
            st.markdown("**Recommended tests**")
            _bullets(rep.overall.recommended_tests)
    with st.expander("Limits of this visual assessment"):
        _bullets(ident.limitations + [f"Needs lab verification: {o}" for o in ident.observations_requiring_lab_verification]
                 + [f"Image quality: {ident.image_quality_notes}"])


def _tab_chat(record: FabricRecord, provider, others: list[FabricRecord]) -> None:
    history = _state("chats", {}).setdefault(record.record_id, [])
    st.caption("Ask about this fabric — e.g. *What does this GSM value indicate? Is it suitable for T-shirts? "
               "How can I test its actual composition? Is it suitable for recycling?* "
               "The assistant has the photo and all results above; it labels image observations, model results, "
               "general knowledge and inferences.")
    box = st.container()
    prompt = st.chat_input("Ask about this fabric…", disabled=provider is None, key=f"chat_{record.record_id}")
    if prompt:
        with st.spinner("Thinking…"):
            _run("Chat", lambda: ask(provider, record, history, prompt, others))
    with box:
        for m in history:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
    if history and st.button("Clear conversation", key=f"chat_clear_{record.record_id}"):
        history.clear()
        st.rerun()


def _tab_compare(record: FabricRecord, provider, records: list[FabricRecord]) -> None:
    if len(records) < 2:
        st.info("Analyse at least two fabrics in this session to compare them. Upload another photo and click "
                "**Analyse fabric**; earlier results are kept.")
        return
    ids = [r.record_id for r in records]
    names = {r.record_id: r.label for r in records}
    c1, c2 = st.columns(2)
    a = c1.selectbox("Fabric A", ids, index=ids.index(record.record_id), format_func=names.get, key="cmp_a")
    b_default = next(i for i in reversed(ids) if i != a)
    b = c2.selectbox("Fabric B", ids, index=ids.index(b_default), format_func=names.get, key="cmp_b")
    if a == b:
        st.warning("Choose two different fabrics.")
        return
    ra, rb = _state("fabrics", {})[a], _state("fabrics", {})[b]
    st.dataframe(pd.DataFrame(comparison_table(ra, rb)), hide_index=True, width="stretch")
    st.caption("Table values come from the recorded model results and AI identifications; "
               "'unavailable' means that result does not exist for that fabric.")
    cache = _state("comparisons", {})
    if st.button("Explain the differences with AI", disabled=provider is None, key="cmp_go"):
        with st.spinner("Comparing fabrics…"):
            res = _run("Comparison", lambda: compare_fabrics(provider, ra, rb))
            if res is not None:
                cache[(a, b)] = res
    res = cache.get((a, b))
    if res is not None:
        x, y = st.columns(2)
        with x:
            st.markdown("**Key differences**")
            _bullets(res.key_differences)
        with y:
            st.markdown("**Similarities**")
            _bullets(res.similarities)
        st.write(res.application_comparison)
        st.caption("Caveats: " + "; ".join(res.caveats))


def _tab_market(record: FabricRecord, provider, web_search: bool) -> None:
    st.caption("Searches the web for comparable fabric listings and shows an indicative price range only when at "
               "least 3 validated listings share currency, unit and price type. No price is ever estimated from the "
               "photo. Only a text description of the fabric is searched; the photo is not sent.")
    if not web_search:
        st.info("Market web research is disabled (BWORTH_LLM_WEB_SEARCH=0).")
        return
    if record.identification is None:
        st.caption("Tip: generate the AI fabric report first so the search uses the visual identification.")
    if st.button("Search market data", disabled=provider is None, key=f"mkt_{record.record_id}"):
        with st.spinner("Searching market listings…"):
            res = _run("Market research", lambda: market_research(provider, record))
            if res is not None:
                record.market = res
    m = record.market
    if m is None:
        return
    st.caption(f"Searched {m.searched_utc} · query: {m.query}")
    if m.price_range is not None:
        r = m.price_range
        st.metric(f"Indicative {r.price_type} price ({r.unit})", f"{r.low:,.2f} – {r.high:,.2f} {r.currency}",
                  help=f"{r.method}, n = {r.n} validated listings")
    elif m.status == "no_results":
        st.warning("No market data was retrieved, so no valuation is given.", icon="⚠️")
    else:
        st.warning("Insufficient comparable market evidence for a price range. Validated listings are shown below.",
                   icon="⚠️")
    if m.comparables:
        st.dataframe(pd.DataFrame([{"Listing": c.title, "Price": c.price, "Currency": c.currency, "Unit": c.unit,
                                    "Type": c.price_type, "Market": c.market_region, "Date": c.date_observed or "—",
                                    "Source": c.url, "Match notes": c.match_notes} for c in m.comparables]),
                     hide_index=True, width="stretch",
                     column_config={"Source": st.column_config.LinkColumn("Source")})
    if m.rejected:
        st.caption(f"{m.rejected} extracted listing(s) were discarded because their URL was not among the search "
                   "results or their price/currency/unit was missing.")
    if m.reasoning:
        st.write(m.reasoning)
    st.caption("Limitations: " + "; ".join(m.limitations))


def _tab_download(record: FabricRecord) -> None:
    cache = _state("pdf_cache", {})
    key = (record.identification is not None, record.report is not None, record.market is not None)
    cached = cache.get(record.record_id)
    if cached is None or cached[0] != key:
        try:
            cache[record.record_id] = (key, build_pdf(record))
        except Exception:  # noqa: BLE001
            log.exception("PDF generation failed")
            st.error("The PDF report could not be generated. Details are in the server log.", icon="🚫")
            return
    included = ["photo", "composition and GSM model results", "limitations"]
    if record.identification is not None:
        included.append("AI identification")
    if record.report is not None:
        included.append("AI report")
    if record.market is not None:
        included.append("market intelligence")
    st.caption("The report includes: " + ", ".join(included) + ". Generate the AI report first to include it.")
    st.download_button("Download PDF report", data=cache[record.record_id][1], mime="application/pdf",
                       file_name=f"bworth_fabric_report_{record.record_id}.pdf", key=f"pdf_{record.record_id}")


# --------------------------------------------------------------------------- entry point
def render_ai_panel(record: FabricRecord, provider, provider_error: str | None, web_search: bool,
                    provider_label: str = "the AI provider") -> None:
    records = list(_state("fabrics", {}).values())
    st.divider()
    st.markdown("#### 3 · AI fabric intelligence")
    if provider is None:
        st.info(f"AI features are not configured: {provider_error} The model results above and the PDF download "
                "still work.", icon="🔑")
    else:
        st.caption(f"AI features send the fabric photo (downscaled, metadata removed) and the model results to "
                   f"{provider_label} only when you click an AI button or send a chat message. Results stay in this "
                   "browser session. The AI interprets the models' outputs; it never changes them.")
    tabs = st.tabs(["AI fabric report", "Ask AI", "Compare fabrics", "Market intelligence", "Download report"])
    others = [r for r in records if r.record_id != record.record_id]
    with tabs[0]:
        _tab_report(record, provider)
    with tabs[1]:
        _tab_chat(record, provider, others)
    with tabs[2]:
        _tab_compare(record, provider, records)
    with tabs[3]:
        _tab_market(record, provider, web_search)
    with tabs[4]:
        _tab_download(record)
