"""Feature 6: downloadable PDF fabric analysis report (fpdf2, DejaVu font shipped with matplotlib).

Works with or without LLM output: model results are always printed from the recorded values, and AI sections
that were not generated are marked as such.
"""

from __future__ import annotations

import io
from datetime import datetime, timezone
from pathlib import Path

from fpdf import FPDF
from fpdf.enums import XPos, YPos

from backend.llm.context import FabricRecord
from backend.llm.knowledge_base import LIMITS_OF_PHOTOS

ACCENT = (42, 120, 214)
MUTED = (82, 81, 78)


def _font_dir() -> Path:
    import matplotlib

    return Path(matplotlib.get_data_path()) / "fonts" / "ttf"


class _PDF(FPDF):
    def footer(self):
        self.set_y(-12)
        self.set_font("DejaVu", "", 7)
        self.set_text_color(*MUTED)
        self.cell(0, 5, "Experimental AI analysis — not a laboratory measurement. Verify with standard physical tests.  "
                  f"Page {self.page_no()}", align="C")


def _new_pdf() -> _PDF:
    pdf = _PDF(format="A4")
    fd = _font_dir()
    pdf.add_font("DejaVu", "", str(fd / "DejaVuSans.ttf"))
    pdf.add_font("DejaVu", "B", str(fd / "DejaVuSans-Bold.ttf"))
    pdf.set_auto_page_break(True, margin=16)
    pdf.set_margins(16, 16, 16)
    pdf.add_page()
    return pdf


def _h(pdf, text):
    pdf.ln(3)
    pdf.set_font("DejaVu", "B", 12)
    pdf.set_text_color(*ACCENT)
    pdf.cell(0, 7, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_text_color(0, 0, 0)


def _p(pdf, text, size=9.5, bold=False, color=(0, 0, 0)):
    pdf.set_font("DejaVu", "B" if bold else "", size)
    pdf.set_text_color(*color)
    pdf.multi_cell(0, 5, str(text), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_text_color(0, 0, 0)


def _kv(pdf, key, value):
    _p(pdf, f"{key}: {value}")


def _bullets(pdf, items, empty="None recorded."):
    items = [i for i in (items or []) if str(i).strip()]
    if not items:
        _p(pdf, empty, color=MUTED)
    for i in items:
        _p(pdf, f"•  {i}")


def build_pdf(record: FabricRecord) -> bytes:
    pdf = _new_pdf()
    ident, report = record.identification, record.report
    mr = record.model_results
    comp, gsm, defects = mr.get("composition", {}), mr.get("gsm", {}), mr.get("defects", {})

    pdf.set_font("DejaVu", "B", 17)
    pdf.cell(0, 9, "BWorth Fabric Intelligence", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    _p(pdf, "Fabric analysis report", 11, color=MUTED)
    _p(pdf, f"{record.label} · analysed {record.created_utc} · report generated "
            f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}", 8.5, color=MUTED)
    pdf.ln(2)
    pdf.image(io.BytesIO(record.image.data), w=70)
    _p(pdf, "Original fabric photo (downscaled copy; metadata removed).", 7.5, color=MUTED)

    if report is not None:
        _h(pdf, "Summary")
        _p(pdf, report.overall.summary)

    _h(pdf, "1. Fabric identification (vision AI)")
    if ident is None:
        _p(pdf, "Not generated.", color=MUTED)
    else:
        _kv(pdf, "Likely category", ident.predicted_category)
        _kv(pdf, "Construction", f"{ident.construction} — {ident.weave_or_knit}")
        _kv(pdf, "Texture", ident.texture_description)
        _kv(pdf, "Colour / pattern", ident.colour_description)
        _p(pdf, "Possible materials (visual, unverified):", bold=True)
        _bullets(pdf, [f"{m.material} ({m.likelihood}): {m.visual_evidence}" for m in ident.possible_materials])
        _p(pdf, "Visible characteristics:", bold=True)
        _bullets(pdf, ident.visible_characteristics)
        if report is not None:
            _p(pdf, report.identity.visual_description)

    _h(pdf, "2. Composition model result")
    if comp.get("status") == "available":
        _kv(pdf, "Prediction", comp["predicted"])
        _kv(pdf, "Score", f"{comp['top_class_probability_uncalibrated']:.1%} (top-class probability, uncalibrated)")
        _kv(pdf, "Model", comp.get("model") or "—")
        top = sorted(comp["probabilities"].items(), key=lambda kv: -kv[1])[:3]
        _kv(pdf, "Top categories", "; ".join(f"{k} {v:.1%}" for k, v in top))
        _bullets(pdf, comp.get("notes"), empty="")
        if report is not None:
            _p(pdf, report.composition.interpretation)
            _p(pdf, report.composition.uncertainty, color=MUTED)
    else:
        _p(pdf, f"Unavailable: {comp.get('reason', 'not run')}", color=MUTED)

    _h(pdf, "3. GSM model result")
    if gsm.get("status") == "available":
        _kv(pdf, "Estimated GSM", f"{gsm['estimated_gsm_g_per_m2']:.0f} g/m² (AI estimate)")
        p = record.plausibility()
        if p is not None:
            _p(pdf, p.message, bold=p.status in ("below", "above"))
        _bullets(pdf, gsm.get("notes"), empty="")
        if report is not None:
            _p(pdf, report.gsm.interpretation)
            _p(pdf, report.gsm.plausibility_comment, color=MUTED)
    else:
        _p(pdf, f"Unavailable: {gsm.get('reason', 'not run')}", color=MUTED)

    _h(pdf, "4. Defect analysis (model)")
    _p(pdf, "Available." if defects.get("status") == "available" else f"Unavailable: {defects.get('reason', '')}",
       color=MUTED)

    _h(pdf, "5. Visual condition observations (vision AI)")
    if ident is None and report is None:
        _p(pdf, "Not generated.", color=MUTED)
    else:
        _bullets(pdf, record.visible_defects(), empty="No visible defects noted.")
        if report is not None:
            _p(pdf, "Condition concerns:", bold=True)
            _bullets(pdf, report.condition.condition_concerns)

    _h(pdf, "6. Potential applications")
    if report is not None:
        _p(pdf, report.applications.garment_suitability)
        _bullets(pdf, report.applications.use_cases)
        _p(pdf, "Limitations:", bold=True)
        _bullets(pdf, report.applications.limitations)
    elif ident is not None:
        _bullets(pdf, ident.possible_applications)
    else:
        _p(pdf, "Not generated.", color=MUTED)

    _h(pdf, "7. Recommendations")
    if report is not None:
        _p(pdf, "Recommended tests:", bold=True)
        _bullets(pdf, report.overall.recommended_tests)
        _p(pdf, "Recommended physical inspection:", bold=True)
        _bullets(pdf, report.condition.recommended_physical_inspection)
    else:
        _bullets(pdf, ["Fibre composition: ISO 1833 series / AATCC 20A", "GSM: ISO 3801 / ASTM D3776 (cut and weigh)"])

    m = record.market
    if m is not None:
        _h(pdf, "8. Market intelligence")
        _kv(pdf, "Searched", m.searched_utc)
        if m.price_range is not None:
            r = m.price_range
            _kv(pdf, "Indicative range", f"{r.low:,.2f}–{r.high:,.2f} {r.currency} {r.unit} ({r.price_type}; {r.method}, "
                                         f"n={r.n})")
        else:
            _p(pdf, "Insufficient comparable market evidence; no price range is given.", bold=True)
        _bullets(pdf, [f"{c.price:,.2f} {c.currency} {c.unit} · {c.price_type} · {c.market_region} · {c.source_name} · "
                       f"{c.url}" for c in m.comparables], empty="No validated comparables.")

    _h(pdf, "9. Limitations and uncertainty")
    lim = list(LIMITS_OF_PHOTOS)
    if ident is not None:
        lim += ident.limitations + [f"Needs lab verification: {o}" for o in ident.observations_requiring_lab_verification]
    if report is not None:
        lim += report.overall.key_uncertainties
    _bullets(pdf, lim)
    return bytes(pdf.output())
