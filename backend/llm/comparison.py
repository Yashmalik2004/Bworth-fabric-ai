"""Feature 4: compare two analysed fabrics.

The comparison table is built in code from the recorded results (unavailable values are shown as unavailable);
the LLM only explains the differences.
"""

from __future__ import annotations

from backend.llm.client import LLMProvider
from backend.llm.context import FabricRecord
from backend.llm.images import TextPart
from backend.llm.prompts import COMPARE_SYSTEM
from backend.llm.schemas import ComparisonNarrative

NA = "unavailable"


def _row_values(r: FabricRecord) -> dict[str, str]:
    comp = r.model_results.get("composition", {})
    gsm = r.model_results.get("gsm", {})
    ident = r.identification
    vals = {
        "Composition model result": (f"{comp['predicted']} (score {comp['top_class_probability_uncalibrated']:.0%}, "
                                     "uncalibrated)" if comp.get("status") == "available" else NA),
        "Estimated GSM (model)": (f"{gsm['estimated_gsm_g_per_m2']:.0f} g/m²" if gsm.get("status") == "available" else NA),
        "Defect model": NA if r.model_results.get("defects", {}).get("status") != "available" else "available",
    }
    if ident is not None:
        vals.update({
            "Category (vision AI)": ident.predicted_category,
            "Construction (vision AI)": f"{ident.construction}: {ident.weave_or_knit}",
            "Texture (vision AI)": ident.texture_description,
            "Visible defects (vision AI)": "; ".join(r.visible_defects()) or "none seen",
            "Possible applications (vision AI)": "; ".join(ident.possible_applications) or NA,
        })
    else:
        for k in ("Category (vision AI)", "Construction (vision AI)", "Texture (vision AI)",
                  "Visible defects (vision AI)", "Possible applications (vision AI)"):
            vals[k] = "not generated"
    p = r.plausibility()
    vals["GSM plausibility check"] = p.message if p is not None else "needs AI identification"
    return vals


def comparison_table(a: FabricRecord, b: FabricRecord) -> list[dict]:
    va, vb = _row_values(a), _row_values(b)
    return [{"Attribute": k, a.label: va[k], b.label: vb[k]} for k in va]


def compare_fabrics(provider: LLMProvider, a: FabricRecord, b: FabricRecord) -> ComparisonNarrative:
    if a.record_id == b.record_id:
        raise ValueError("Choose two different fabrics.")
    parts = [TextPart(f"Fabric A — {a.label}:"), a.image, TextPart(a.context_json()),
             TextPart(f"Fabric B — {b.label}:"), b.image, TextPart(b.context_json()),
             TextPart("Compare fabric A and fabric B as specified.")]
    return provider.structured(system=COMPARE_SYSTEM, parts=parts, schema=ComparisonNarrative)
