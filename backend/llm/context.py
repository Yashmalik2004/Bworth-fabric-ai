"""What the LLM is told about an analysed fabric: the ML results exactly as returned, plus their caveats.

``build_model_results`` converts the app's ``FabricAnalysis`` (composition + GSM) into a plain dict. Values are
copied, never recomputed or rounded beyond display precision, and a model that did not run is marked
``"status": "unavailable"`` with the reason. ``FabricRecord`` keeps one analysed fabric for the session.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

from backend.llm.images import ImagePart
from backend.llm.knowledge_base import gsm_plausibility

DEFECTS_UNAVAILABLE = {
    "status": "unavailable",
    "reason": "No defect-detection model is integrated in this application yet; no defect predictions were made.",
}

GSM_NOTES = [
    "AI estimate from an EfficientNet-B3 image regressor, not a physical measurement.",
    "Reported test MAE 9.6 g/m² came from an image-level split where most test fabrics were also in training; "
    "on 8 unseen fabrics the MAE was about 62 g/m². Performance on new fabrics is not established.",
    "The model gives no uncertainty estimate.",
]


def build_model_results(analysis: Any, composition_meta: dict | None, label_fn: Callable[[str], str] | None = None,
                        gsm_meta: dict | None = None) -> dict:
    """``analysis`` is an ``inference.analysis.FabricAnalysis``."""
    lab = label_fn or (lambda c: c)
    meta = composition_meta or {}
    if analysis.composition is not None:
        r = analysis.composition
        composition = {
            "status": "available",
            "model": meta.get("model"),
            "output_type": meta.get("output_type"),
            "predicted": lab(r.predicted_class),
            "top_class_probability_uncalibrated": round(float(r.score), 4),
            "probabilities": {lab(c): round(float(p), 4) for c, p in r.probabilities.items()},
            "notes": list(meta.get("notes", [])),
        }
    else:
        composition = {"status": "unavailable", "reason": analysis.composition_error or "not run"}
    if analysis.gsm is not None:
        gsm = {"status": "available", "estimated_gsm_g_per_m2": round(float(analysis.gsm.gsm), 1),
               "model": (gsm_meta or {}).get("model", analysis.gsm.model), "notes": GSM_NOTES}
    else:
        gsm = {"status": "unavailable", "reason": analysis.gsm_error or "not run"}
    return {"composition": composition, "gsm": gsm, "defects": dict(DEFECTS_UNAVAILABLE)}


@dataclass
class FabricRecord:
    label: str
    source: str
    image: ImagePart                       # metadata-free JPEG used for the LLM, previews and the PDF
    model_results: dict
    record_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    created_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))
    identification: Any = None             # schemas.FabricIdentification
    report: Any = None                     # schemas.FabricReport
    market: Any = None                     # market.MarketIntelligence

    @property
    def gsm_value(self) -> float | None:
        g = self.model_results.get("gsm", {})
        return g.get("estimated_gsm_g_per_m2") if g.get("status") == "available" else None

    def visible_defects(self) -> list[str]:
        """Defects seen by the vision model in identification and/or report (deduplicated, order kept)."""
        items = list(self.identification.visible_defects) if self.identification is not None else []
        if self.report is not None:
            items += self.report.condition.visible_defects
        seen, out = set(), []
        for i in items:
            k = i.strip().lower()
            if k and k not in seen:
                seen.add(k)
                out.append(i.strip())
        return out

    def plausibility(self):
        cat = ""
        if self.identification is not None:
            cat = f"{self.identification.predicted_category} {self.identification.weave_or_knit}"
        return gsm_plausibility(cat, self.gsm_value) if cat or self.gsm_value is None else None

    def context_dict(self, include_report: bool = True) -> dict:
        d: dict = {"fabric": self.label, "analysed": self.created_utc, "model_results": self.model_results}
        p = self.plausibility()
        if p is not None:
            d["gsm_plausibility_check"] = p.to_dict()
        d["vision_identification"] = (self.identification.model_dump() if self.identification is not None
                                      else {"status": "not generated"})
        if include_report and self.report is not None:
            d["ai_report_summary"] = self.report.overall.model_dump()
        return d

    def context_json(self, include_report: bool = True) -> str:
        return json.dumps(self.context_dict(include_report), indent=2, ensure_ascii=False)
