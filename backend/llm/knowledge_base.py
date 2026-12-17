"""Curated textile reference knowledge given to the LLM, plus a deterministic GSM plausibility check.

The GSM ranges are approximate typical values for orientation (trade references; e.g. denim is usually sold as
8-14 oz/yd², i.e. about 270-475 g/m²). They are not specifications, and a value outside them is a prompt for
physical verification, not proof that the model is wrong.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

# (keywords, reference name, typical GSM low, high). Ordered: more specific names first.
GSM_REFERENCE: list[tuple[tuple[str, ...], str, int, int]] = [
    (("voile", "chiffon", "georgette", "organza", "sheer"), "sheer fabrics (voile, chiffon, georgette)", 30, 90),
    (("lawn", "batiste", "cambric"), "lawn / batiste", 60, 110),
    (("french terry",), "french terry", 200, 350),
    (("terry", "towel"), "terry towelling", 300, 700),
    (("fleece", "sweatshirt"), "fleece / sweatshirt knit", 220, 400),
    (("denim", "jean", "jeans"), "denim (about 6-16 oz/yd²)", 200, 550),
    (("canvas", "duck"), "canvas / duck", 250, 600),
    (("corduroy",), "corduroy", 200, 450),
    (("velvet", "velour"), "velvet / velour", 200, 400),
    (("chino", "drill", "gabardine", "twill"), "twill (chino, drill, gabardine)", 160, 330),
    (("oxford",), "oxford shirting", 120, 200),
    (("chambray",), "chambray", 100, 180),
    (("poplin", "broadcloth", "shirting"), "poplin / shirting", 90, 150),
    (("flannel",), "flannel", 140, 300),
    (("interlock",), "interlock knit", 160, 280),
    (("rib",), "rib knit", 150, 300),
    (("pique", "piqué", "polo"), "piqué knit", 160, 250),
    (("jersey", "t-shirt", "tee"), "single jersey (T-shirt) knit", 120, 220),
    (("satin", "charmeuse", "sateen"), "satin / sateen", 60, 250),
    (("challis", "viscose", "rayon"), "viscose / rayon dress fabrics", 80, 180),
    (("linen",), "linen", 120, 300),
    (("suiting", "worsted"), "wool suiting", 180, 350),
    (("coating", "melton", "tweed", "boucle", "bouclé"), "wool coating / tweed", 300, 700),
    (("nonwoven", "non-woven", "felt"), "nonwovens and felts (very broad range)", 10, 500),
]


@dataclass(frozen=True)
class GSMPlausibility:
    status: str                       # "within" | "below" | "above" | "no_reference" | "unavailable"
    gsm: float | None
    reference: str | None = None
    low: int | None = None
    high: int | None = None

    @property
    def message(self) -> str:
        if self.status == "unavailable":
            return "GSM estimate unavailable."
        if self.status == "no_reference":
            return "No reference GSM range matches the identified category; no plausibility check was made."
        rng = f"{self.low}–{self.high} g/m² ({self.reference})"
        if self.status == "within":
            return f"The estimate {self.gsm:.0f} g/m² is within the typical range {rng}."
        return (f"WARNING: the estimate {self.gsm:.0f} g/m² is {self.status} the typical range {rng}. "
                "The model output is shown unchanged; verify the weight physically (ISO 3801 / ASTM D3776).")

    def to_dict(self) -> dict:
        return {**asdict(self), "message": self.message}


def match_reference(category_text: str) -> tuple[str, int, int] | None:
    text = (category_text or "").lower()
    for keywords, name, lo, hi in GSM_REFERENCE:
        if any(re.search(rf"(?<![a-z]){re.escape(k)}(?![a-z])", text) for k in keywords):
            return name, lo, hi
    return None


def gsm_plausibility(category_text: str, gsm: float | None) -> GSMPlausibility:
    """Compare a GSM estimate with the typical range for the identified category. Never alters the estimate."""
    if gsm is None:
        return GSMPlausibility("unavailable", None)
    ref = match_reference(category_text)
    if ref is None:
        return GSMPlausibility("no_reference", gsm)
    name, lo, hi = ref
    status = "within" if lo <= gsm <= hi else ("below" if gsm < lo else "above")
    return GSMPlausibility(status, gsm, name, lo, hi)


TEST_METHODS = {
    "Fibre identification (qualitative)": "microscopy (AATCC 20), FTIR or NIR spectroscopy; burn test only as a rough screen",
    "Fibre composition (quantitative %)": "chemical dissolution methods, ISO 1833 series / AATCC 20A",
    "Mass per unit area (GSM)": "cut-and-weigh, ISO 3801 / ASTM D3776",
    "Thickness": "ISO 5084",
    "Construction": "threads per cm, ISO 7211-2; knit course/wale density",
    "Tensile / tear / burst strength": "ISO 13934-1 (tensile), ISO 13937 (tear), ISO 13938 (bursting, knits)",
    "Abrasion and pilling": "Martindale ISO 12947, pilling ISO 12945",
    "Colour fastness": "ISO 105-C06 (washing), ISO 105-X12 (rubbing), ISO 105-B02 (light)",
    "Dimensional stability": "ISO 5077 with ISO 6330 washing",
}

RECYCLING_NOTES = [
    "Single-fibre (mono-material) fabrics are easiest to recycle; 100% cotton and 100% polyester have the most "
    "established routes.",
    "Mechanical recycling of cotton shortens fibres, so recycled cotton is usually blended with virgin fibre.",
    "Blends (e.g. polycotton) and elastane content complicate recycling; separation routes are still emerging.",
    "Coatings, heavy prints, laminates, trims and contamination reduce recyclability.",
    "Industrial sorting typically identifies fibre type by NIR spectroscopy, not by appearance.",
]

LIMITS_OF_PHOTOS = [
    "An ordinary RGB photo cannot establish exact fibre composition percentages.",
    "An uncalibrated photo cannot establish exact GSM or thickness.",
    "A photo cannot establish fabric age, remaining useful life, or market value.",
]


def knowledge_text() -> str:
    gsm = "\n".join(f"- {name}: about {lo}-{hi} g/m²" for _, name, lo, hi in GSM_REFERENCE)
    tests = "\n".join(f"- {k}: {v}" for k, v in TEST_METHODS.items())
    rec = "\n".join(f"- {n}" for n in RECYCLING_NOTES)
    lim = "\n".join(f"- {n}" for n in LIMITS_OF_PHOTOS)
    return (f"Typical GSM ranges (approximate, for orientation only):\n{gsm}\n\n"
            f"Standard test methods:\n{tests}\n\nRecycling notes:\n{rec}\n\nLimits of photo-based assessment:\n{lim}")
