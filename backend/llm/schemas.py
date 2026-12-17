"""Validated structures for every LLM output. The LLM fills these; it never fills ML model values.

Model predictions (composition class, GSM value, defect results) are rendered by the app from the ML results
themselves; the schemas below hold only the LLM's observations, interpretations and recommendations.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class PossibleMaterial(BaseModel):
    material: str = Field(description="Fibre or material family, e.g. 'cotton', 'polyester', 'cotton/polyester blend'")
    likelihood: Literal["possible", "likely"] = Field(description="Qualitative only; never a percentage")
    visual_evidence: str = Field(description="What in the photo supports this, e.g. 'matte surface, slubs'")


class FabricIdentification(BaseModel):
    """Feature 1: what the vision model can see in an ordinary RGB photo."""
    is_fabric_image: bool = Field(description="False if the photo does not show a fabric surface")
    predicted_category: str = Field(description="Likely fabric category, e.g. 'denim', 'cotton jersey knit'")
    possible_materials: list[PossibleMaterial]
    construction: Literal["woven", "knitted", "nonwoven", "uncertain"]
    weave_or_knit: str = Field(description="Visible structure, e.g. '3/1 right-hand twill', 'single jersey', 'unclear'")
    texture_description: str
    colour_description: str = Field(description="Colour and pattern")
    visible_characteristics: list[str] = Field(description="Distinguishing visual features, incl. visible finishes")
    visible_defects: list[str] = Field(description="Visible defects or wear (holes, stains, pilling...); empty if none seen")
    possible_applications: list[str]
    image_quality_notes: str = Field(description="Focus, lighting, scale issues that limit the assessment")
    limitations: list[str]
    observations_requiring_lab_verification: list[str]


class ReportIdentity(BaseModel):
    likely_category: str
    visual_description: str
    construction_and_texture: str


class ReportComposition(BaseModel):
    interpretation: str = Field(description="What the composition model's class/band means; no new percentages")
    uncertainty: str


class ReportGSM(BaseModel):
    interpretation: str = Field(description="What the GSM estimate means for weight/handle/use")
    plausibility_comment: str = Field(description="Whether the estimate fits the identified category")


class ReportCondition(BaseModel):
    visible_defects: list[str]
    condition_concerns: list[str]
    recommended_physical_inspection: list[str]


class ReportApplications(BaseModel):
    garment_suitability: str
    use_cases: list[str]
    limitations: list[str]


class ReportOverall(BaseModel):
    summary: str
    key_uncertainties: list[str]
    recommended_tests: list[str] = Field(description="Named standard methods where relevant, e.g. ISO 1833, ISO 3801")


class FabricReport(BaseModel):
    """Feature 2: narrative report over the actual model outputs."""
    identity: ReportIdentity
    composition: ReportComposition
    gsm: ReportGSM
    condition: ReportCondition
    applications: ReportApplications
    overall: ReportOverall


class ComparisonNarrative(BaseModel):
    """Feature 4: explanation of differences. The value table itself is built from recorded results in code."""
    key_differences: list[str]
    similarities: list[str]
    application_comparison: str
    caveats: list[str]


class MarketComparable(BaseModel):
    title: str
    url: str = Field(description="Exact URL of the search result the price was read from")
    source_name: str
    price: float
    currency: str = Field(description="ISO 4217 code, e.g. USD, INR, EUR")
    unit: str = Field(description="Price unit, e.g. 'per metre', 'per yard', 'per kg', 'per garment'")
    price_type: Literal["retail", "wholesale", "resale", "unknown"]
    market_region: str
    date_observed: Optional[str] = Field(description="Date shown on the page or search result, if any; else null")
    match_notes: str = Field(description="How it matches/differs: composition, construction, GSM, quality, use")


class MarketExtraction(BaseModel):
    comparables: list[MarketComparable]
    reasoning: str
    limitations: list[str]
