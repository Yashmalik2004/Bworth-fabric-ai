"""Feature 2: AI fabric intelligence report over the actual ML outputs."""

from __future__ import annotations

from backend.llm.client import LLMProvider
from backend.llm.context import FabricRecord
from backend.llm.images import TextPart
from backend.llm.prompts import REPORT_SYSTEM
from backend.llm.schemas import FabricReport


def generate_report(provider: LLMProvider, record: FabricRecord) -> FabricReport:
    """Requires ``record.identification`` (run ``identify_fabric`` first) so the GSM plausibility check exists."""
    if record.identification is None:
        raise ValueError("Run the AI fabric identification before generating the report.")
    parts = [record.image,
             TextPart("Analysis of this fabric (model results are authoritative; do not alter them):\n"
                      + record.context_json(include_report=False)),
             TextPart("Write the report sections.")]
    return provider.structured(system=REPORT_SYSTEM, parts=parts, schema=FabricReport)
