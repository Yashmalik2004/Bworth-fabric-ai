"""Feature 1: AI fabric identification from the photo (vision LLM, structured output)."""

from __future__ import annotations

from backend.llm.client import LLMProvider
from backend.llm.images import ImagePart, TextPart
from backend.llm.prompts import IDENTIFY_SYSTEM
from backend.llm.schemas import FabricIdentification


def identify_fabric(provider: LLMProvider, image: ImagePart) -> FabricIdentification:
    """Describe the visible fabric. Model results are deliberately NOT given here, so the description is an
    independent visual reading that can later be checked against them."""
    parts = [image, TextPart("Describe this fabric sample as specified. It is an ordinary smartphone-style photo "
                             "with no scale reference or calibration.")]
    return provider.structured(system=IDENTIFY_SYSTEM, parts=parts, schema=FabricIdentification)
