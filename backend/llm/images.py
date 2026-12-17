"""Prepare a fabric photo for the LLM: size limits, downscaling, metadata stripping."""

from __future__ import annotations

import io
from dataclasses import dataclass

from PIL import Image

from backend.llm.config import LLMConfig


class LLMInputError(ValueError):
    """The image cannot be sent to the LLM (too large, not decodable)."""


@dataclass(frozen=True)
class ImagePart:
    data: bytes             # encoded image bytes
    media_type: str         # e.g. "image/jpeg"


@dataclass(frozen=True)
class TextPart:
    text: str


def prepare_image(image: Image.Image, config: LLMConfig | None = None) -> ImagePart:
    """Return a JPEG copy with the long side capped. Re-encoding drops EXIF (incl. GPS) and other metadata.

    The original image is not modified, and nothing here affects the ML models' inputs.
    """
    cfg = config or LLMConfig()
    if not isinstance(image, Image.Image):
        raise LLMInputError("Expected a decoded PIL image.")
    w, h = image.size
    if w * h > cfg.image_max_input_pixels:
        raise LLMInputError(f"Image is too large to analyse ({w}x{h} px; limit {cfg.image_max_input_pixels:,} pixels).")
    if min(w, h) < 32:
        raise LLMInputError(f"Image is too small to analyse ({w}x{h} px).")
    img = image.convert("RGB")                       # always a new image
    scale = cfg.image_max_side / max(w, h)
    if scale < 1:
        img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)          # no exif= argument: metadata is not written
    return ImagePart(buf.getvalue(), "image/jpeg")
