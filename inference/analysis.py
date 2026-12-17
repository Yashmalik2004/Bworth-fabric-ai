"""Unified fabric analysis: one image -> cotton-composition estimate + GSM estimate.

    from inference.analysis import analyze_fabric
    analysis = analyze_fabric(image_bytes, composition_predictor, gsm_predictor)
    analysis.composition / analysis.composition_error
    analysis.gsm / analysis.gsm_error

The image is decoded once. Each model receives its own copy of that same original image and applies its own
preprocessing (composition: ResNet-50 resize + centre crop; GSM: 352x352 bilinear resize), so neither model sees
the other's resized or normalised tensor, and the decoded original is returned unchanged for display.
A failure in one model is recorded as that capability's error and does not stop the other.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from PIL import Image

from utils.image_utils import ImageSource, load_rgb_image


class _Predictor(Protocol):
    def predict(self, image: Image.Image) -> Any: ...


@dataclass
class FabricAnalysis:
    image: Image.Image                 # decoded original (RGB, EXIF-oriented), shared by both models
    composition: Any | None = None     # inference.composition.predict.PredictionResult
    composition_error: str | None = None
    gsm: Any | None = None             # inference.gsm.predict.GSMResult
    gsm_error: str | None = None


def _run(predictor: _Predictor | None, image: Image.Image, name: str) -> tuple[Any | None, str | None]:
    if predictor is None:
        return None, f"The {name} model is not available."
    try:
        return predictor.predict(image.copy()), None
    except Exception as exc:  # noqa: BLE001  (one model failing must not hide the other's result)
        return None, f"{type(exc).__name__}: {exc}"


def analyze_fabric(image: ImageSource, composition_predictor: _Predictor | None,
                   gsm_predictor: _Predictor | None) -> FabricAnalysis:
    """Decode ``image`` once and run both models on it. Raises ``InvalidImageError`` if it cannot be decoded."""
    original = load_rgb_image(image)
    composition, composition_error = _run(composition_predictor, original, "composition")
    gsm, gsm_error = _run(gsm_predictor, original, "GSM")
    return FabricAnalysis(original, composition, composition_error, gsm, gsm_error)
