"""GSM (grams per square metre) estimate for a single fabric image.

Python:
    from inference.gsm.predict import GSMPredictor, predict_gsm
    predictor = GSMPredictor()                    # loads GSM_Fabric/Model/best_model (1).pt
    result = predictor.predict("fabric.jpg")      # path, bytes, file-like or PIL image
    result.gsm                                    # float, g/m²
    predict_gsm("fabric.jpg")                     # shortcut using a process-wide cached predictor

CLI:
    python -m inference.gsm.predict path/to/image.jpg [--checkpoint ...] [--device cpu|cuda] [--json]

This is an AI estimate from an EfficientNet-B3 image regressor, not a physical measurement. Its accuracy on
fabrics that were not in its training data is not established (about 62 g/m² mean absolute error on 8 unseen
fabrics in the earlier audit). The model gives no uncertainty estimate, so none is reported.

The old Flask app also computed hand-crafted texture features before every prediction; the PyTorch model never
used them, so they are not computed here. The feature code is kept in GSM_Fabric/extract_fabric_features.py and
GSM_Fabric/flask_app/extract_fabric_features.py for experiments. The CatBoost models are not served.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import GSM_CHECKPOINT  # noqa: E402
from inference.gsm.model import BACKBONE, GSMCheckpointError, build_gsm_model, load_gsm_checkpoint  # noqa: E402
from inference.gsm.preprocessing import IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE, preprocess_for_gsm  # noqa: E402
from utils.device import get_device  # noqa: E402
from utils.image_utils import ImageSource, InvalidImageError, load_rgb_image  # noqa: E402

__all__ = ["GSMPredictor", "GSMResult", "GSMCheckpointError", "GSMInferenceError", "InvalidImageError", "predict_gsm"]


class GSMInferenceError(RuntimeError):
    """The model ran but did not produce a usable (finite) GSM value."""


@dataclass
class GSMResult:
    gsm: float                 # estimated fabric weight in g/m² (raw model output, not rounded or clipped)
    unit: str = "g/m²"
    model: str = "EfficientNet-B3 GSM regressor"

    def to_dict(self) -> dict:
        return asdict(self)


class GSMPredictor:
    def __init__(self, checkpoint_path: str | Path = GSM_CHECKPOINT, device: str | torch.device | None = None):
        path = Path(checkpoint_path)
        self.checkpoint_path = path if path.is_absolute() else PROJECT_ROOT / path
        self.device = device if isinstance(device, torch.device) else get_device(device)
        ckpt = load_gsm_checkpoint(self.checkpoint_path)
        # gsm_regressor.pt records its preprocessing; best_model (1).pt does not, and was trained with the same values.
        self.img_size = int(ckpt.get("img_size", IMG_SIZE))
        self.mean = tuple(ckpt.get("imagenet_mean", IMAGENET_MEAN))
        self.std = tuple(ckpt.get("imagenet_std", IMAGENET_STD))
        if (self.img_size, self.mean, self.std) != (IMG_SIZE, IMAGENET_MEAN, IMAGENET_STD):
            raise GSMCheckpointError(
                f"Checkpoint preprocessing {self.img_size}/{self.mean}/{self.std} differs from the validated "
                f"{IMG_SIZE}/ImageNet pipeline")
        self.epoch = ckpt.get("epoch")
        self.val_mae = ckpt.get("val_mae")
        self.model = build_gsm_model(ckpt, self.device)

    @property
    def info(self) -> dict:
        return {"architecture": BACKBONE, "image_size": self.img_size, "normalisation": "ImageNet mean/std",
                "checkpoint": self.checkpoint_path.name, "device": str(self.device),
                "best_epoch": self.epoch}

    @torch.inference_mode()
    def predict(self, image: ImageSource) -> GSMResult:
        """Estimate the GSM of one image. Raises ``InvalidImageError`` or ``GSMInferenceError``."""
        img = load_rgb_image(image)
        x = preprocess_for_gsm(img, self.img_size, self.mean, self.std).to(self.device)
        # Full fp32 like the original CPU deployment: TF32 convolutions on Ampere+ GPUs shifted outputs by several
        # g/m² on out-of-distribution inputs. Scoped to this call, so the composition model is unaffected.
        with torch.backends.cudnn.flags(enabled=torch.backends.cudnn.enabled, allow_tf32=False):
            value = float(self.model(x).float().cpu().reshape(-1)[0])
        if not math.isfinite(value):
            raise GSMInferenceError(f"The GSM model returned a non-finite value ({value}).")
        return GSMResult(gsm=value)


_default: GSMPredictor | None = None
_lock = threading.Lock()


def predict_gsm(image: ImageSource, predictor: GSMPredictor | None = None) -> GSMResult:
    """Estimate GSM with ``predictor``, or with a default predictor loaded once per process."""
    global _default
    if predictor is None:
        with _lock:
            if _default is None:
                _default = GSMPredictor()
        predictor = _default
    return predictor.predict(image)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Estimate the GSM (g/m²) of a fabric image.")
    ap.add_argument("image", help="path to an image file")
    ap.add_argument("--checkpoint", default=str(GSM_CHECKPOINT))
    ap.add_argument("--device", default=None)
    ap.add_argument("--json", action="store_true", help="print the result as JSON")
    args = ap.parse_args(argv)
    try:
        result = GSMPredictor(args.checkpoint, args.device).predict(args.image)
    except (GSMCheckpointError, GSMInferenceError, InvalidImageError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(f"Estimated GSM: {result.gsm:.1f} g/m²  (AI estimate; verify with a physical measurement)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
