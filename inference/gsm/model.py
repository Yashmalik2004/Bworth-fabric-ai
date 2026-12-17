"""EfficientNet-B3 GSM regressor: architecture and checkpoint loading.

The architecture is copied from the original GSM project (GSM_Fabric/flask_app/app.py and the Colab notebook
GSM_Fabric/train/GSM_Micro_Image_Pipeline_Colab.ipynb): a timm ``efficientnet_b3`` backbone with global average
pooling (1536 features) followed by ``Dropout(0.2) -> Linear(1536, 1)``. The network outputs GSM in g/m² directly;
there is no target scaling or log transform to undo.

Difference from the Flask app: weights are loaded with ``strict=True``. The Flask app used ``strict=False``, which
would silently run a partly random network if the checkpoint and architecture ever disagreed. The shipped
checkpoint matches the architecture exactly (0 missing / 0 unexpected keys), so the loaded weights are identical.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

BACKBONE = "efficientnet_b3"


class GSMCheckpointError(RuntimeError):
    """The GSM checkpoint is missing, unreadable or does not match the architecture."""


class EfficientNetGSMPredictor(nn.Module):
    """EfficientNet-B3 backbone + linear regression head (outputs GSM in g/m²)."""

    def __init__(self, backbone_name: str = BACKBONE):
        super().__init__()
        import timm  # imported lazily so the rest of the project does not require timm

        self.backbone = timm.create_model(backbone_name, pretrained=False, num_classes=0, global_pool="avg")
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(self.backbone.num_features, 1))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(images)).squeeze(-1)


def load_gsm_checkpoint(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        raise GSMCheckpointError(f"GSM model checkpoint not found: {path}")
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:  # noqa: BLE001
        raise GSMCheckpointError(f"Could not read GSM checkpoint {path}: {exc}") from exc
    if not isinstance(ckpt, dict) or not isinstance(ckpt.get("model_state"), dict):
        raise GSMCheckpointError(f"{path} does not contain a 'model_state' dict")
    return ckpt


def build_gsm_model(ckpt: dict, device: torch.device) -> EfficientNetGSMPredictor:
    backbone = ckpt.get("backbone", BACKBONE)
    if backbone != BACKBONE:
        raise GSMCheckpointError(f"Unsupported GSM backbone {backbone!r} (expected {BACKBONE!r})")
    model = EfficientNetGSMPredictor(backbone)
    try:
        model.load_state_dict(ckpt["model_state"], strict=True)
    except RuntimeError as exc:
        raise GSMCheckpointError(f"GSM checkpoint weights do not match the EfficientNet-B3 architecture: {exc}") from exc
    return model.to(device).eval()
