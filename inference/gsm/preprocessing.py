"""Preprocessing for the GSM regressor: identical to the original Flask app and the Colab validation transform.

Original pipeline (GSM_Fabric/flask_app/app.py::predict_gsm_pytorch; notebook ``val_aug_torch``):
    cv2.imread -> BGR->RGB -> cv2.resize to 352x352 (bilinear, aspect ratio NOT preserved)
    -> /255 -> ImageNet mean/std normalisation -> CHW float tensor

Here the image arrives as a decoded RGB PIL image (``utils.image_utils.load_rgb_image``: EXIF orientation applied,
alpha dropped, as ``cv2.imread`` also does), so the cv2 decode step is replaced by a numpy view of that image.
Everything after decoding is the same code path. This preprocessing is separate from the composition model's
(ResNet-50, resize + centre crop to 224/320), and the input image is never modified.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
from PIL import Image

IMG_SIZE = 352
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def preprocess_for_gsm(image: Image.Image, img_size: int = IMG_SIZE,
                       mean=IMAGENET_MEAN, std=IMAGENET_STD) -> torch.Tensor:
    """RGB PIL image -> normalised (1, 3, img_size, img_size) float32 tensor. Does not modify ``image``."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)          # new array; the PIL image is untouched
    resized = cv2.resize(rgb, (img_size, img_size))                  # cv2 default: INTER_LINEAR (as in Flask/Colab)
    x = torch.from_numpy(resized.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    m = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
    s = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
    return (x - m) / s
