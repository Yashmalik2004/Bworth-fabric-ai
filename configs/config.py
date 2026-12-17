"""Central configuration for the BWorth fabric-composition pipeline.

All paths are resolved relative to the project root so scripts work no matter
which directory they are launched from. Hyperparameters live in
``CompositionConfig`` and can be overridden from the command line by
``training/composition/train.py``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_ROOT = PROJECT_ROOT / "datasets" / "compositions" / "CottonFabricImageBD"
ORIGINAL_DIR = DATASET_ROOT / "Original"
AUGMENTED_DIR = DATASET_ROOT / "Augmented"

PROCESSED_DIR = PROJECT_ROOT / "processed" / "composition"
MODELS_DIR = PROJECT_ROOT / "models" / "composition"
EVALUATION_DIR = PROJECT_ROOT / "evaluation" / "composition"
IMAGES_DIR = PROJECT_ROOT / "images"

DEFAULT_CHECKPOINT = MODELS_DIR / "best_model.pth"

# GSM (fabric weight) regressor from the integrated GSM_Fabric project. This is the checkpoint the original
# Flask app served; GSM_Fabric/Model/gsm_regressor.pt holds identical weights plus preprocessing metadata.
GSM_MODEL_DIR = PROJECT_ROOT / "GSM_Fabric" / "Model"
GSM_CHECKPOINT = GSM_MODEL_DIR / "best_model (1).pt"

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# ImageNet statistics: required because the backbone is ImageNet-pretrained.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def class_sort_key(name: str) -> int:
    """Sort '30cotton' < '53cotton' < '99cotton' numerically, not lexically."""
    digits = "".join(ch for ch in name if ch.isdigit())
    return int(digits) if digits else 10**9


def cotton_label(class_name: str) -> str:
    """Human-readable label, e.g. '65cotton' -> '65% cotton'."""
    digits = "".join(ch for ch in class_name if ch.isdigit())
    return f"{digits}% cotton" if digits else class_name


# Four broad cotton bands (Phase 2 experiment). Order defines class indices.
BAND_DEFINITIONS: dict[str, tuple[str, tuple[str, ...]]] = {
    "low_cotton": ("Low cotton (30-40%)", ("30cotton", "40cotton")),
    "medium_cotton": ("Medium cotton (50-66%)",
                      ("50cotton", "53cotton", "58cotton", "60cotton", "63cotton", "65cotton", "66cotton")),
    "high_cotton": ("High cotton (80-95%)", ("80cotton", "95cotton")),
    "very_high_cotton": ("Very high cotton (98-99%)", ("98cotton", "99cotton")),
}
FINE_TO_BAND = {fine: band for band, (_, fines) in BAND_DEFINITIONS.items() for fine in fines}
LABEL_SCHEMES = ("fine13", "band4")


def display_label(class_name: str) -> str:
    """Display name for either scheme: '65cotton' -> '65% cotton', 'low_cotton' -> 'Low cotton (30-40%)'."""
    if class_name in BAND_DEFINITIONS:
        return BAND_DEFINITIONS[class_name][0]
    return cotton_label(class_name)


@dataclass
class CompositionConfig:
    # Data
    data_dir: str = str(ORIGINAL_DIR)
    split_strategy: str = "group"  # "group" (swatch-aware) or "random" (per image)
    val_fraction: float = 0.15
    test_fraction: float = 0.15
    seed: int = 42
    # Swatch grouping (only used when split_strategy == "group")
    group_distance_threshold: float = 0.35
    group_min_groups_per_class: int = 3

    # Preprocessing (saved inside the checkpoint and reused at inference)
    image_size: int = 320
    resize_size: int = 366
    mean: tuple = IMAGENET_MEAN
    std: tuple = IMAGENET_STD

    # Labels and augmentation
    label_scheme: str = "fine13"   # "fine13" (13 cotton %) or "band4" (4 cotton bands)
    color_aug: str = "standard"    # "standard" or "strong" (large hue/saturation jitter + random grayscale)

    # Model
    architecture: str = "resnet50"
    pretrained: bool = True
    dropout: float = 0.3

    # Optimisation (defaults sized for a ~4 GB laptop GPU)
    epochs: int = 30
    batch_size: int = 16
    lr_head: float = 1e-3
    lr_backbone: float = 1e-4
    weight_decay: float = 1e-4
    label_smoothing: float = 0.1
    class_weighted_loss: bool = True
    amp: bool = True
    num_workers: int = 2  # each Windows worker re-imports torch; keep low on 16 GB RAM
    early_stopping_patience: int = 8

    # Outputs
    run_name: str = "resnet50_group_split"
    checkpoint_path: str = str(DEFAULT_CHECKPOINT)
    output_dir: str = str(EVALUATION_DIR)
    splits_path: str = field(default="")

    def __post_init__(self) -> None:
        if not self.splits_path:
            self.splits_path = str(PROCESSED_DIR / f"splits_{self.split_strategy}.csv")

    def preprocessing(self) -> dict:
        """The exact evaluation-time preprocessing, stored with the checkpoint."""
        return {
            "resize_size": self.resize_size,
            "image_size": self.image_size,
            "mean": list(self.mean),
            "std": list(self.std),
        }

    def to_dict(self) -> dict:
        d = asdict(self)
        d["mean"] = list(self.mean)
        d["std"] = list(self.std)
        return d


# Models offered in the Streamlit app. The first entry is the default.
# "metrics" = held-out test metrics on the swatch-corrected v2 split (comparable across models);
# "cv_config" = the matching configuration in the 5-fold swatch-grouped cross-validation.
APP_SAMPLE_SPLITS = PROCESSED_DIR / "splits_group_v2.csv"
APP_MODELS: dict[str, dict] = {
    "baseline13": {
        "title": "13-class baseline",
        "badge": "BASELINE",
        "checkpoint": DEFAULT_CHECKPOINT,
        "metrics": EVALUATION_DIR / "baseline13_on_v2" / "metrics_test.json",
        "cv_config": "fine13_standard",
        "description": "Predicts one of 13 cotton percentages (30-99 %). Original Phase-1 model.",
    },
    "band4": {
        "title": "4-class experimental",
        "badge": "EXPERIMENTAL",
        "checkpoint": MODELS_DIR / "band4_strong.pth",
        "metrics": EVALUATION_DIR / "band4_strong_v2" / "metrics_test.json",
        "cv_config": "band4_strong",
        "description": "Predicts one of 4 cotton bands: low (30-40 %), medium (50-66 %), high (80-95 %), "
                       "very high (98-99 %). Trained with strong colour augmentation.",
    },
}
