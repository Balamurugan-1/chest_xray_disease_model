"""Albumentations-based data augmentation pipelines.

Training applies geometric and photometric augmentation suited to chest
radiographs (which are roughly orientation-stable, so rotations/affine are kept
mild). Validation/inference use deterministic resize + center crop. Both
normalise with ImageNet statistics to match pretrained backbones.
"""

from __future__ import annotations

import albumentations as A
import numpy as np
from albumentations.pytorch import ToTensorV2

# ImageNet normalisation constants (RGB).
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_train_transforms(image_size: int = 224) -> A.Compose:
    """Augmentation pipeline for training.

    Args:
        image_size: Output square spatial resolution.

    Returns:
        An albumentations ``Compose`` returning a ``CxHxW`` float tensor.
    """
    return A.Compose(
        [
            A.RandomResizedCrop(
                size=(image_size, image_size),
                scale=(0.85, 1.0),
                ratio=(0.9, 1.1),
                p=1.0,
            ),
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=10, border_mode=0, p=0.5),
            A.Affine(
                translate_percent=(0.0, 0.05),
                scale=(0.95, 1.05),
                rotate=(-5, 5),
                p=0.3,
            ),
            A.RandomBrightnessContrast(
                brightness_limit=0.15,
                contrast_limit=0.15,
                p=0.5,
            ),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def build_val_transforms(image_size: int = 224) -> A.Compose:
    """Deterministic pipeline for validation/test/inference."""
    resize = int(round(image_size * 1.14))  # resize slightly larger, then crop
    return A.Compose(
        [
            A.Resize(height=resize, width=resize),
            A.CenterCrop(height=image_size, width=image_size),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def denormalize(image: np.ndarray) -> np.ndarray:
    """Invert ImageNet normalisation for visualisation.

    Args:
        image: ``HxWx3`` normalised array.

    Returns:
        ``HxWx3`` array in the [0, 1] range.
    """
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    return np.clip(image * std + mean, 0.0, 1.0)
