"""
Image transforms and preprocessing pipelines.

- UniversalStandardizer: ensures white-on-black for all image types.
- get_train_transforms / get_val_transforms: augmentation pipelines.
"""

import numpy as np
from PIL import ImageOps
from torchvision import transforms

from config import IMAGE_SIZE


# ──────────────────────────────────────────────
# Universal Standardizer
# ──────────────────────────────────────────────
class UniversalStandardizer:
    """Ensure every image becomes white text on a black background.

    Works for:
    - Consonants / digits  (already white-on-black → no change)
    - Matras               (black-on-white → inverts)
    - External photos      (messy → inverts if background is light)
    """

    def __call__(self, img):
        gray = img.convert("L")
        if np.array(gray).mean() > 120:
            return ImageOps.invert(img)
        return img


# ──────────────────────────────────────────────
# Training Augmentation Pipeline
# ──────────────────────────────────────────────
def get_train_transforms():
    return transforms.Compose([
        UniversalStandardizer(),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomRotation(10),
        transforms.RandomAffine(degrees=0, translate=(0.08, 0.08), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.25, contrast=0.25),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3),
    ])


# ──────────────────────────────────────────────
# Validation / Test Pipeline (no augmentation)
# ──────────────────────────────────────────────
def get_val_transforms():
    return transforms.Compose([
        UniversalStandardizer(),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3),
    ])
