"""
Dataset and DataLoader utilities for Nepali handwritten characters.
"""

import os
import random

from PIL import Image
from torch.utils.data import Dataset, DataLoader

from config import BATCH_SIZE, NUM_WORKERS


# ──────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────
class NepaliCharDataset(Dataset):
    """Loads images from a category/character nested directory structure.

    Expected layout::

        root_dir/
          category_A/
            character_01_ka/
              img_001.png
              ...
            character_02_kha/
              ...
          category_B/
            ...

    Parameters
    ----------
    root_dir : str | Path
        Top-level split directory (e.g. ``data/train``).
    transform : callable, optional
        Torchvision transform pipeline.
    fixed_classes : list[str], optional
        If provided, use this ordered class list (ensures label consistency
        between train / val / test splits).
    """

    def __init__(self, root_dir, transform=None, fixed_classes=None):
        self.transform = transform
        self.samples: list[tuple[str, int]] = []

        # Discover all character folders (one level below each category)
        char_paths: list[str] = []
        for category in sorted(os.listdir(root_dir)):
            cat_path = os.path.join(root_dir, category)
            if not os.path.isdir(cat_path):
                continue
            for char_folder in sorted(os.listdir(cat_path)):
                char_path = os.path.join(cat_path, char_folder)
                if os.path.isdir(char_path):
                    char_paths.append(char_path)

        char_paths.sort()
        self.classes = [os.path.basename(p) for p in char_paths]

        # Build class → index mapping
        if fixed_classes:
            self.class_to_idx = {cls: i for i, cls in enumerate(fixed_classes)}
        else:
            self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}

        # Collect image paths
        for char_path in char_paths:
            cls_name = os.path.basename(char_path)
            if cls_name not in self.class_to_idx:
                continue
            target = self.class_to_idx[cls_name]
            for img_file in os.listdir(char_path):
                if img_file.lower().endswith((".png", ".jpg", ".jpeg")):
                    self.samples.append((os.path.join(char_path, img_file), target))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, target = self.samples[index]
        try:
            img = Image.open(path).convert("RGB")
            if self.transform:
                img = self.transform(img)
            return img, target
        except Exception:
            # Fallback for corrupt images
            new_index = random.randint(0, len(self.samples) - 1)
            return self.__getitem__(new_index)


# ──────────────────────────────────────────────
# DataLoader Factory
# ──────────────────────────────────────────────
def build_loaders(train_dir, val_dir, train_transform, val_transform, fixed_classes=None):
    """Create train and validation DataLoaders.

    Returns
    -------
    train_loader, val_loader, train_dataset.classes
    """
    train_ds = NepaliCharDataset(train_dir, transform=train_transform)
    val_ds = NepaliCharDataset(
        val_dir, transform=val_transform, fixed_classes=fixed_classes or train_ds.classes
    )

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True,
    )
    return train_loader, val_loader, train_ds.classes
