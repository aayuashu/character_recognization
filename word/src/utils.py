"""
Utility helpers: seeding, split verification, etc.
"""

import os
import random
import numpy as np
import torch


def seed_everything(seed: int = 42):
    """Set deterministic seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def verify_splits(split_dict: dict[str, str]):
    """Print category / character counts for each data split.

    Parameters
    ----------
    split_dict : dict
        Mapping of split name → directory path, e.g.
        ``{"Train": "data/train", "Val": "data/val"}``.
    """
    for name, path in split_dict.items():
        if not os.path.exists(path):
            print(f"  {name}: path does not exist ({path})")
            continue

        total_chars = 0
        categories = [
            d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))
        ]
        for cat in categories:
            cat_path = os.path.join(path, cat)
            chars = [
                d for d in os.listdir(cat_path)
                if os.path.isdir(os.path.join(cat_path, d))
            ]
            total_chars += len(chars)

        print(f"  {name}: {len(categories)} categories, {total_chars} character folders")
