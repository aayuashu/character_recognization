#!/usr/bin/env python3
"""
Main training entry point.

Usage:
    python train.py
"""

import torch

from config import TRAIN_DIR, VAL_DIR, CLASS_NAMES_PATH
from src.utils import seed_everything, verify_splits
from src.transforms import get_train_transforms, get_val_transforms
from src.dataset import build_loaders
from src.model import build_model
from src.trainer import train


def main():
    seed_everything(42)

    # ── Verify data ─────────────────────────────
    print("Verifying dataset splits...")
    verify_splits({"Train": str(TRAIN_DIR), "Val": str(VAL_DIR)})

    # ── Data loaders ────────────────────────────
    train_loader, val_loader, class_names = build_loaders(
        train_dir=str(TRAIN_DIR),
        val_dir=str(VAL_DIR),
        train_transform=get_train_transforms(),
        val_transform=get_val_transforms(),
    )
    print(f"Classes: {len(class_names)} | Train images: {len(train_loader.dataset)}")

    # Save class names for inference
    torch.save(class_names, CLASS_NAMES_PATH)
    print(f"Class names saved to {CLASS_NAMES_PATH}")

    # ── Model ───────────────────────────────────
    model, device = build_model(num_classes=len(class_names))
    print(f"Model: ViT-Tiny on {device}")

    # ── Train ───────────────────────────────────
    history = train(model, train_loader, val_loader, device)

    print("\nTraining complete.")
    print(f"  Best val accuracy across epochs: {max(history['val_acc']):.2f}%")


if __name__ == "__main__":
    main()
