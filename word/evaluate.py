#!/usr/bin/env python3
"""
Evaluate a trained model on the test (or validation) split.

Usage:
    python evaluate.py                        # evaluate on test split
    python evaluate.py --split val            # evaluate on val split
"""

import argparse
import torch
import torch.nn as nn

from config import TRAIN_DIR, VAL_DIR, TEST_DIR, BEST_MODEL_PATH, CLASS_NAMES_PATH
from src.transforms import get_val_transforms
from src.dataset import NepaliCharDataset
from src.model import build_model
from src.trainer import evaluate
from torch.utils.data import DataLoader
from config import BATCH_SIZE, NUM_WORKERS


def main():
    parser = argparse.ArgumentParser(description="Evaluate Nepali OCR model")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--model", type=str, default=str(BEST_MODEL_PATH))
    args = parser.parse_args()

    # Resolve split directory
    split_dir = str(VAL_DIR) if args.split == "val" else str(TEST_DIR)

    # Load class names
    class_names = torch.load(CLASS_NAMES_PATH, weights_only=False)
    print(f"Loaded {len(class_names)} classes")

    # Dataset & loader
    ds = NepaliCharDataset(split_dir, transform=get_val_transforms(), fixed_classes=class_names)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    print(f"Evaluating on {len(ds)} images from '{args.split}' split")

    # Model
    model, device = build_model(num_classes=len(class_names))
    model.load_state_dict(torch.load(args.model, map_location=device, weights_only=True))
    model.eval()

    criterion = nn.CrossEntropyLoss()
    avg_loss, accuracy = evaluate(model, loader, criterion, device)

    print(f"\n{args.split.upper()} Results:")
    print(f"  Loss:     {avg_loss:.4f}")
    print(f"  Accuracy: {accuracy:.2f}%")


if __name__ == "__main__":
    main()
