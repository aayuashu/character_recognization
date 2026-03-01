#!/usr/bin/env python3
"""
Predict a single image from the command line.

Usage:
    python predict.py path/to/image.png
"""

import argparse
import torch

from config import BEST_MODEL_PATH, CLASS_NAMES_PATH
from src.model import build_model
from src.inference import predict


def main():
    parser = argparse.ArgumentParser(description="Predict a Nepali character from an image")
    parser.add_argument("image", type=str, help="Path to input image")
    parser.add_argument("--model", type=str, default=str(BEST_MODEL_PATH))
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    # Load class names
    class_names = torch.load(CLASS_NAMES_PATH, weights_only=False)

    # Build & load model
    model, device = build_model(num_classes=len(class_names))
    model.load_state_dict(torch.load(args.model, map_location=device, weights_only=True))

    # Predict
    result = predict(model, args.image, class_names, device, top_k=args.top_k)

    print(f"\nPrediction: {result['nepali']}  ({result['label']})")
    print(f"Confidence: {result['confidence'] * 100:.2f}%")
    print(f"\nTop-{args.top_k}:")
    for i, r in enumerate(result["top_k"], 1):
        print(f"  {i}. {r['nepali'] or r['label']:>4s}  {r['confidence']*100:5.2f}%  ({r['label']})")


if __name__ == "__main__":
    main()
