"""
Single-image inference with smart preprocessing and Nepali Unicode output.
"""

import numpy as np
import cv2
import torch
from PIL import Image
from torchvision import transforms

from config import IMAGE_SIZE, NEPALI_UNICODE
from src.transforms import UniversalStandardizer


# ──────────────────────────────────────────────
# Smart Preprocessor (tight crop + center)
# ──────────────────────────────────────────────
def preprocess_image(pil_img):
    """Clean an input image: binarize, crop, and center on a 224×224 canvas."""
    gray = np.array(pil_img.convert("L"))

    # Invert if background is white
    if np.mean(gray) > 127:
        gray = cv2.bitwise_not(gray)

    _, binary = cv2.threshold(gray, 60, 255, cv2.THRESH_BINARY)

    # Morphological close to remove small noise
    kernel = np.ones((3, 3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    # Tight crop around ink
    coords = np.column_stack(np.where(binary > 0))
    if coords.size > 0:
        y0, x0 = coords.min(axis=0)
        y1, x1 = coords.max(axis=0)
        binary = binary[y0 : y1 + 1, x0 : x1 + 1]

    # Scale character to ~200 px then center in 224×224
    h, w = binary.shape
    scale = 200 / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    binary = cv2.resize(binary, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

    canvas = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    y_off = (IMAGE_SIZE - new_h) // 2
    x_off = (IMAGE_SIZE - new_w) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = binary

    return Image.fromarray(canvas)


# ──────────────────────────────────────────────
# Inference transform (matches validation)
# ──────────────────────────────────────────────
_inference_transform = transforms.Compose([
    UniversalStandardizer(),
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize([0.5] * 3, [0.5] * 3),
])


def predict(model, image_path, class_names, device, top_k=5):
    """Predict a single image.

    Returns
    -------
    dict with keys: ``label``, ``nepali``, ``confidence``, ``top_k``
    """
    raw = Image.open(image_path).convert("RGB")
    processed = preprocess_image(raw)

    tensor = _inference_transform(processed).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.nn.functional.softmax(logits, dim=1)
        confs, idxs = torch.topk(probs, top_k)

    label = class_names[idxs[0][0].item()]
    confidence = confs[0][0].item()

    # Structural override: if model picks a matra when ink exists on left half
    arr = np.array(processed)
    if label == "1_a" or "ा" in NEPALI_UNICODE.get(label, ""):
        left_half = arr[:, : arr.shape[1] // 2]
        ink_density = np.sum(left_half > 0) / left_half.size
        if ink_density > 0.05:
            for i in range(1, top_k):
                candidate = class_names[idxs[0][i].item()]
                if "character" in candidate:
                    label = candidate
                    confidence = confs[0][i].item()
                    break

    nepali_char = NEPALI_UNICODE.get(label, label)

    top_k_results = [
        {
            "label": class_names[idxs[0][i].item()],
            "nepali": NEPALI_UNICODE.get(class_names[idxs[0][i].item()], ""),
            "confidence": confs[0][i].item(),
        }
        for i in range(top_k)
    ]

    return {
        "label": label,
        "nepali": nepali_char,
        "confidence": confidence,
        "top_k": top_k_results,
    }
