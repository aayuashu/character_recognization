# Nepali Handwritten Character Recognition

Vision Transformer (ViT-Tiny) model for recognizing **72 classes** of Nepali handwritten characters — consonants, vowels, digits, and matras.

## Project Structure

```
nepali-ocr/
├── config.py              # Paths, hyperparameters, Nepali Unicode map
├── train.py               # Training entry point
├── evaluate.py            # Evaluation on test/val split
├── predict.py             # Single-image CLI prediction
├── requirements.txt
├── data/                  # Dataset (train / val / test splits)
├── checkpoints/           # Saved weights & class names
└── src/
    ├── transforms.py      # UniversalStandardizer + augmentation pipelines
    ├── dataset.py         # NepaliCharDataset + DataLoader factory
    ├── model.py           # ViT model builder (timm)
    ├── trainer.py         # Training loop, validation, checkpointing
    ├── inference.py       # Preprocessing + prediction logic
    └── utils.py           # Seeding, split verification
```

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare data

Place your dataset so the directory looks like:

```
data/
├── train/
│   ├── consonants/
│   │   ├── character_01_ka/
│   │   │   ├── img_001.png
│   │   │   └── ...
│   │   └── ...
│   ├── digits/
│   └── vowels/
├── val/
│   └── (same structure)
└── test/
    └── (same structure)
```

### 3. Train

```bash
python train.py
```

Training automatically:
- Saves the best model to `checkpoints/best_model.pth`
- Saves a resumable checkpoint to `checkpoints/checkpoint.pth`
- Saves ordered class names to `checkpoints/class_names.pth`
- Uses early stopping (patience = 8) and LR scheduling

### 4. Evaluate

```bash
python evaluate.py               # on test split
python evaluate.py --split val   # on validation split
```

### 5. Predict a single image

```bash
python predict.py path/to/image.png
```

## Configuration

All hyperparameters and paths are in `config.py`. Key settings:

| Parameter | Default |
|---|---|
| Model | `vit_tiny_patch16_224` |
| Image size | 224 × 224 |
| Batch size | 64 |
| Learning rate | 1e-4 |
| Epochs | 15 |
| Early stopping | 8 epochs |
| Dropout | 0.2 |

## Model

**ViT-Tiny** (patch size 16) via [timm](https://github.com/huggingface/pytorch-image-models), pretrained on ImageNet, fine-tuned on the Nepali character dataset.

## Preprocessing

`UniversalStandardizer` normalizes all images to **white text on black background**, handling:
- Consonants/digits (already white-on-black)
- Matras (black-on-white → inverted)
- External photos (auto-detected and inverted)
