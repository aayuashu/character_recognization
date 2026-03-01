"""
Central configuration for the Nepali Handwritten Character Recognition project.
All paths, hyperparameters, and label mappings live here.
"""

import os
from pathlib import Path

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"
TEST_DIR = DATA_DIR / "test"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
BEST_MODEL_PATH = CHECKPOINT_DIR / "best_model.pth"
RESUME_CHECKPOINT_PATH = CHECKPOINT_DIR / "checkpoint.pth"
CLASS_NAMES_PATH = CHECKPOINT_DIR / "class_names.pth"

# Ensure directories exist
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────
# Training Hyperparameters
# ──────────────────────────────────────────────
IMAGE_SIZE = 224
BATCH_SIZE = 64
NUM_WORKERS = 4
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.05
EPOCHS = 15
PATIENCE = 8            # Early-stopping patience
GRAD_CLIP_NORM = 1.0
DROP_RATE = 0.2
MODEL_NAME = "vit_tiny_patch16_224"

# Scheduler
SCHEDULER_FACTOR = 0.5
SCHEDULER_PATIENCE = 3

# ──────────────────────────────────────────────
# Nepali Unicode Translation Map
# ──────────────────────────────────────────────
NEPALI_UNICODE = {
    # Consonants (Ka-Gya)
    "character_01_ka": "क",  "character_02_kha": "ख", "character_03_ga": "ग",
    "character_04_gha": "घ", "character_05_kna": "ङ",  "character_06_cha": "च",
    "character_07_chha": "छ","character_08_ja": "ज",  "character_09_jha": "झ",
    "character_10_yna": "ञ", "character_11_taa": "ट",  "character_12_thaa": "ठ",
    "character_13_daa": "ड", "character_14_dhaa": "ढ", "character_15_adna": "ण",
    "character_16_tabala": "त","character_17_tha": "थ","character_18_da": "द",
    "character_19_dha": "ध", "character_20_na": "न",  "character_21_pa": "प",
    "character_22_pha": "फ", "character_23_ba": "ब",  "character_24_bha": "भ",
    "character_25_ma": "म",  "character_26_yaw": "य", "character_27_ra": "र",
    "character_28_la": "ल",  "character_29_waw": "व", "character_30_motosaw": "श",
    "character_31_petchiryakha": "ष", "character_32_patalosaw": "स",
    "character_33_ha": "ह",  "character_34_chhya": "क्ष",
    "character_35_tra": "त्र", "character_36_gya": "ज्ञ",
    # Digits
    "digit_0": "०", "digit_1": "१", "digit_2": "२", "digit_3": "३",
    "digit_4": "४", "digit_5": "५", "digit_6": "६", "digit_7": "७",
    "digit_8": "८", "digit_9": "९",
    # Vowels
    "1_a": "अ",  "2_aa": "आ", "3_e": "इ",  "4_ee": "ई",
    "5_u": "उ",  "6_uu": "ऊ", "7_ru": "ऋ", "8_ye": "ए",
    "9_i": "ऐ",  "10_o": "ओ", "11_au": "औ",
    "12_am": "अं", "13_aha": "अः",
}
