import os
import torch
import numpy as np
import random
from pathlib import Path

# ---- Global Constants ----
SEED = 42
IMG_SIZE = 224
PATCH_SIZE = 224
BATCH_SIZE = 16
NUM_WORKERS = 0  # Set to 0 for Windows compatibility, increase for Linux if needed

# ---- Device Configuration ----
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---- Conditions & Labels ----
CONDITIONS = [
    "Spinal Canal Stenosis",
    "Left Neural Foraminal Narrowing",
    "Right Neural Foraminal Narrowing",
    "Left Subarticular Stenosis",
    "Right Subarticular Stenosis",
]

LEVELS = ["L1/L2", "L2/L3", "L3/L4", "L4/L5", "L5/S1"]

SEVERITY_MAP = {
    "Normal/Mild": 0,
    "Moderate": 1,
    "Severe": 2,
}

CLASS_NAMES = ["Normal/Mild", "Moderate", "Severe"]

# ---- Paths (Default) ----
# Can be overridden by environment variables
ROOT_DIR = os.environ.get("RSNA_DATA_DIR", r"D:\dl_datasets\dataset_subset\rsna_subset")
TRAIN_IMG_DIR = os.path.join(ROOT_DIR, "train_images")
TRAIN_CSV = os.path.join(ROOT_DIR, "train_subset.csv")
COORDS_CSV = os.path.join(ROOT_DIR, "train_label_coordinates_subset.csv")

def set_seed(seed=SEED):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
