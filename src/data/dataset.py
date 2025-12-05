import cv2
import pydicom
import torch
import numpy as np
from torch.utils.data import Dataset
from pathlib import Path

from src.config import PATCH_SIZE, CONDITIONS, LEVELS
from src.data.transforms import crop_patch, heavy_augmentation, train_tf, eval_tf

def load_dicom(path):
    """Load DICOM file and return pixel array as float32."""
    ds = pydicom.dcmread(path)
    img = ds.pixel_array.astype(np.float32)
    return img

class LumbarPatchDatasetMulti(Dataset):
    """
    Multiclass (0/1/2) all-conditions, all-levels, patch-based dataset.
    Returns:
      x: 3x224x224
      cond_idx: long
      lvl_idx: long
      y: severity_int (0/1/2)
      study_id: str
    """
    def __init__(self, df_meta, augment=False):
        self.df = df_meta.reset_index(drop=True)
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        try:
            img = load_dicom(row["dcm_path"])
            patch = crop_patch(img, row["x"], row["y"], PATCH_SIZE)

            # normalize 0-255 and to [0,1]
            norm = cv2.normalize(
                patch,
                None,
                alpha=0,
                beta=255,
                norm_type=cv2.NORM_MINMAX,
                dtype=cv2.CV_8U
            ).astype(np.float32) / 255.0

            patch_3c = np.repeat(norm[..., None], 3, axis=-1).astype(np.float32)  # HxWx3

            if self.augment:
                # heavy aug for Severe (2), light flip for others
                if int(row["severity_int"]) == 2:
                    patch_3c = heavy_augmentation(patch_3c)
                else:
                    if np.random.rand() < 0.5:
                        patch_3c = np.flip(patch_3c, axis=1)
                        patch_3c = np.ascontiguousarray(patch_3c)

            tfm = train_tf if self.augment else eval_tf
            x = tfm(patch_3c)  # 3xHxW

            # condition index
            condition = row["condition"]
            cond_idx = CONDITIONS.index(condition)

            # level index 
            level = row["level"]
            if level not in LEVELS:
                lvl_norm = level.replace("_", "/")
                if lvl_norm in LEVELS:
                    level = lvl_norm
            lvl_idx = LEVELS.index(level)

            y = int(row["severity_int"])

            return (
                x,
                torch.tensor(cond_idx, dtype=torch.long),
                torch.tensor(lvl_idx, dtype=torch.long),
                torch.tensor(y, dtype=torch.long),
                row["study_id"],
            )
        except Exception as e:
            # Fallback for corrupted images or paths
            print(f"Error loading {row['dcm_path']}: {e}")
            # Return a dummy tensor or raise error depending on preference
            # Here we raise to be safe
            raise e
