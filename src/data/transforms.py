import numpy as np
import cv2
from torchvision import transforms

# Base transforms
train_tf = transforms.Compose([
    transforms.ToTensor(),  # HxWxC -> CxHxW, float [0,1]
])

eval_tf = transforms.Compose([
    transforms.ToTensor(),
])

def heavy_augmentation(img_3c):
    """
    Heavy aug for Severe cases (rotations + flip).
    img_3c: HxWx3 float32 [0,1]
    """
    aug_choices = ['rot90', 'rot180', 'rot270', 'flip', 'none']
    choice = np.random.choice(aug_choices)

    if choice == 'rot90':
        img_3c = np.rot90(img_3c, k=1, axes=(0, 1))
    elif choice == 'rot180':
        img_3c = np.rot90(img_3c, k=2, axes=(0, 1))
    elif choice == 'rot270':
        img_3c = np.rot90(img_3c, k=3, axes=(0, 1))
    elif choice == 'flip':
        img_3c = np.flip(img_3c, axis=1)

    img_3c = np.ascontiguousarray(img_3c)
    return img_3c

def crop_patch(img, x, y, patch_size):
    """
    Crop a square patch from the image centered at (x, y).
    """
    H, W = img.shape
    cx, cy = int(round(x)), int(round(y))
    half = patch_size // 2

    x0 = max(0, cx - half)
    x1 = min(W, cx + half)
    y0 = max(0, cy - half)
    y1 = min(H, cy + half)

    patch = img[y0:y1, x0:x1]
    if patch.shape[0] != patch_size or patch.shape[1] != patch_size:
        patch = cv2.resize(patch, (patch_size, patch_size), interpolation=cv2.INTER_AREA)
    return patch
