import argparse
import os
import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix

from src.config import (
    SEED, BATCH_SIZE, NUM_WORKERS, DEVICE, 
    TRAIN_CSV, COORDS_CSV, TRAIN_IMG_DIR, set_seed
)
from src.data.dataset import LumbarPatchDatasetMulti
from src.models.factory import build_model
from src.training.trainer import run_epoch_model

def main():
    parser = argparse.ArgumentParser(description="Evaluate Lumbar Spine Classification Model")
    parser.add_argument("--model", type=str, required=True, 
                        choices=["resnet18", "efficientnet_b0", "convnext_tiny", "vit_base"],
                        help="Model architecture")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained checkpoint (.pt)")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE, help="Batch size")
    
    args = parser.parse_args()
    
    # Setup
    set_seed(SEED)
    print(f"Using device: {DEVICE}")

    # Load Data (Test Split)
    # Reusing the split logic from train.py for consistency
    # In a real scenario, we'd save the split indices or use a separate test.csv
    if not os.path.exists(TRAIN_CSV):
        raise FileNotFoundError(f"Training CSV not found at {TRAIN_CSV}")
        
    meta_df = pd.read_csv(TRAIN_CSV)
    coords_df = pd.read_csv(COORDS_CSV)
    
    if 'x' not in meta_df.columns:
        meta_df = meta_df.merge(coords_df, on=['study_id', 'series_id', 'instance_number', 'condition', 'level'], how='inner')

    meta_df['dcm_path'] = meta_df.apply(
        lambda row: os.path.join(TRAIN_IMG_DIR, str(row['study_id']), str(row['series_id']), f"{row['instance_number']}.dcm"),
        axis=1
    )
    meta_df = meta_df[meta_df['dcm_path'].apply(os.path.exists)]
    
    studies = meta_df['study_id'].unique()
    np.random.shuffle(studies)
    n_train = int(0.8 * len(studies))
    test_ids = set(studies[n_train:]) # Using val set as test for this demo since we don't have separate test
    
    test_df = meta_df[meta_df['study_id'].isin(test_ids)].reset_index(drop=True)
    print(f"Test samples: {len(test_df)}")
    
    test_ds = LumbarPatchDatasetMulti(test_df, augment=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    
    # Build Model
    model = build_model(args.model)
    
    # Load Checkpoint
    print(f"Loading checkpoint from {args.checkpoint}...")
    state_dict = torch.load(args.checkpoint, map_location=DEVICE)
    model.load_state_dict(state_dict)
    
    # Evaluate
    criterion = torch.nn.CrossEntropyLoss() # No weights for eval usually, or same as train
    loss, acc, f1 = run_epoch_model(model, test_loader, criterion, train=False)
    
    print(f"\nEvaluation Results:")
    print(f"Loss: {loss:.4f}")
    print(f"Accuracy: {acc:.4f}")
    print(f"Macro F1: {f1:.4f}")

if __name__ == "__main__":
    main()
