import argparse
import os
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader

from src.config import (
    SEED, BATCH_SIZE, NUM_WORKERS, DEVICE, 
    TRAIN_CSV, COORDS_CSV, TRAIN_IMG_DIR, set_seed
)
from src.data.dataset import LumbarPatchDatasetMulti
from src.models.factory import build_model
from src.training.trainer import train_one_config

def main():
    parser = argparse.ArgumentParser(description="Train Lumbar Spine Classification Model")
    parser.add_argument("--model", type=str, default="resnet18", 
                        choices=["resnet18", "efficientnet_b0", "convnext_tiny", "vit_base"],
                        help="Model architecture to train")
    parser.add_argument("--epochs", type=int, default=8, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument("--dropout", type=float, default=0.3, help="Dropout rate")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE, help="Batch size")
    parser.add_argument("--output_dir", type=str, default="results", help="Directory to save checkpoints")
    parser.add_argument("--debug", action="store_true", help="Run with small subset for debugging")
    
    args = parser.parse_args()
    
    # Setup
    set_seed(SEED)
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Using device: {DEVICE}")

    # Load Data
    if not os.path.exists(TRAIN_CSV):
        raise FileNotFoundError(f"Training CSV not found at {TRAIN_CSV}. Please check src/config.py or set RSNA_DATA_DIR.")
        
    meta_df = pd.read_csv(TRAIN_CSV)
    coords_df = pd.read_csv(COORDS_CSV)
    
    # Merge coordinates
    # Note: This logic mimics the notebook's merge strategy
    # We assume TRAIN_CSV already has the necessary columns or we merge here if needed.
    # Based on notebook, we need to merge coordinates to get x,y for cropping.
    
    # Simple merge logic (adapted from notebook)
    # Ensure columns match what's expected in dataset.py
    if 'x' not in meta_df.columns or 'y' not in meta_df.columns:
        # Perform merge if x,y missing
        # This assumes common keys: study_id, series_id, instance_number, condition, level
        # Adjusting based on standard RSNA data structure
        meta_df = meta_df.merge(coords_df, on=['study_id', 'series_id', 'instance_number', 'condition', 'level'], how='inner')

    # Filter for valid images
    meta_df['dcm_path'] = meta_df.apply(
        lambda row: os.path.join(TRAIN_IMG_DIR, str(row['study_id']), str(row['series_id']), f"{row['instance_number']}.dcm"),
        axis=1
    )
    meta_df = meta_df[meta_df['dcm_path'].apply(os.path.exists)]
    
    if args.debug:
        print("DEBUG MODE: Using 100 samples.")
        meta_df = meta_df.iloc[:100]

    # Split Data
    studies = meta_df['study_id'].unique()
    np.random.shuffle(studies)
    n_train = int(0.8 * len(studies))
    train_ids = set(studies[:n_train])
    val_ids = set(studies[n_train:])
    
    train_df = meta_df[meta_df['study_id'].isin(train_ids)].reset_index(drop=True)
    val_df = meta_df[meta_df['study_id'].isin(val_ids)].reset_index(drop=True)
    
    print(f"Train samples: {len(train_df)}, Val samples: {len(val_df)}")
    
    # Datasets & Loaders
    train_ds = LumbarPatchDatasetMulti(train_df, augment=True)
    val_ds = LumbarPatchDatasetMulti(val_df, augment=False)
    
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    
    # Class Weights (Inverse Frequency)
    counts = train_df["severity_int"].value_counts().reindex([0,1,2]).fillna(0).values.astype(np.float32)
    cls_weights = (counts.sum() / (counts + 1e-6))
    cls_weights = cls_weights / cls_weights.min()
    cls_weights_tensor = torch.tensor(cls_weights, dtype=torch.float32, device=DEVICE)
    print(f"Class weights: {cls_weights}")
    
    criterion = nn.CrossEntropyLoss(weight=cls_weights_tensor)
    
    # Build Model
    model = build_model(args.model, dropout=args.dropout)
    
    # Train
    save_path = os.path.join(args.output_dir, f"best_{args.model}.pt")
    best_f1 = train_one_config(
        model, train_loader, val_loader, criterion, 
        lr=args.lr, weight_decay=args.weight_decay, 
        num_epochs=args.epochs, save_path=save_path
    )
    
    print(f"\nTraining Complete. Best Validation F1: {best_f1:.4f}")
    print(f"Model saved to: {save_path}")

if __name__ == "__main__":
    main()
