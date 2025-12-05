import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import f1_score
from src.config import DEVICE

def run_epoch_model(model, loader, criterion, optimizer=None, train=True):
    if train:
        model.train()
    else:
        model.eval()

    total, correct, total_loss = 0, 0, 0.0
    all_preds, all_tgts = [], []

    for batch in loader:
        # Unpack batch (dataset returns 5 items)
        x, cond_ids, lvl_ids, y, _ = batch
        
        x        = x.to(DEVICE, non_blocking=True)
        cond_ids = cond_ids.to(DEVICE, non_blocking=True)
        lvl_ids  = lvl_ids.to(DEVICE, non_blocking=True)
        y        = y.to(DEVICE, non_blocking=True)

        with torch.set_grad_enabled(train):
            # Forward pass
            # ResNetBaseline only takes x, others take metadata
            if hasattr(model, 'backbone') and isinstance(model, (nn.Module)): 
                # Check if model accepts metadata args by inspecting signature or try/except
                # Simpler: All our custom models have forward(x, cond_ids, lvl_ids) 
                # EXCEPT ResNetBaseline which ignores them if passed as kwargs, 
                # but we defined ResNetBaseline.forward to take them as optional args.
                logits = model(x, cond_ids, lvl_ids)
            else:
                logits = model(x)
            
            loss = criterion(logits, y)
            
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        bs = y.size(0)
        total      += bs
        total_loss += loss.item() * bs

        preds = logits.argmax(1)
        correct += (preds == y).sum().item()

        all_preds.append(preds.detach().cpu().numpy())
        all_tgts.append(y.detach().cpu().numpy())

    avg_loss = total_loss / max(total, 1)
    acc      = correct / max(total, 1)

    all_preds = np.concatenate(all_preds) if all_preds else np.array([])
    all_tgts  = np.concatenate(all_tgts)  if all_tgts else np.array([])
    f1_macro  = f1_score(all_tgts, all_preds, average="macro") if all_tgts.size else 0.0

    return avg_loss, acc, f1_macro

def train_one_config(model, train_loader, val_loader, criterion, lr, weight_decay, num_epochs=8, save_path="best_model.pt"):
    """
    Train a model for a fixed number of epochs.
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
        verbose=True
    )

    best_val_f1 = -1.0

    for epoch in range(1, num_epochs + 1):
        tr_loss, tr_acc, tr_f1 = run_epoch_model(model, train_loader, criterion, optimizer=optimizer, train=True)
        vl_loss, vl_acc, vl_f1 = run_epoch_model(model, val_loader, criterion, optimizer=None, train=False)

        scheduler.step(vl_f1)

        print(f"Epoch {epoch:02d} | "
              f"train loss {tr_loss:.4f} acc {tr_acc:.3f} f1 {tr_f1:.3f} | "
              f"val loss {vl_loss:.4f} acc {vl_acc:.3f} f1 {vl_f1:.3f}")

        if vl_f1 > best_val_f1:
            best_val_f1 = vl_f1
            torch.save(model.state_dict(), save_path)
            print(f"   ✓ new best val F1={best_val_f1:.4f} saved to {save_path}")

    return best_val_f1
