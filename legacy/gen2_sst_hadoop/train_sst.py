"""
train_sst.py — Two-phase training for the Self-Supervised Tabular Transformer.

Phase 1 – Self-Supervised Pre-training
  • Train ONLY on BENIGN traffic (no labels needed)
  • Task: predict masked feature values (15% random masking)
  • Loss: MSE on masked positions

Phase 2 – Supervised Fine-tuning
  • Freeze Transformer encoder (optional)
  • Add classification head → 15-class CrossEntropy
  • Optionally balance classes via WeightedRandomSampler

Usage:
    python src/train_sst.py --mode pretrain
    python src/train_sst.py --mode finetune --pretrain_ckpt models/sst_pretrained.pth
    python src/train_sst.py --mode both                # run both sequentially

Note: CIC-IDS-2018 Parquet files must exist at CICIDS2018_PARQUET_DIR.
      See README.md → "Downloading CIC-IDS-2018" for setup steps.
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import pickle
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler, random_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, f1_score
from tqdm import tqdm

from src.config import (
    CICIDS2018_PARQUET_DIR, CICIDS2018_FEATURES, CICIDS2018_CLASS_LABELS,
    SST_CONFIG, DEVICE, SEED, MODELS_DIR,
    SST_MODEL_PATH, SST_SCALER_PATH,
)
from src.models import SSTTransformer, build_sst
from src.dataset import CICFlowDataset, get_class_weights

torch.manual_seed(SEED)
np.random.seed(SEED)

PRETRAIN_CKPT = os.path.join(MODELS_DIR, "sst_pretrained.pth")


# ─── Learning-rate Schedule ───────────────────────────────────────────────────

def get_cosine_schedule(optimizer, num_warmup_steps, num_training_steps):
    """Linear warmup → cosine decay scheduler."""
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / \
                   float(max(1, num_training_steps - num_warmup_steps))
        return max(0.0, 0.5 * (1.0 + np.cos(np.pi * progress)))
    from torch.optim.lr_scheduler import LambdaLR
    return LambdaLR(optimizer, lr_lambda)


# ─── Phase 1: Pre-training ────────────────────────────────────────────────────

def pretrain(args, model: SSTTransformer, scaler: StandardScaler) -> None:
    """
    Train the Transformer encoder + reconstruction head on benign-only data.
    This teaches the model what "normal" traffic looks like without any labels.
    """
    print("\n[train_sst] ══ Phase 1: Self-Supervised Pre-training ══")

    ds = CICFlowDataset(CICIDS2018_PARQUET_DIR, scaler=scaler,
                        benign_only=True)
    loader = DataLoader(ds, batch_size=args.batch_size,
                        shuffle=True, num_workers=args.num_workers,
                        pin_memory=True, drop_last=True)

    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=args.lr, weight_decay=args.weight_decay)
    total_steps  = args.pretrain_epochs * len(loader)
    scheduler    = get_cosine_schedule(optimizer, args.warmup_steps, total_steps)

    best_loss = float('inf')

    for epoch in range(args.pretrain_epochs):
        model.train()
        epoch_loss = 0.0

        for x_batch, _ in tqdm(loader, desc=f"Pretrain Epoch {epoch+1}"):
            x_batch = x_batch.to(DEVICE)
            optimizer.zero_grad()
            _, _, loss = model.pretrain_forward(x_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            epoch_loss += loss.item()

        avg = epoch_loss / len(loader)
        lr  = optimizer.param_groups[0]['lr']
        print(f"  Epoch {epoch+1:3d}/{args.pretrain_epochs} | "
              f"Recon Loss: {avg:.6f} | LR: {lr:.2e}")

        if avg < best_loss:
            best_loss = avg
            torch.save(model.state_dict(), PRETRAIN_CKPT)
            print(f"  ✅ Saved pre-trained checkpoint (loss={avg:.6f})")

    print(f"[train_sst] Pre-training complete. Best recon loss: {best_loss:.6f}")


# ─── Phase 2: Fine-tuning ────────────────────────────────────────────────────

def finetune(args, model: SSTTransformer, scaler: StandardScaler) -> None:
    """
    Load pre-trained weights and fine-tune with labelled data.
    Optionally freeze Transformer encoder to only train the classification head.
    """
    print("\n[train_sst] ══ Phase 2: Supervised Fine-tuning ══")

    if args.pretrain_ckpt and os.path.isfile(args.pretrain_ckpt):
        model.load_state_dict(torch.load(args.pretrain_ckpt, map_location=DEVICE))
        print(f"[train_sst] Loaded pre-trained weights from {args.pretrain_ckpt}")
    else:
        print("[train_sst] WARNING: No pre-trained checkpoint found — fine-tuning from scratch.")

    if args.freeze_encoder:
        for name, p in model.named_parameters():
            if 'classifier' not in name:
                p.requires_grad_(False)
        print("[train_sst] Encoder frozen — only training classification head.")

    full_ds = CICFlowDataset(CICIDS2018_PARQUET_DIR, scaler=scaler,
                              benign_only=False)
    n_val   = int(0.15 * len(full_ds))
    n_train = len(full_ds) - n_val
    train_ds, val_ds = random_split(
        full_ds, [n_train, n_val],
        generator=torch.Generator().manual_seed(SEED))

    # Weighted sampling for class imbalance
    class_w  = get_class_weights(full_ds, num_classes=SST_CONFIG["num_classes"])
    tr_labels = [full_ds.labels[i].item() for i in train_ds.indices]
    samp_w    = [class_w[l] for l in tr_labels]
    sampler   = WeightedRandomSampler(samp_w, len(samp_w), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              sampler=sampler, num_workers=args.num_workers,
                              pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, num_workers=args.num_workers,
                              pin_memory=True)

    criterion = nn.CrossEntropyLoss(weight=class_w.to(DEVICE))
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr / 10, weight_decay=args.weight_decay)
    total_steps = args.finetune_epochs * len(train_loader)
    scheduler   = get_cosine_schedule(optimizer, args.warmup_steps // 5, total_steps)

    best_f1 = 0.0

    for epoch in range(args.finetune_epochs):
        model.train()
        epoch_loss = 0.0

        for x_batch, y_batch in tqdm(train_loader, desc=f"Finetune Epoch {epoch+1}"):
            x_batch = x_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)
            optimizer.zero_grad()
            logits = model.classify_forward(x_batch)
            loss   = criterion(logits, y_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            epoch_loss += loss.item()

        # Validation
        model.eval()
        preds_all, labels_all = [], []
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch = x_batch.to(DEVICE)
                logits  = model.classify_forward(x_batch)
                preds_all.extend(logits.argmax(1).cpu().numpy())
                labels_all.extend(y_batch.numpy())

        avg  = epoch_loss / len(train_loader)
        val_f1 = f1_score(labels_all, preds_all, average='weighted', zero_division=0)
        print(f"  Epoch {epoch+1:3d}/{args.finetune_epochs} | "
              f"Loss: {avg:.4f} | Val F1: {val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), SST_MODEL_PATH)
            print(f"  ✅ Saved best fine-tuned model (F1={val_f1:.4f})")

    print(f"[train_sst] Fine-tuning complete. Best Val F1: {best_f1:.4f}")

    # Final report
    model.load_state_dict(torch.load(SST_MODEL_PATH, map_location=DEVICE))
    model.eval()
    preds_all, labels_all = [], []
    with torch.no_grad():
        for x_batch, y_batch in val_loader:
            x_batch = x_batch.to(DEVICE)
            logits  = model.classify_forward(x_batch)
            preds_all.extend(logits.argmax(1).cpu().numpy())
            labels_all.extend(y_batch.numpy())

    unique = sorted(set(labels_all) | set(preds_all))
    names  = [CICIDS2018_CLASS_LABELS.get(i, f"Class-{i}") for i in unique]
    print("\n--- Final Validation Classification Report ---")
    print(classification_report(labels_all, preds_all,
                                  target_names=names, zero_division=0))


# ─── Scaler Fit Utility ───────────────────────────────────────────────────────

def fit_scaler(data_dir: str, features: list) -> StandardScaler:
    """Fit StandardScaler on all available data (full dataset, no labels needed)."""
    import pandas as pd
    files = [os.path.join(data_dir, f)
             for f in os.listdir(data_dir) if f.endswith('.parquet')]
    if not files:
        raise FileNotFoundError(f"No Parquet files in {data_dir}. "
                                 "Run src/spark_pipeline.py first.")
    dfs = [pd.read_parquet(fp)[features] for fp in sorted(files)]
    df  = pd.concat(dfs, ignore_index=True)
    df  = df.replace([float('inf'), float('-inf')], float('nan')).fillna(0)
    scaler = StandardScaler()
    scaler.fit(df.values)
    return scaler


# ─── Main ────────────────────────────────────────────────────────────────────

def main(args):
    print(f"[train_sst] Device: {DEVICE}")
    os.makedirs(MODELS_DIR, exist_ok=True)

    # Fit or load scaler
    if os.path.isfile(SST_SCALER_PATH):
        print(f"[train_sst] Loading saved scaler from {SST_SCALER_PATH}")
        with open(SST_SCALER_PATH, 'rb') as f:
            scaler = pickle.load(f)
    else:
        print("[train_sst] Fitting StandardScaler on CIC-IDS-2018 data …")
        scaler = fit_scaler(CICIDS2018_PARQUET_DIR, CICIDS2018_FEATURES)
        with open(SST_SCALER_PATH, 'wb') as f:
            pickle.dump(scaler, f)
        print(f"[train_sst] Scaler saved to {SST_SCALER_PATH}")

    model = build_sst().to(DEVICE)
    print(f"[train_sst] SST parameters: "
          f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    if args.mode in ('pretrain', 'both'):
        pretrain(args, model, scaler)

    if args.mode in ('finetune', 'both'):
        finetune(args, model, scaler)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train Self-Supervised Tabular Transformer")
    p.add_argument("--mode",           choices=["pretrain", "finetune", "both"],
                   default="both")
    p.add_argument("--pretrain_ckpt",  type=str, default=PRETRAIN_CKPT)
    p.add_argument("--pretrain_epochs",type=int,   default=SST_CONFIG["pretrain_epochs"])
    p.add_argument("--finetune_epochs",type=int,   default=SST_CONFIG["finetune_epochs"])
    p.add_argument("--batch_size",     type=int,   default=SST_CONFIG["batch_size"])
    p.add_argument("--lr",             type=float, default=SST_CONFIG["lr"])
    p.add_argument("--weight_decay",   type=float, default=SST_CONFIG["weight_decay"])
    p.add_argument("--warmup_steps",   type=int,   default=SST_CONFIG["warmup_steps"])
    p.add_argument("--freeze_encoder", action="store_true",
                   help="Freeze Transformer encoder during fine-tuning")
    p.add_argument("--num_workers",    type=int,   default=0)
    args = p.parse_args()
    main(args)
