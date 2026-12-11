"""
04_train_model.py  —  Stage 4: Train the Self-Supervised Tabular Transformer
                       reading directly from HDFS Parquet

This script:
  1. Reads the cleaned, balanced Parquet files from HDFS using PySpark
  2. Converts to pandas/numpy for PyTorch training
  3. Fits a StandardScaler (using feature stats computed in Stage 3)
  4. Phase 1 — Self-supervised pre-training on BENIGN rows only
     (no labels used — model learns what normal traffic looks like)
  5. Phase 2 — Supervised fine-tuning on all labelled rows
  6. Saves the trained model and scaler to HDFS + local models/ directory

Run with:
  spark-submit \\
      --master yarn \\
      --driver-memory 8g \\
      --executor-memory 4g \\
      pipeline/04_train_model.py

  # Or local:
  python pipeline/04_train_model.py --master local[*]
"""

import os
import sys
import json
import pickle
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

parser = argparse.ArgumentParser(description="Train SST on CIC-IDS-2018 from HDFS")
parser.add_argument("--master",          default="yarn")
parser.add_argument("--hdfs_host",       default="hdfs://localhost:9000")
parser.add_argument("--parquet_dir",     default="/ids2018/parquet")
parser.add_argument("--stats_dir",       default="/ids2018/stats")
parser.add_argument("--model_out_hdfs",  default="/ids2018/models")
parser.add_argument("--model_out_local", default="models")
parser.add_argument("--pretrain_epochs", type=int,   default=30)
parser.add_argument("--finetune_epochs", type=int,   default=50)
parser.add_argument("--batch_size",      type=int,   default=512)
parser.add_argument("--lr",              type=float, default=1e-4)
parser.add_argument("--freeze_encoder",  action="store_true")
args, _ = parser.parse_known_args()

HDFS        = args.hdfs_host
PARQUET_IN  = HDFS + args.parquet_dir
STATS_IN    = HDFS + args.stats_dir
MODEL_HDFS  = HDFS + args.model_out_hdfs
MODEL_LOCAL = args.model_out_local

try:
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F
except ImportError:
    print("ERROR: PySpark not installed. Run: pip install pyspark")
    sys.exit(1)

import torch
import torch.nn as nn
import torch.nn.functional as TF
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler, random_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, classification_report
from tqdm import tqdm

from src.models import SSTTransformer, build_sst
from src.config import CICIDS2018_FEATURES, CICIDS2018_CLASS_LABELS, SST_CONFIG, DEVICE, SEED

torch.manual_seed(SEED)
np.random.seed(SEED)

os.makedirs(MODEL_LOCAL, exist_ok=True)
PRETRAIN_CKPT  = os.path.join(MODEL_LOCAL, "sst_pretrained.pth")
FINETUNE_CKPT  = os.path.join(MODEL_LOCAL, "sst_finetuned.pth")
SCALER_PATH    = os.path.join(MODEL_LOCAL, "sst_scaler.pkl")
NUM_CLASSES    = SST_CONFIG["num_classes"]


# ─── Stage A: Load data from HDFS via PySpark ────────────────────────────────

def load_from_hdfs():
    """Use PySpark to read Parquet from HDFS, return numpy arrays."""
    spark = (SparkSession.builder
             .appName("CIC-IDS-2018-Training")
             .master(args.master)
             .config("spark.driver.memory", "8g")
             .config("spark.sql.shuffle.partitions", "50")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")

    print(f"[train] Reading Parquet from HDFS: {PARQUET_IN}")
    df = spark.read.parquet(PARQUET_IN)
    total = df.count()
    print(f"[train] Loaded {total:,} rows, {len(CICIDS2018_FEATURES)} feature cols")

    # Collect to driver — only feasible after balancing (~3–5 GB RAM)
    print("[train] Collecting to driver for PyTorch training …")
    pandas_df = df.select(CICIDS2018_FEATURES + ['label_id']).toPandas()

    X = pandas_df[CICIDS2018_FEATURES].values.astype(np.float32)
    y = pandas_df['label_id'].values.astype(np.int64)
    print(f"[train] X: {X.shape}  y: {y.shape}")

    # Read feature stats (for scaler initialisation)
    try:
        stats_text = (spark.read.text(STATS_IN)
                      .select(F.collect_list('value').alias('lines'))
                      .first()['lines'])
        stats_json = '\n'.join(stats_text)
        feature_stats = json.loads(stats_json)
    except Exception as exc:
        print(f"[train] WARNING: Could not read feature stats: {exc}. Using StandardScaler fit.")
        feature_stats = None

    spark.stop()
    return X, y, feature_stats


# ─── Stage B: Build StandardScaler ────────────────────────────────────────────

def build_scaler(X: np.ndarray, feature_stats: dict) -> StandardScaler:
    """
    Fit a StandardScaler either from pre-computed Spark stats
    (fast, no re-scan) or directly on the collected numpy array.
    """
    scaler = StandardScaler()
    if feature_stats:
        # Use Spark-computed means/stds to avoid re-scanning
        means = np.array([feature_stats[f]['mean'] for f in CICIDS2018_FEATURES],
                          dtype=np.float64)
        stds  = np.array([max(feature_stats[f]['std'], 1e-8) for f in CICIDS2018_FEATURES],
                          dtype=np.float64)
        scaler.mean_  = means
        scaler.scale_ = stds
        scaler.var_   = stds ** 2
        scaler.n_features_in_ = len(CICIDS2018_FEATURES)
        scaler.n_samples_seen_ = 1   # dummy
        print("[train] Scaler initialised from Spark feature statistics.")
    else:
        print("[train] Fitting StandardScaler on collected data …")
        scaler.fit(X)
    return scaler


# ─── Stage C: Pre-training (self-supervised, benign-only) ────────────────────

def pretrain(model: SSTTransformer, X_benign: np.ndarray):
    print(f"\n[train] ═══ Phase 1: Self-Supervised Pre-training ═══")
    print(f"[train] Benign-only rows: {X_benign.shape[0]:,}")

    X_t     = torch.from_numpy(X_benign).float()
    ds      = TensorDataset(X_t, torch.zeros(len(X_t), dtype=torch.long))
    loader  = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                         num_workers=0, pin_memory=True, drop_last=True)

    optimizer   = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    total_steps = args.pretrain_epochs * len(loader)
    scheduler   = torch.optim.lr_scheduler.CosineAnnealingLR(
                      optimizer, T_max=total_steps)
    best_loss   = float('inf')

    for epoch in range(args.pretrain_epochs):
        model.train()
        ep_loss = 0.0
        for x_batch, _ in tqdm(loader, desc=f"Pretrain {epoch+1}/{args.pretrain_epochs}"):
            x_batch = x_batch.to(DEVICE)
            optimizer.zero_grad()
            _, _, loss = model.pretrain_forward(x_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ep_loss += loss.item()

        avg = ep_loss / len(loader)
        lr  = optimizer.param_groups[0]['lr']
        print(f"  Epoch {epoch+1:3d} | Recon Loss: {avg:.6f} | LR: {lr:.2e}")
        if avg < best_loss:
            best_loss = avg
            torch.save(model.state_dict(), PRETRAIN_CKPT)
            print(f"  ✅ Checkpoint saved (loss={avg:.6f})")

    print(f"[train] Pre-training done. Best loss: {best_loss:.6f}")
    model.load_state_dict(torch.load(PRETRAIN_CKPT, map_location=DEVICE))
    return model


# ─── Stage D: Fine-tuning (supervised, all classes) ──────────────────────────

def finetune(model: SSTTransformer, X: np.ndarray, y: np.ndarray):
    print(f"\n[train] ═══ Phase 2: Supervised Fine-tuning ═══")

    if args.freeze_encoder:
        for name, p in model.named_parameters():
            if 'classifier' not in name:
                p.requires_grad_(False)
        print("[train] Encoder frozen — only training classifier head.")

    X_t  = torch.from_numpy(X).float()
    y_t  = torch.from_numpy(y).long()
    ds   = TensorDataset(X_t, y_t)

    n_val   = max(1000, int(0.15 * len(ds)))
    n_train = len(ds) - n_val
    train_ds, val_ds = random_split(ds, [n_train, n_val],
                                     generator=torch.Generator().manual_seed(SEED))

    # Weighted sampler for imbalanced classes
    from sklearn.utils.class_weight import compute_class_weight
    tr_labels = y[list(train_ds.indices)]
    unique    = np.unique(tr_labels)
    weights_np = compute_class_weight('balanced', classes=unique, y=tr_labels)
    class_w    = torch.zeros(NUM_CLASSES, dtype=torch.float32)
    for c, w in zip(unique, weights_np):
        class_w[c] = w
    samp_w  = [float(class_w[l]) for l in tr_labels]
    sampler = WeightedRandomSampler(samp_w, len(samp_w), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              sampler=sampler, num_workers=0,
                              pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, num_workers=0)

    criterion  = nn.CrossEntropyLoss(weight=class_w.to(DEVICE))
    optimizer  = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr / 10, weight_decay=1e-5)
    total_steps = args.finetune_epochs * len(train_loader)
    scheduler   = torch.optim.lr_scheduler.CosineAnnealingLR(
                      optimizer, T_max=total_steps)
    best_f1     = 0.0

    for epoch in range(args.finetune_epochs):
        model.train()
        ep_loss = 0.0
        for x_batch, y_batch in tqdm(train_loader,
                                      desc=f"Finetune {epoch+1}/{args.finetune_epochs}"):
            x_batch = x_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)
            optimizer.zero_grad()
            logits = model.classify_forward(x_batch)
            loss   = criterion(logits, y_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ep_loss += loss.item()

        # Validation
        model.eval()
        preds_all, labels_all = [], []
        with torch.no_grad():
            for x_b, y_b in val_loader:
                logits = model.classify_forward(x_b.to(DEVICE))
                preds_all.extend(logits.argmax(1).cpu().numpy())
                labels_all.extend(y_b.numpy())

        val_f1 = f1_score(labels_all, preds_all, average='weighted', zero_division=0)
        avg    = ep_loss / len(train_loader)
        print(f"  Epoch {epoch+1:3d} | Loss: {avg:.4f} | Val F1: {val_f1:.4f}")
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), FINETUNE_CKPT)
            print(f"  ✅ Best model saved (F1={val_f1:.4f})")

    print(f"[train] Fine-tuning done. Best Val F1: {best_f1:.4f}")

    # Final report
    model.load_state_dict(torch.load(FINETUNE_CKPT, map_location=DEVICE))
    model.eval()
    preds_all, labels_all = [], []
    with torch.no_grad():
        for x_b, y_b in val_loader:
            logits = model.classify_forward(x_b.to(DEVICE))
            preds_all.extend(logits.argmax(1).cpu().numpy())
            labels_all.extend(y_b.numpy())
    unique_cls = sorted(set(labels_all) | set(preds_all))
    names = [CICIDS2018_CLASS_LABELS.get(i, f"Class-{i}") for i in unique_cls]
    print("\n--- Final Validation Classification Report ---")
    print(classification_report(labels_all, preds_all,
                                  target_names=names, zero_division=0))
    return model


# ─── Stage E: Upload trained model to HDFS ────────────────────────────────────

def upload_to_hdfs(local_path: str, hdfs_path: str):
    """Copy a local file back to HDFS for persistence."""
    import subprocess
    try:
        subprocess.run(["hdfs", "dfs", "-mkdir", "-p", hdfs_path], check=True)
        subprocess.run(["hdfs", "dfs", "-put", "-f", local_path, hdfs_path], check=True)
        print(f"[train] ✅ Uploaded {os.path.basename(local_path)} → HDFS {hdfs_path}")
    except Exception as exc:
        print(f"[train] WARNING: Could not upload to HDFS: {exc}")
        print(f"[train] Model available locally at: {local_path}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print(f"[train] Device: {DEVICE}")

    # A. Load from HDFS
    X, y, feature_stats = load_from_hdfs()

    # B. Build + save scaler
    scaler = build_scaler(X, feature_stats)
    X = scaler.transform(X).astype(np.float32)
    with open(SCALER_PATH, 'wb') as f:
        pickle.dump(scaler, f)
    print(f"[train] Scaler saved: {SCALER_PATH}")

    # Separate benign rows for pre-training
    benign_mask = y == 0
    X_benign    = X[benign_mask]
    print(f"[train] Benign rows for pre-training: {X_benign.shape[0]:,}")

    # C. Build model
    model = build_sst().to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[train] SST parameters: {n_params:,}")

    # D. Phase 1: Pre-train on benign
    model = pretrain(model, X_benign)

    # E. Phase 2: Fine-tune on all
    model = finetune(model, X, y)

    # F. Upload artefacts to HDFS
    upload_to_hdfs(FINETUNE_CKPT, MODEL_HDFS)
    upload_to_hdfs(SCALER_PATH,   MODEL_HDFS)

    print("\n[train] ╔══════════════════════════════════════════════════════╗")
    print("[train] ║  Stage 4 Complete: Model training done               ║")
    print(f"[train] ║  Pre-trained checkpoint: {PRETRAIN_CKPT}")
    print(f"[train] ║  Fine-tuned checkpoint:  {FINETUNE_CKPT}")
    print(f"[train] ║  HDFS model path:        {MODEL_HDFS}")
    print("[train] ║  Next step: python pipeline/05_evaluate.py           ║")
    print("[train] ╚══════════════════════════════════════════════════════╝")


if __name__ == "__main__":
    main()
