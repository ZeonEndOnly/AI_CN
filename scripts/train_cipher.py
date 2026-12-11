"""
train_cipher.py — Phase B: Joint fine-tuning of the full CIPHER model.

Usage
-----
  # Phase A: Self-supervised pre-training (SST on benign flows)
  python train_cipher.py --phase pretrain --data_path /path/to/nf_data.parquet

  # Phase B: Full CIPHER fine-tuning (both pathways)
  python train_cipher.py --phase finetune --data_path /path/to/nf_data.parquet \
                         --pretrain_ckpt models/cipher_pretrained.pth

  # Quick smoke test (5 epochs, CPU, synthetic data)
  python train_cipher.py --smoke_test

Benchmark targets (NF-CSE-CIC-IDS2018-v2, multi-class):
  Macro F1   >= 0.95
  Accuracy   >= 97%
  AUC-ROC    >= 0.98 (macro OvR)

Citation:
  Dataset: Sarhan et al. (2022). Mobile Networks & Apps.
  Model: See src/cipher_model.py for full citation list.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from torch.optim.lr_scheduler import CosineAnnealingLR

from sklearn.metrics import (
    classification_report, f1_score, roc_auc_score, confusion_matrix,
    accuracy_score
)
from sklearn.preprocessing import label_binarize
from tqdm import tqdm

# ── Project imports ────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from src.cipher_model import build_cipher_model, CIPHERModel
from src.graph_builder import GraphBuilder, load_nf_parquet
from src.config import (
    SST_CONFIG, CICIDS2018_CLASS_LABELS, NUM_CLASSES, DEVICE,
    SST_PRETRAIN_CKPT, SST_FINETUNE_CKPT, SST_SCALER_PATH, MODELS_DIR
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train_cipher")

CIPHER_PRETRAIN_CKPT = os.path.join(MODELS_DIR, "cipher_pretrained.pth")
CIPHER_FINETUNE_CKPT = os.path.join(MODELS_DIR, "cipher_finetuned.pth")
SCALER_PATH          = os.path.join(MODELS_DIR, "cipher_scaler.pkl")


# ══════════════════════════════════════════════════════════════════════════════
# Data loading & preprocessing
# ══════════════════════════════════════════════════════════════════════════════

def load_and_preprocess(
    data_path: str,
    sample_frac: float = 1.0,
    val_split: float = 0.15,
    test_split: float = 0.10,
):
    """
    Load NF Parquet data, fit StandardScaler, split into train/val/test.

    Returns
    -------
    Tuple of (X_train, X_val, X_test, y_train, y_val, y_test, scaler, class_weights)
    All X tensors: shape (N, 77). All y tensors: shape (N,) long.
    class_weights: (C,) float tensor for weighted cross-entropy.
    """
    import pickle
    from sklearn.preprocessing import StandardScaler

    logger.info("Loading data from: %s", data_path)
    df = load_nf_parquet(data_path, sample_frac=sample_frac)

    # Select 77 features (fill missing with 0)
    from src.config import CICIDS2018_FEATURES
    feature_cols = [c for c in CICIDS2018_FEATURES if c in df.columns]
    missing = set(CICIDS2018_FEATURES) - set(feature_cols)
    if missing:
        logger.warning("Missing %d features: %s. Padding with zeros.", len(missing), list(missing)[:5])
        for col in missing:
            df[col] = 0.0
        feature_cols = CICIDS2018_FEATURES

    import gc
    
    # Process mostly in-place to save System RAM
    df.fillna(0, inplace=True)
    X_raw = df[feature_cols].values.astype(np.float32)
    y_raw = df["label_id"].values.astype(int)
    
    del df
    gc.collect()

    # In-place infinity replacement and clipping
    np.nan_to_num(X_raw, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    f32_max = np.finfo(np.float32).max
    np.clip(X_raw, -f32_max, f32_max, out=X_raw)

    # Train/val/test split (stratified)
    from sklearn.model_selection import train_test_split
    X_tv, X_test, y_tv, y_test = train_test_split(
        X_raw, y_raw, test_size=test_split, stratify=y_raw, random_state=42
    )
    del X_raw, y_raw
    gc.collect()
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=val_split / (1 - test_split), stratify=y_tv, random_state=42
    )
    del X_tv, y_tv
    gc.collect()

    # Fit scaler on training data only in-place
    scaler = StandardScaler(copy=False)
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)
    gc.collect()

    # Save scaler
    os.makedirs(MODELS_DIR, exist_ok=True)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    logger.info("Scaler saved → %s", SCALER_PATH)

    # ── Class weights for CrossEntropyLoss ────────────────────────────────
    # Use sklearn 'balanced' strategy: w_c = n_samples / (n_classes * count_c)
    # This gives sane ratios (~35-50x) instead of raw inverse freq (35,000x).
    # Raw 1/count causes loss explosion: denominator → 0 → gradient → 0.
    from sklearn.utils.class_weight import compute_class_weight
    label_counts = np.bincount(y_train, minlength=NUM_CLASSES).astype(float)
    label_counts = np.where(label_counts == 0, 1, label_counts)  # avoid div/0
    
    present_classes = np.where(label_counts > 1)[0]
    cw_array = np.ones(NUM_CLASSES, dtype=np.float32)
    if len(present_classes) > 1:
        computed = compute_class_weight(
            class_weight='balanced',
            classes=present_classes,
            y=y_train[np.isin(y_train, present_classes)]
        )
        cw_array[present_classes] = computed
    
    # Cap weights so rare classes don't blow up gradients beyond 50x majority
    max_weight = cw_array[cw_array > 0].min() * 50
    cw_array = np.clip(cw_array, 0, max_weight)
    class_weights = torch.tensor(cw_array, dtype=torch.float32).to(DEVICE)
    
    logger.info("Class weights (min=%.3f, max=%.3f, ratio=%.1fx):",
                class_weights.min().item(), class_weights.max().item(),
                (class_weights.max() / class_weights.min()).item())

    logger.info(
        "Data split | train=%d val=%d test=%d | classes: %s",
        len(X_train), len(X_val), len(X_test),
        dict(zip(range(NUM_CLASSES), label_counts.astype(int).tolist()))
    )

    return (
        torch.tensor(X_train), torch.tensor(X_val), torch.tensor(X_test),
        torch.tensor(y_train, dtype=torch.long),
        torch.tensor(y_val,   dtype=torch.long),
        torch.tensor(y_test,  dtype=torch.long),
        scaler, class_weights,
    )


def make_loader(
    X: torch.Tensor, y: torch.Tensor,
    batch_size: int, shuffle: bool = True,
    use_weighted_sampler: bool = False,
    class_weights: torch.Tensor = None,
) -> DataLoader:
    """Build a DataLoader with optional WeightedRandomSampler for imbalanced data."""
    dataset = TensorDataset(X, y)
    sampler = None
    if use_weighted_sampler and class_weights is not None:
        sample_weights = class_weights.cpu()[y]
        sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)
        shuffle = False  # sampler handles shuffling
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, sampler=sampler,
                      num_workers=0, pin_memory=(DEVICE.type == "cuda"))


# ══════════════════════════════════════════════════════════════════════════════
# Dummy graph batch (for tabular-only runs without real GNS3 data)
# ══════════════════════════════════════════════════════════════════════════════

def make_dummy_graph_batch(B: int, device: torch.device):
    """
    Generate a placeholder graph batch for training on tabular-only data.

    When real graph data (from GNS3/graph_builder) is not available,
    we use a degenerate single-node graph per sample. The cross-attention
    fusion will then rely primarily on the SST pathway.
    This is acceptable for initial training; real graph data improves Phase B.
    """
    N = B  # one node per sample in the batch
    x          = torch.zeros(N, 8, device=device)
    edge_index = torch.zeros(2, 0, dtype=torch.long, device=device)
    edge_attr  = torch.zeros(0, 8, device=device)
    batch      = torch.arange(N, device=device)
    return x, edge_index, edge_attr, batch


# ══════════════════════════════════════════════════════════════════════════════
# Phase A: Self-supervised pre-training (SST backbone only)
# ══════════════════════════════════════════════════════════════════════════════

def run_pretrain(
    model: CIPHERModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: dict,
    device: torch.device,
):
    """
    Phase A: Train SST backbone with masked feature reconstruction.
    Uses only BENIGN flows (label_id == 0) — no attack labels needed.

    This teaches the model the "grammar" of normal network traffic.
    High reconstruction error on new flows → anomaly signal.

    Reference: Devlin et al. (2019). BERT. NAACL. arXiv:1810.04805
    """
    logger.info("=" * 60)
    logger.info("Phase A: Self-Supervised Pre-training (SST backbone)")
    logger.info("Training on BENIGN flows only (label_id == 0)")
    logger.info("=" * 60)

    optimizer = torch.optim.AdamW(
        model.sst.parameters(),
        lr=cfg.get("pretrain_lr", 1e-4),
        weight_decay=cfg.get("weight_decay", 1e-5),
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg["pretrain_epochs"])

    best_val_loss = float("inf")
    for epoch in range(1, cfg["pretrain_epochs"] + 1):
        model.train()
        train_losses = []

        for X_batch, y_batch in tqdm(train_loader, desc=f"[PreTrain E{epoch}]", leave=False):
            # Filter benign only
            benign_mask = (y_batch == 0)
            if benign_mask.sum() == 0:
                continue
            X_benign = X_batch[benign_mask].to(device)

            optimizer.zero_grad()
            _, _, loss = model.pretrain_forward(X_benign)
            loss.backward()
            nn.utils.clip_grad_norm_(model.sst.parameters(), 1.0)
            optimizer.step()
            train_losses.append(loss.item())

        scheduler.step()

        # Validation
        model.eval()
        val_losses = []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                benign_mask = (y_batch == 0)
                if benign_mask.sum() == 0:
                    continue
                X_benign = X_batch[benign_mask].to(device)
                _, _, loss = model.pretrain_forward(X_benign)
                val_losses.append(loss.item())

        train_loss = np.mean(train_losses) if train_losses else 0
        val_loss   = np.mean(val_losses)   if val_losses   else 0

        logger.info(
            "PreTrain Epoch %d/%d | train_loss=%.4f | val_loss=%.4f | lr=%.2e",
            epoch, cfg["pretrain_epochs"], train_loss, val_loss, scheduler.get_last_lr()[0]
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), CIPHER_PRETRAIN_CKPT)
            logger.info("  [OK] Best pre-trained checkpoint saved → %s", CIPHER_PRETRAIN_CKPT)

    logger.info("Pre-training complete. Best val loss: %.4f", best_val_loss)
    return model


# ══════════════════════════════════════════════════════════════════════════════
# Phase B: Supervised fine-tuning (full CIPHER)
# ══════════════════════════════════════════════════════════════════════════════

def run_finetune(
    model: CIPHERModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: dict,
    device: torch.device,
    class_weights: torch.Tensor,
):
    """
    Phase B: Fine-tune full CIPHER.

    Key fixes vs. previous version:
    - Reconstruction path is now detached in model.forward(), so CE is the
      only gradient signal (fixes the 88x loss imbalance).
    - class_weights passed to compute_loss (label imbalance handled by CE,
      not by WeightedRandomSampler which over-replicates rare classes).
    - Early stopping with patience=2 to avoid overfitting.
    - CosineAnnealingWarmRestarts for better LR scheduling across epochs.
    """
    logger.info("=" * 60)
    logger.info("Phase B: Fine-tuning (CE-only, recon detached)")
    logger.info("=" * 60)

    import gc
    gc.collect()
    torch.cuda.empty_cache()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.get("finetune_lr", 3e-4),
        weight_decay=cfg.get("weight_decay", 1e-5),
    )
    # Warm restarts: T_0=1 epoch restart, T_mult=2 → restarts at 1, 2, 4 epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=1, T_mult=2, eta_min=1e-6
    )

    best_macro_f1  = 0.0
    epochs_no_gain = 0
    patience       = 2
    history        = []

    scaler_amp = torch.amp.GradScaler('cuda')

    for epoch in range(1, cfg["finetune_epochs"] + 1):
        model.train()
        epoch_metrics = {"loss_total": [], "loss_ce": [], "loss_recon": []}

        for batch_idx, (X_batch, y_batch) in enumerate(tqdm(train_loader, desc=f"[FineTune E{epoch}]", leave=False)):
            X_batch  = X_batch.to(device)
            y_batch  = y_batch.to(device)
            gx, gei, gea, gbatch = make_dummy_graph_batch(len(X_batch), device)

            optimizer.zero_grad()
            with torch.amp.autocast('cuda'):
                out = model.forward(X_batch, gx, gei, gea, gbatch)
                # Pass class_weights: reconstruction grad is detached in model,
                # so CE is the sole gradient with proper imbalance weighting.
                total_loss, metrics = model.compute_loss(out, y_batch, class_weights)

            scaler_amp.scale(total_loss).backward()
            scaler_amp.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler_amp.step(optimizer)
            scaler_amp.update()

            scheduler.step(epoch - 1 + batch_idx / len(train_loader))

            for k, v in metrics.items():
                epoch_metrics[k].append(v)

            # Mid-epoch checkpoint every 5000 batches
            if (batch_idx + 1) % 5000 == 0:
                torch.save(model.state_dict(), CIPHER_FINETUNE_CKPT.replace(".pth", "_latest.pth"))

        # Validation
        val_results = evaluate(model, val_loader, device, phase="val")
        macro_f1 = val_results["macro_f1"]

        avg_metrics = {k: np.mean(v) for k, v in epoch_metrics.items()}
        logger.info(
            "FineTune E%d/%d | %s | val_macro_f1=%.4f | val_acc=%.4f | lr=%.2e",
            epoch, cfg["finetune_epochs"],
            " | ".join(f"{k}={v:.4f}" for k, v in avg_metrics.items()),
            macro_f1, val_results["accuracy"],
            optimizer.param_groups[0]["lr"],
        )

        history.append({"epoch": epoch, "macro_f1": macro_f1, **avg_metrics})

        if macro_f1 > best_macro_f1:
            best_macro_f1  = macro_f1
            epochs_no_gain = 0
            torch.save(model.state_dict(), CIPHER_FINETUNE_CKPT)
            logger.info("  [OK] Best model (macro_f1=%.4f) -> %s", macro_f1, CIPHER_FINETUNE_CKPT)
        else:
            epochs_no_gain += 1
            logger.info("  [--] No improvement (%d/%d patience)", epochs_no_gain, patience)
            if epochs_no_gain >= patience:
                logger.info("  [EARLY STOP] Stopping fine-tuning.")
                break

    logger.info("Fine-tuning complete. Best val Macro F1: %.4f", best_macro_f1)
    return model, history


# ══════════════════════════════════════════════════════════════════════════════
# Evaluation
# ══════════════════════════════════════════════════════════════════════════════

def evaluate(
    model: CIPHERModel,
    loader: DataLoader,
    device: torch.device,
    phase: str = "test",
    class_weights: torch.Tensor = None,
) -> dict:
    """
    Full evaluation with:
    - Per-class Precision / Recall / F1
    - Macro F1 (primary metric — most robust for imbalanced classes)
    - Weighted F1
    - Accuracy
    - AUC-ROC (macro OvR)

    Benchmark targets (NF-CSE-CIC-IDS2018-v2 multi-class):
      Macro F1  >= 0.95  (vs. E-GraphSAGE: 0.93, Hybrid DL: 0.95-0.97)
      Accuracy  >= 97%   (vs. RF baseline: 98.2%, CNN-BiLSTM: 97.4%)
      AUC-ROC   >= 0.98
    """
    model.eval()
    all_preds, all_targets, all_probs = [], [], []

    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            gx, gei, gea, gbatch = make_dummy_graph_batch(len(X_batch), device)
            preds = model.predict(X_batch, gx, gei, gea, gbatch)
            all_preds.extend(preds["pred_class"].cpu().tolist())
            all_targets.extend(y_batch.tolist())
            all_probs.append(preds["probs"].cpu().numpy())

    y_true  = np.array(all_targets)
    y_pred  = np.array(all_preds)
    y_probs = np.vstack(all_probs)

    # Core metrics
    accuracy  = accuracy_score(y_true, y_pred)
    macro_f1  = f1_score(y_true, y_pred, average="macro",    zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    # AUC-ROC (macro OvR for multi-class)
    classes_present = sorted(np.unique(y_true).tolist())
    try:
        y_true_bin = label_binarize(y_true, classes=list(range(NUM_CLASSES)))
        auc_roc = roc_auc_score(y_true_bin, y_probs, multi_class="ovr", average="macro")
    except Exception:
        auc_roc = float("nan")

    # Benchmark comparison
    logger.info("\n" + "=" * 70)
    logger.info("EVALUATION RESULTS — %s set", phase.upper())
    logger.info("=" * 70)
    logger.info("%-20s %.4f  (target: >= 0.9700)", "Accuracy:",    accuracy)
    logger.info("%-20s %.4f  (target: >= 0.9500)", "Macro F1:",    macro_f1)
    logger.info("%-20s %.4f", "Weighted F1:", weighted_f1)
    logger.info("%-20s %.4f  (target: >= 0.9800)", "AUC-ROC (macro):", auc_roc)
    logger.info("-" * 70)

    # Pass/fail vs. benchmark
    targets = {"accuracy": 0.97, "macro_f1": 0.95, "auc_roc": 0.98}
    achieved = {"accuracy": accuracy, "macro_f1": macro_f1, "auc_roc": auc_roc}
    for k, tgt in targets.items():
        val = achieved[k]
        status = "[PASS]" if val >= tgt else "[BELOW TARGET]"
        logger.info("  %s: %.4f vs %.4f %s", k, val, tgt, status)

    logger.info("\nPer-class report:")
    target_names = [CICIDS2018_CLASS_LABELS.get(i, f"Class_{i}") for i in range(NUM_CLASSES)]
    report = classification_report(
        y_true, y_pred,
        labels=list(range(NUM_CLASSES)),
        target_names=target_names,
        zero_division=0,
    )
    logger.info("\n%s", report)

    return {
        "accuracy":    accuracy,
        "macro_f1":    macro_f1,
        "weighted_f1": weighted_f1,
        "auc_roc":     auc_roc,
        "y_true":      y_true,
        "y_pred":      y_pred,
        "y_probs":     y_probs,
        "report":      report,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Main entry point
# ══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(description="Train CIPHER IDS model")
    p.add_argument("--phase", choices=["pretrain", "finetune", "both", "eval"], default="both")
    p.add_argument("--data_path",     type=str, default=None,
                   help="Path to NF-CSE-CIC-IDS2018-v2 Parquet file or directory")
    p.add_argument("--pretrain_ckpt", type=str, default=None,
                   help="Pre-trained checkpoint to load before fine-tuning")
    p.add_argument("--finetune_ckpt", type=str, default=None,
                   help="Fine-tuned checkpoint for evaluation only")
    p.add_argument("--batch_size",    type=int, default=2048)
    p.add_argument("--pretrain_epochs", type=int, default=5)
    p.add_argument("--finetune_epochs", type=int, default=5)
    p.add_argument("--pretrain_lr",   type=float, default=2e-4)
    p.add_argument("--finetune_lr",   type=float, default=3e-4)
    p.add_argument("--sample_frac",   type=float, default=0.3,
                   help="Fraction of data to use (0.3 = 5.1M rows, fits in RAM)")
    p.add_argument("--smoke_test",    action="store_true",
                   help="Run quick 2-epoch test with synthetic data (no data_path needed)")
    return p.parse_args()


def main():
    args = parse_args()
    device = DEVICE
    logger.info("Device: %s", device)
    if device.type == "cuda":
        logger.info("GPU: %s | VRAM: %.1f GB",
                    torch.cuda.get_device_name(0),
                    torch.cuda.get_device_properties(0).total_memory / 1e9)

    cfg = {
        "pretrain_epochs": args.pretrain_epochs,
        "finetune_epochs": args.finetune_epochs,
        "pretrain_lr":     args.pretrain_lr,
        "finetune_lr":     args.finetune_lr,
        "weight_decay":    1e-5,
    }

    # ── Smoke test mode ───────────────────────────────────────────────────
    if args.smoke_test:
        logger.info("SMOKE TEST MODE — using synthetic data, 2 epochs each phase")
        cfg["pretrain_epochs"] = 2
        cfg["finetune_epochs"] = 2

        # Generate synthetic tabular data
        rng = np.random.default_rng(42)
        N_train, N_val = 2000, 400
        n_feats = SST_CONFIG["num_features"]  # 77
        X_train = torch.tensor(rng.random((N_train, n_feats), dtype="float32"))
        X_val   = torch.tensor(rng.random((N_val,   n_feats), dtype="float32"))
        y_train = torch.tensor(rng.integers(0, NUM_CLASSES, N_train), dtype=torch.long)
        y_val   = torch.tensor(rng.integers(0, NUM_CLASSES, N_val),   dtype=torch.long)
        class_weights = torch.ones(NUM_CLASSES, device=device)

        train_loader = make_loader(X_train, y_train, args.batch_size, shuffle=True)
        val_loader   = make_loader(X_val,   y_val,   args.batch_size, shuffle=False)

        model = build_cipher_model(device=device)
        model = run_pretrain(model, train_loader, val_loader, cfg, device)
        model, history = run_finetune(model, train_loader, val_loader, cfg, device, class_weights)
        eval_results = evaluate(model, val_loader, device, phase="smoke_val")

        logger.info("\nSmoke test complete!")
        logger.info("Macro F1 = %.4f (expected: random ~0.07 for 15 classes)", eval_results["macro_f1"])
        logger.info("[PASS] All phases ran without errors.")
        return

    # ── Real data mode ────────────────────────────────────────────────────
    if args.data_path is None:
        logger.error("--data_path required when not using --smoke_test")
        sys.exit(1)
        
    from src.config import PROJECT_ROOT
    if not os.path.isabs(args.data_path):
        args.data_path = os.path.join(PROJECT_ROOT, args.data_path)

    (X_train, X_val, X_test,
     y_train, y_val, y_test,
     scaler, class_weights) = load_and_preprocess(
        args.data_path,
        sample_frac=args.sample_frac,
    )

    # Fine-tune loader: plain shuffle — class imbalance handled by class_weights
    # inside compute_loss (not by WeightedRandomSampler, which over-replicates
    # rare classes by insane ratios when sample_frac < 1.0).
    train_loader_ft = make_loader(
        X_train, y_train, args.batch_size,
        use_weighted_sampler=False, shuffle=True,
    )
    val_loader  = make_loader(X_val,  y_val,  args.batch_size, shuffle=False)
    test_loader = make_loader(X_test, y_test, args.batch_size, shuffle=False)

    model = build_cipher_model(device=device)

    # ── Phase A: Pre-training ─────────────────────────────────────────────
    if args.phase in ("pretrain", "both"):
        if args.pretrain_ckpt:
            logger.info("Loading pre-trained weights from %s", args.pretrain_ckpt)
            model.load_state_dict(torch.load(args.pretrain_ckpt, map_location=device))
        else:
            train_loader_pt = make_loader(
                X_train, y_train, args.batch_size * 8, # 4096 fits easily for just the transformer
                use_weighted_sampler=True, class_weights=class_weights
            )
            model = run_pretrain(model, train_loader_pt, val_loader, cfg, device)
            del train_loader_pt
            import gc; gc.collect()

    # ── Phase B: Fine-tuning ──────────────────────────────────────────────
    if args.phase in ("finetune", "both"):
        if args.phase == "finetune" and args.pretrain_ckpt:
            model.load_state_dict(torch.load(args.pretrain_ckpt, map_location=device))
        model, history = run_finetune(
            model, train_loader_ft, val_loader, cfg, device, class_weights
        )

    # ── Final test evaluation ─────────────────────────────────────────────
    if args.phase in ("finetune", "both", "eval"):
        ckpt = args.finetune_ckpt or CIPHER_FINETUNE_CKPT
        if os.path.exists(ckpt):
            model.load_state_dict(torch.load(ckpt, map_location=device))
            logger.info("Loaded best checkpoint from %s", ckpt)
        test_results = evaluate(model, test_loader, device, phase="test", class_weights=class_weights)
        logger.info("\nFinal Test Results:")
        logger.info("  Accuracy:   %.4f", test_results["accuracy"])
        logger.info("  Macro F1:   %.4f  ← primary benchmark metric", test_results["macro_f1"])
        logger.info("  AUC-ROC:    %.4f", test_results["auc_roc"])


if __name__ == "__main__":
    main()
