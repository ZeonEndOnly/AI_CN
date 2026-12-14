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

  # Leakage-aware evaluation (defaults): per-class blocked split, no shortcut features
  python scripts/train_cipher.py --phase both --data_path data/NF-CSE-CIC-IDS2018-v2.parquet \
                                 --split temporal_per_class --feature_set no_shortcuts

  Compare against classical models on the identical split with
  scripts/benchmark_baselines.py --split blocked --feature_sets no_shortcuts.
  Test metrics are written to docs/results/cipher_<split>_<feature_set>.json.

Note: the original targets (macro-F1 >= 0.95) came from random-split papers.
Under leakage-aware splits expect much lower numbers for every model.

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
from src.runtime import warm_up_accelerators
from src.cipher_model import build_cipher_model, CIPHERModel
from src.config import (
    SST_CONFIG, CICIDS2018_CLASS_LABELS, NUM_CLASSES, DEVICE, SEED,
    MODELS_DIR, RESULTS_DIR, SCALER_PATH, META_PATH,
    CIPHER_PRETRAIN_CKPT, CIPHER_FINETUNE_CKPT,
)
from src.data import FEATURE_SETS, find_timestamp_column, get_feature_columns, load_netflow, to_matrix
from src.evaluation.metrics import compute_metrics
from src.evaluation.splits import STRATEGIES, describe_split, make_split

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train_cipher")

# id → class name for reports. Starts as the 15 CIC-IDS2018 v2 classes and is
# replaced by the classes found in the data (NetFlow v3 uses broader ones).
CLASS_NAMES = dict(CICIDS2018_CLASS_LABELS)



# ══════════════════════════════════════════════════════════════════════════════
# Data loading & preprocessing
# ══════════════════════════════════════════════════════════════════════════════

def load_and_preprocess(
    data_path: str,
    sample_frac: float = 1.0,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    split_strategy: str = "blocked",
    feature_set: str = "no_shortcuts",
    seed: int = SEED,
):
    """
    Load NetFlow data, split it with a leakage-aware strategy, fit the scaler on
    the training rows only.

    Uses the same loader, feature sets and split code as
    scripts/benchmark_baselines.py, so the numbers are directly comparable.

    Returns
    -------
    (X_train, X_val, X_test, y_train, y_val, y_test, scaler, class_weights, info)
    """
    import gc
    import json
    import pickle
    from sklearn.preprocessing import StandardScaler
    from sklearn.utils.class_weight import compute_class_weight

    logger.info("Loading data from: %s", data_path)
    df = load_netflow(data_path, sample_frac=sample_frac, seed=seed)
    feature_cols = get_feature_columns(feature_set)
    ts_col = find_timestamp_column(df)
    y_raw = df["label_id"].to_numpy(dtype=np.int64)
    split = make_split(
        split_strategy, y_raw, val_frac, test_frac,
        timestamps=df[ts_col].to_numpy() if ts_col else None, seed=seed,
    )
    class_names = df.attrs.get("class_names", CICIDS2018_CLASS_LABELS)
    n_classes = max(class_names) + 1
    split_info = describe_split(split, y_raw, class_names)
    X_raw = to_matrix(df, feature_cols)
    del df
    gc.collect()

    X_train, y_train = X_raw[split.train], y_raw[split.train]
    X_val, y_val = X_raw[split.val], y_raw[split.val]
    X_test, y_test = X_raw[split.test], y_raw[split.test]
    del X_raw
    gc.collect()

    # Fit scaler on training data only
    scaler = StandardScaler(copy=False)
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    os.makedirs(MODELS_DIR, exist_ok=True)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    info = {
        "feature_set": feature_set,
        "features": feature_cols,
        "class_names": {str(k): v for k, v in class_names.items()},
        "timestamp_column": ts_col,
        "split": split_info,
        "sample_frac": sample_frac,
        "seed": seed,
        "data": os.path.basename(data_path),
    }
    with open(META_PATH, "w") as f:
        json.dump(info, f, indent=2)
    logger.info("Scaler saved → %s | metadata → %s", SCALER_PATH, META_PATH)

    # ── Class weights: sklearn 'balanced', capped at 50x the smallest ─────
    label_counts = np.bincount(y_train, minlength=n_classes).astype(float)
    present_classes = np.where(label_counts > 1)[0]
    cw_array = np.ones(n_classes, dtype=np.float32)
    if len(present_classes) > 1:
        cw_array[present_classes] = compute_class_weight(
            class_weight="balanced",
            classes=present_classes,
            y=y_train[np.isin(y_train, present_classes)],
        )
    max_weight = cw_array[cw_array > 0].min() * 50
    cw_array = np.clip(cw_array, 0, max_weight)
    class_weights = torch.tensor(cw_array, dtype=torch.float32).to(DEVICE)

    logger.info(
        "Split %s | train=%d val=%d test=%d | features=%s (%d)",
        split.strategy, len(X_train), len(X_val), len(X_test), feature_set, len(feature_cols),
    )
    if split_info["missing_from_train"]:
        logger.warning("Classes missing from train: %s", split_info["missing_from_train"])

    return (
        torch.tensor(X_train), torch.tensor(X_val), torch.tensor(X_test),
        torch.tensor(y_train, dtype=torch.long),
        torch.tensor(y_val, dtype=torch.long),
        torch.tensor(y_test, dtype=torch.long),
        scaler, class_weights, info,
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
    class_names = CLASS_NAMES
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
        y_true_bin = label_binarize(y_true, classes=list(range(len(class_names))))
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
    target_names = [class_names.get(i, f"Class_{i}") for i in range(len(class_names))]
    report = classification_report(
        y_true, y_pred,
        labels=list(range(len(class_names))),
        target_names=target_names,
        zero_division=0,
    )
    logger.info("\n%s", report)

    # Same metric code as scripts/benchmark_baselines.py
    metrics = compute_metrics(
        y_true, y_pred, y_probs, class_names, labels=list(range(len(class_names)))
    )
    logger.info(
        "Attack detection rate %.4f | false alarms per 10k benign %.1f | balanced acc %.4f",
        metrics["attack_detection_rate"] or 0.0,
        metrics["false_alarms_per_10k_benign"] or 0.0,
        metrics["balanced_accuracy"],
    )

    return {
        "metrics":     metrics,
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
    p.add_argument("--pretrain_batch_size", type=int, default=None,
                   help="Pre-training batch size (default 8x --batch_size; lower it if the GPU runs out of memory)")
    p.add_argument("--pretrain_epochs", type=int, default=5)
    p.add_argument("--finetune_epochs", type=int, default=5)
    p.add_argument("--pretrain_lr",   type=float, default=2e-4)
    p.add_argument("--finetune_lr",   type=float, default=3e-4)
    p.add_argument("--sample_frac",   type=float, default=0.3,
                   help="Fraction of data to use (0.3 = 5.1M rows, fits in RAM)")
    p.add_argument("--split", choices=STRATEGIES, default="blocked",
                   help="blocked (default, per-class contiguous), temporal (needs timestamps), "
                        "or random (legacy, inflates scores)")
    p.add_argument("--feature_set", choices=list(FEATURE_SETS), default="no_shortcuts",
                   help="no_shortcuts drops ports, DNS query id and TTLs")
    p.add_argument("--val_frac",      type=float, default=0.15)
    p.add_argument("--test_frac",     type=float, default=0.15)
    p.add_argument("--seed",          type=int, default=SEED)
    p.add_argument("--smoke_test",    action="store_true",
                   help="Run quick 2-epoch test with synthetic data (no data_path needed)")
    return p.parse_args()


def main():
    args = parse_args()
    warm_up_accelerators(xgboost=False)
    os.makedirs(MODELS_DIR, exist_ok=True)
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
     scaler, class_weights, data_info) = load_and_preprocess(
        args.data_path,
        sample_frac=args.sample_frac,
        val_frac=args.val_frac,
        test_frac=args.test_frac,
        split_strategy=args.split,
        feature_set=args.feature_set,
        seed=args.seed,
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

    eval_class_names = {int(k): v for k, v in data_info["class_names"].items()}
    CLASS_NAMES.clear()
    CLASS_NAMES.update(eval_class_names)
    model = build_cipher_model(
        device=device,
        num_features=len(data_info["features"]),
        num_classes=len(eval_class_names),
    )

    # ── Phase A: Pre-training ─────────────────────────────────────────────
    if args.phase in ("pretrain", "both"):
        if args.pretrain_ckpt:
            logger.info("Loading pre-trained weights from %s", args.pretrain_ckpt)
            model.load_state_dict(torch.load(args.pretrain_ckpt, map_location=device))
        else:
            train_loader_pt = make_loader(
                X_train, y_train, args.pretrain_batch_size or args.batch_size * 8,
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

        import json
        os.makedirs(RESULTS_DIR, exist_ok=True)
        out_path = os.path.join(RESULTS_DIR, f"cipher_{args.split}_{args.feature_set}.json")
        with open(out_path, "w") as f:
            json.dump({"data": data_info, "results": {"CIPHER": test_results["metrics"]}}, f, indent=2)
        logger.info("Test metrics written to %s", out_path)


if __name__ == "__main__":
    main()
