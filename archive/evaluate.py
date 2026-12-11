"""
evaluate.py — Unified evaluation script.

Supports:
  --model gat_lstm   : Load old/salvaged GAT-LSTM checkpoint, run on independent test set
  --model sst        : Load fine-tuned SST, run on CIC-IDS-2018 test Parquet
  --model anomaly    : Run SST in zero-day anomaly mode, report ROC-AUC vs. labels

Usage:
    python src/evaluate.py --model gat_lstm
    python src/evaluate.py --model sst
    python src/evaluate.py --model anomaly --anomaly_threshold 0.05
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import pickle
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score,
    roc_auc_score, precision_recall_curve, auc
)
from tqdm import tqdm

from src.config import (
    GATLSTM_FEATURES, CICIDS2018_FEATURES, CICIDS2018_CLASS_LABELS,
    CICIDS2017_CLASS_LABELS, GAT_LSTM_CONFIG, SST_CONFIG,
    DEVICE, SEED, MODELS_DIR,
    GAT_LSTM_MODEL_PATH, GAT_LSTM_SCALER_PATH, INDEP_TEST_SET_PATH,
    SST_MODEL_PATH, SST_SCALER_PATH,
    CICIDS2018_PARQUET_DIR,
)
from src.models import build_gat_lstm, build_sst, AnomalyDetector, load_gat_lstm, load_sst
from src.dataset import collate_sequences, CICFlowDataset

torch.manual_seed(SEED)
np.random.seed(SEED)


# ─── Evaluation: GAT-LSTM ────────────────────────────────────────────────────

def evaluate_gat_lstm(args):
    print("\n[evaluate] ══ GAT-LSTM Evaluation (CIC-IDS-2017 Independent Test Set) ══")

    # Try new model first, fall back to old salvaged checkpoint
    model_path = os.path.join(MODELS_DIR, "gat_lstm_retrained.pth")
    if not os.path.isfile(model_path):
        model_path = GAT_LSTM_MODEL_PATH
        print(f"[evaluate] Using salvaged old model: {model_path}")

    scaler_path = os.path.join(MODELS_DIR, "gat_lstm_scaler.pkl")
    if not os.path.isfile(scaler_path):
        scaler_path = GAT_LSTM_SCALER_PATH

    test_path = os.path.join(MODELS_DIR, "gat_lstm_test_set.pkl")
    if not os.path.isfile(test_path):
        test_path = INDEP_TEST_SET_PATH

    model = load_gat_lstm(model_path)
    print(f"[evaluate] Loaded GAT-LSTM from {model_path}")

    with open(test_path, 'rb') as f:
        test_ds = pickle.load(f)
    print(f"[evaluate] Test set: {len(test_ds):,} sequences")

    loader = DataLoader(test_ds, batch_size=args.batch_size,
                        shuffle=False, collate_fn=collate_sequences,
                        num_workers=0, pin_memory=True)

    preds_all, labels_all, confs_all = [], [], []
    with torch.no_grad():
        for batched, labels in tqdm(loader, desc="Evaluating"):
            batched = batched.to(DEVICE)
            logits, _ = model(batched)
            probs     = F.softmax(logits, dim=1)
            preds     = probs.argmax(1).cpu()
            preds_all.extend(preds.numpy())
            labels_all.extend(labels.numpy())
            confs_all.extend(probs.max(1).values.cpu().numpy())

    _print_report(labels_all, preds_all, confs_all,
                   CICIDS2017_CLASS_LABELS, model_name="GAT-LSTM")


# ─── Evaluation: SST (Classification) ────────────────────────────────────────

def evaluate_sst(args):
    print("\n[evaluate] ══ SST Classification Evaluation (CIC-IDS-2018) ══")

    if not os.path.isfile(SST_MODEL_PATH):
        print(f"[evaluate] ERROR: No trained SST found at {SST_MODEL_PATH}. "
               "Run `python src/train_sst.py --mode both` first.")
        return

    with open(SST_SCALER_PATH, 'rb') as f:
        scaler = pickle.load(f)

    model = load_sst(SST_MODEL_PATH)
    print(f"[evaluate] Loaded SST from {SST_MODEL_PATH}")

    full_ds = CICFlowDataset(CICIDS2018_PARQUET_DIR, scaler=scaler)
    n_test  = int(0.10 * len(full_ds))
    _, test_ds = random_split(full_ds, [len(full_ds) - n_test, n_test],
                               generator=torch.Generator().manual_seed(SEED))

    loader = DataLoader(test_ds, batch_size=args.batch_size,
                        shuffle=False, num_workers=0, pin_memory=True)

    preds_all, labels_all, confs_all = [], [], []
    with torch.no_grad():
        for x_batch, y_batch in tqdm(loader, desc="Evaluating"):
            x_batch = x_batch.to(DEVICE)
            logits  = model.classify_forward(x_batch)
            probs   = F.softmax(logits, dim=1)
            preds_all.extend(probs.argmax(1).cpu().numpy())
            labels_all.extend(y_batch.numpy())
            confs_all.extend(probs.max(1).values.cpu().numpy())

    _print_report(labels_all, preds_all, confs_all,
                   CICIDS2018_CLASS_LABELS, model_name="SST-Transformer")


# ─── Evaluation: SST Zero-Day Anomaly Mode ───────────────────────────────────

def evaluate_anomaly(args):
    print("\n[evaluate] ══ SST Zero-Day Anomaly Detection (CIC-IDS-2018) ══")
    print(f"[evaluate] Anomaly threshold: {args.anomaly_threshold}")

    if not os.path.isfile(SST_SCALER_PATH):
        print("[evaluate] ERROR: SST scaler not found. Run train_sst.py first.")
        return

    with open(SST_SCALER_PATH, 'rb') as f:
        scaler = pickle.load(f)

    # Load whatever checkpoint is available
    ckpt = os.path.join(MODELS_DIR, "sst_pretrained.pth")
    if not os.path.isfile(ckpt):
        ckpt = SST_MODEL_PATH
    if not os.path.isfile(ckpt):
        print("[evaluate] ERROR: No SST checkpoint found.")
        return

    model    = load_sst(ckpt)
    detector = AnomalyDetector(model, threshold=args.anomaly_threshold)
    print(f"[evaluate] Loaded SST checkpoint: {ckpt}")

    full_ds = CICFlowDataset(CICIDS2018_PARQUET_DIR, scaler=scaler)
    n_test  = int(0.10 * len(full_ds))
    _, test_ds = random_split(full_ds, [len(full_ds) - n_test, n_test],
                               generator=torch.Generator().manual_seed(SEED))
    loader = DataLoader(test_ds, batch_size=args.batch_size,
                        shuffle=False, num_workers=0)

    scores_all, labels_all = [], []
    for x_batch, y_batch in tqdm(loader, desc="Anomaly scoring"):
        scores, _ = detector.predict(x_batch)
        scores_all.extend(scores.numpy())
        labels_all.extend(y_batch.numpy())

    scores_arr = np.array(scores_all)
    labels_arr = np.array(labels_all)
    binary_true = (labels_arr > 0).astype(int)   # 0 = benign, 1 = attack

    # Metrics
    flags = (scores_arr > args.anomaly_threshold).astype(int)
    tp = int(((flags == 1) & (binary_true == 1)).sum())
    fp = int(((flags == 1) & (binary_true == 0)).sum())
    fn = int(((flags == 0) & (binary_true == 1)).sum())
    tn = int(((flags == 0) & (binary_true == 0)).sum())

    precision = tp / max(1, tp + fp)
    recall    = tp / max(1, tp + fn)
    f1        = 2 * precision * recall / max(1e-9, precision + recall)
    fpr       = fp / max(1, fp + tn)

    try:
        roc_auc = roc_auc_score(binary_true, scores_arr)
        pr_prec, pr_rec, _ = precision_recall_curve(binary_true, scores_arr)
        pr_auc  = auc(pr_rec, pr_prec)
    except Exception:
        roc_auc = pr_auc = float('nan')

    print("\n══════════════════════════════════════════")
    print("   SST ZERO-DAY ANOMALY DETECTION REPORT")
    print("══════════════════════════════════════════")
    print(f"  Threshold       : {args.anomaly_threshold:.4f}")
    print(f"  TP / FP / FN / TN: {tp} / {fp} / {fn} / {tn}")
    print(f"  Precision       : {precision:.4f}")
    print(f"  Recall (DR)     : {recall:.4f}")
    print(f"  F1-Score        : {f1:.4f}")
    print(f"  False Pos Rate  : {fpr:.4f}")
    print(f"  ROC-AUC         : {roc_auc:.4f}")
    print(f"  PR-AUC          : {pr_auc:.4f}")
    print(f"  Mean score (Benign) : {scores_arr[labels_arr == 0].mean():.6f}")
    print(f"  Mean score (Attack) : {scores_arr[labels_arr > 0].mean():.6f}")
    print("══════════════════════════════════════════\n")


# ─── Shared Report Printer ────────────────────────────────────────────────────

def _print_report(labels, preds, confs, class_labels, model_name):
    unique = sorted(set(labels) | set(preds))
    names  = [class_labels.get(i, f"Class-{i}") for i in unique]
    f1     = f1_score(labels, preds, average='weighted', zero_division=0)
    mean_c = np.mean(confs)

    print(f"\n══════════════════════════════════════════")
    print(f"   {model_name} TEST REPORT")
    print(f"══════════════════════════════════════════")
    print(f"  Samples: {len(labels):,}")
    print(f"  Weighted F1: {f1:.4f} | Mean Confidence: {mean_c:.4f}")
    print("\n--- Classification Report ---")
    print(classification_report(labels, preds, target_names=names, zero_division=0))
    print("--- Confusion Matrix ---")
    print(confusion_matrix(labels, preds))
    print("══════════════════════════════════════════\n")


# ─── Main ────────────────────────────────────────────────────────────────────

def main(args):
    if args.model == "gat_lstm":
        evaluate_gat_lstm(args)
    elif args.model == "sst":
        evaluate_sst(args)
    elif args.model == "anomaly":
        evaluate_anomaly(args)
    elif args.model == "all":
        evaluate_gat_lstm(args)
        evaluate_sst(args)
        evaluate_anomaly(args)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Evaluate trained models")
    p.add_argument("--model", choices=["gat_lstm", "sst", "anomaly", "all"],
                   default="gat_lstm")
    p.add_argument("--batch_size",         type=int,   default=256)
    p.add_argument("--anomaly_threshold",  type=float, default=0.05)
    args = p.parse_args()
    main(args)
