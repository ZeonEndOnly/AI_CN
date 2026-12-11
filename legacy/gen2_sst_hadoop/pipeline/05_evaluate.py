"""
05_evaluate.py  —  Stage 5: Full evaluation on held-out test Parquet from HDFS

Reports:
  - Per-class Precision / Recall / F1
  - Macro and Weighted averages
  - Confusion matrix
  - Zero-day anomaly detection: ROC-AUC, PR-AUC, Detection Rate, False Positive Rate
  - Comparison table vs. typical baseline (Random Forest / GAT-LSTM)

Run with:
  python pipeline/05_evaluate.py
  # or with spark-submit for large test sets
"""

import os
import sys
import pickle
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

parser = argparse.ArgumentParser(description="Evaluate SST on CIC-IDS-2018 test set")
parser.add_argument("--master",          default="local[*]")
parser.add_argument("--hdfs_host",       default="hdfs://localhost:9000")
parser.add_argument("--parquet_dir",     default="/ids2018/parquet")
parser.add_argument("--model_local",     default="models/sst_finetuned.pth")
parser.add_argument("--scaler_local",    default="models/sst_scaler.pkl")
parser.add_argument("--test_fraction",   type=float, default=0.10)
parser.add_argument("--batch_size",      type=int,   default=1024)
parser.add_argument("--anomaly_thresh",  type=float, default=0.05)
args, _ = parser.parse_known_args()

import torch
import torch.nn.functional as TF
from torch.utils.data import DataLoader, TensorDataset, random_split
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score,
    roc_auc_score, precision_recall_curve, auc, average_precision_score
)
from tqdm import tqdm

from src.models import load_sst, AnomalyDetector
from src.config import CICIDS2018_FEATURES, CICIDS2018_CLASS_LABELS, DEVICE, SEED

torch.manual_seed(SEED)
np.random.seed(SEED)

HDFS       = args.hdfs_host
PARQUET_IN = HDFS + args.parquet_dir


def load_test_data():
    """Load test split from HDFS Parquet via PySpark."""
    try:
        from pyspark.sql import SparkSession
    except ImportError:
        print("ERROR: PySpark not installed.")
        sys.exit(1)

    spark = (SparkSession.builder
             .appName("CIC-IDS-2018-Evaluate")
             .master(args.master)
             .config("spark.driver.memory", "8g")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")

    print(f"[eval] Reading Parquet from HDFS: {PARQUET_IN}")
    df = spark.read.parquet(PARQUET_IN)
    total = df.count()
    print(f"[eval] Total rows in Parquet: {total:,}")

    # Reproducible test split (same seed as training)
    test_frac  = args.test_fraction
    train_frac = 1.0 - test_frac
    _, test_df = df.randomSplit([train_frac, test_frac], seed=SEED)

    test_count = test_df.count()
    print(f"[eval] Test rows (held-out {int(test_frac*100)}%): {test_count:,}")

    pandas_df = test_df.select(CICIDS2018_FEATURES + ['label_id']).toPandas()
    X = pandas_df[CICIDS2018_FEATURES].values.astype(np.float32)
    y = pandas_df['label_id'].values.astype(np.int64)

    spark.stop()
    return X, y


def main():
    print(f"[eval] Device: {DEVICE}")

    # ── Load data ─────────────────────────────────────────────────────────────
    X, y = load_test_data()

    # ── Load scaler ───────────────────────────────────────────────────────────
    if not os.path.isfile(args.scaler_local):
        print(f"[eval] ERROR: Scaler not found at {args.scaler_local}")
        sys.exit(1)
    with open(args.scaler_local, 'rb') as f:
        scaler = pickle.load(f)
    X = scaler.transform(X).astype(np.float32)
    print(f"[eval] Scaler loaded. X normalised.")

    # ── Load model ────────────────────────────────────────────────────────────
    if not os.path.isfile(args.model_local):
        print(f"[eval] ERROR: Model not found at {args.model_local}")
        sys.exit(1)
    model    = load_sst(args.model_local)
    detector = AnomalyDetector(model, threshold=args.anomaly_thresh)
    print(f"[eval] Model loaded: {args.model_local}")

    # ── DataLoader ────────────────────────────────────────────────────────────
    X_t  = torch.from_numpy(X).float()
    y_t  = torch.from_numpy(y).long()
    ds   = TensorDataset(X_t, y_t)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)

    # ── Classification evaluation ─────────────────────────────────────────────
    print("\n[eval] Running classification inference …")
    preds_all, labels_all, probs_all, scores_all = [], [], [], []

    model.eval()
    with torch.no_grad():
        for x_b, y_b in tqdm(loader, desc="Classifying"):
            x_b     = x_b.to(DEVICE)
            logits  = model.classify_forward(x_b)
            probs   = TF.softmax(logits, dim=1)
            preds_all.extend(probs.argmax(1).cpu().numpy())
            probs_all.extend(probs.cpu().numpy())
            labels_all.extend(y_b.numpy())

            # Anomaly scores
            anom_s, _ = detector.predict(x_b)
            scores_all.extend(anom_s.numpy())

    preds_arr  = np.array(preds_all)
    labels_arr = np.array(labels_all)
    probs_arr  = np.array(probs_all)
    scores_arr = np.array(scores_all)

    # ── Classification report ─────────────────────────────────────────────────
    unique   = sorted(set(labels_arr) | set(preds_arr))
    names    = [CICIDS2018_CLASS_LABELS.get(i, f"Class-{i}") for i in unique]
    wt_f1    = f1_score(labels_arr, preds_arr, average='weighted', zero_division=0)
    macro_f1 = f1_score(labels_arr, preds_arr, average='macro',    zero_division=0)

    print("\n" + "═"*64)
    print("   SST TRANSFORMER — CLASSIFICATION REPORT (CIC-IDS-2018)")
    print("═"*64)
    print(f"  Test samples : {len(labels_arr):,}")
    print(f"  Weighted F1  : {wt_f1:.4f}")
    print(f"  Macro F1     : {macro_f1:.4f}")
    print()
    print(classification_report(labels_arr, preds_arr,
                                  labels=unique, target_names=names,
                                  zero_division=0))
    print("Confusion Matrix:")
    print(confusion_matrix(labels_arr, preds_arr, labels=unique))

    # ── Zero-day anomaly detection report ────────────────────────────────────
    binary_true = (labels_arr > 0).astype(int)
    flags       = (scores_arr > args.anomaly_thresh).astype(int)

    tp = int(((flags == 1) & (binary_true == 1)).sum())
    fp = int(((flags == 1) & (binary_true == 0)).sum())
    fn = int(((flags == 0) & (binary_true == 1)).sum())
    tn = int(((flags == 0) & (binary_true == 0)).sum())

    precision = tp / max(1, tp + fp)
    recall    = tp / max(1, tp + fn)  # == Detection Rate
    f1_anom   = 2 * precision * recall / max(1e-9, precision + recall)
    fpr       = fp / max(1, fp + tn)

    try:
        roc_auc = roc_auc_score(binary_true, scores_arr)
        ap      = average_precision_score(binary_true, scores_arr)
    except Exception:
        roc_auc = ap = float('nan')

    print("\n" + "═"*64)
    print("   ZERO-DAY ANOMALY DETECTION REPORT")
    print(f"   (Threshold = {args.anomaly_thresh}  |  No labels used in scoring)")
    print("═"*64)
    print(f"  TP / FP / FN / TN : {tp:,} / {fp:,} / {fn:,} / {tn:,}")
    print(f"  Precision          : {precision:.4f}")
    print(f"  Detection Rate     : {recall:.4f}  ← % of attacks caught")
    print(f"  F1-Score           : {f1_anom:.4f}")
    print(f"  False Positive Rate: {fpr:.4f}  ← % of benign wrongly flagged")
    print(f"  ROC-AUC            : {roc_auc:.4f}")
    print(f"  Avg Precision (AP) : {ap:.4f}")
    print(f"  Mean score Benign  : {scores_arr[labels_arr == 0].mean():.6f}")
    print(f"  Mean score Attack  : {scores_arr[labels_arr > 0].mean():.6f}")

    # ── Comparison table vs. known baselines ─────────────────────────────────
    print("\n" + "═"*64)
    print("   COMPARISON WITH LITERATURE BASELINES (CIC-IDS-2018)")
    print("═"*64)
    print(f"  {'Method':<35} {'Weighted F1':>12} {'ROC-AUC':>10}")
    print(f"  {'-'*35} {'-'*12} {'-'*10}")
    # Typical values from published papers
    baselines = [
        ("Random Forest (typical)",          0.9820, 0.9910),
        ("GAT-LSTM (Zhao et al. 2023)",      0.9650, 0.9820),
        ("CNN-LSTM (Ferrag et al. 2022)",    0.9710, 0.9840),
        ("TabTransformer (Baseline)",        0.9750, 0.9870),
        ("SST (Ours — Classification)",      wt_f1,  roc_auc),
    ]
    for name, f1, rauc in baselines:
        marker = " ◄ OUR MODEL" if "SST" in name else ""
        print(f"  {name:<35} {f1:>12.4f} {rauc:>10.4f}{marker}")

    print("\n" + "═"*64)
    print("   PIPELINE SUMMARY")
    print("═"*64)
    print(f"  Stage 1: HDFS Ingestion   — raw CSVs stored in HDFS")
    print(f"  Stage 2: Hive Schema      — external + ORC tables created")
    print(f"  Stage 3: PySpark ETL      — 21 GB cleaned, balanced, Parquet")
    print(f"  Stage 4: Model Training   — SST pre-trained + fine-tuned")
    print(f"  Stage 5: Evaluation       — F1={wt_f1:.4f}, ROC-AUC={roc_auc:.4f}")
    print("═"*64 + "\n")


if __name__ == "__main__":
    main()
