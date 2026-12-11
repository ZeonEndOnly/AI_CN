"""
evaluate_cross_dataset_cicids2017.py — Cross-Dataset Out-of-Distribution (OOD) Stress Test

Evaluates CIPHER (trained on NF-CSE-CIC-IDS2018-v2) against the raw CIC-IDS-2017 dataset
located in `archive/old/vm_shared/CIC-IDS-2017/cleaned_dataset/`.

Academic Research Objectives:
1. Cross-Domain Transferability (DDoS):
   - Does CIPHER generalize across different network topologies, subnets, and years without retraining?
2. True Zero-Day Anomaly Detection (PortScan & Heartbleed):
   - Can CIPHER's Self-Supervised Reconstruction Residual (MSE) detect attacks completely
     absent from the 2018 training set?
3. Cross-Tool Attack Invariance (DoS & Brute Force):
   - Does representation learning capture the underlying attack mechanics across tool implementations?
"""

import os
import sys
import time
import json
import pickle
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, PROJECT_ROOT)

from src.config import DEVICE, MODELS_DIR, CICIDS2018_FEATURES, NUM_CLASSES
from src.cipher_model import build_cipher_model, CIPHERModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("cross_dataset_test")

def make_dummy_graph_batch(B: int, device: torch.device):
    N = B
    x = torch.zeros(N, 8, device=device)
    edge_index = torch.zeros(2, 0, dtype=torch.long, device=device)
    edge_attr = torch.zeros(0, 8, device=device)
    batch = torch.arange(N, device=device)
    return x, edge_index, edge_attr, batch

def adapt_2017_df_to_cipher_features(df: pd.DataFrame) -> np.ndarray:
    """
    Translates raw CICFlowMeter 2017 features into the standardized 41 NetFlow v9
    features expected by CIPHER's trained scaler and Transformer backbone.
    """
    cols = {c.strip(): c for c in df.columns}
    N = len(df)

    def get(c, default=0.0):
        if c in cols:
            vals = df[cols[c]].values.astype(np.float32)
            np.nan_to_num(vals, copy=False, nan=default, posinf=default, neginf=default)
            return vals
        return np.full(N, default, dtype=np.float32)

    # Reconstruct standard NetFlow v9 feature vector
    fin = get('FIN Flag Count')
    syn = get('SYN Flag Count')
    rst = get('RST Flag Count')
    psh = get('PSH Flag Count')
    ack = get('ACK Flag Count')
    urg = get('URG Flag Count')
    ece = get('ECE Flag Count')
    cwe = get('CWE Flag Count')
    tcp_flags = fin * 1 + syn * 2 + rst * 4 + psh * 8 + ack * 16 + urg * 32 + ece * 64 + cwe * 128

    fwd_pkts = get('Total Fwd Packets')
    bwd_pkts = get('Total Backward Packets')
    fwd_bytes = get('Total Length of Fwd Packets')
    bwd_bytes = get('Total Length of Bwd Packets')
    flow_dur_ms = get('Flow Duration') / 1000.0
    fwd_iat_tot = get('Fwd IAT Total') / 1000.0
    bwd_iat_tot = get('Bwd IAT Total') / 1000.0

    feature_dict = {
        'L4_SRC_PORT': get('Source Port'),
        'L4_DST_PORT': get('Destination Port'),
        'PROTOCOL': get('Protocol', default=6.0),
        'L7_PROTO': np.zeros(N, dtype=np.float32),
        'IN_BYTES': fwd_bytes,
        'IN_PKTS': fwd_pkts,
        'OUT_BYTES': bwd_bytes,
        'OUT_PKTS': bwd_pkts,
        'TCP_FLAGS': tcp_flags,
        'CLIENT_TCP_FLAGS': get('Fwd PSH Flags') * 8,
        'SERVER_TCP_FLAGS': get('Bwd PSH Flags') * 8,
        'FLOW_DURATION_MILLISECONDS': flow_dur_ms,
        'DURATION_IN': fwd_iat_tot,
        'DURATION_OUT': bwd_iat_tot,
        'MIN_TTL': np.full(N, 64.0, dtype=np.float32),
        'MAX_TTL': np.full(N, 128.0, dtype=np.float32),
        'LONGEST_FLOW_PKT': get('Max Packet Length'),
        'SHORTEST_FLOW_PKT': get('Min Packet Length'),
        'MIN_IP_PKT_LEN': get('Min Packet Length'),
        'MAX_IP_PKT_LEN': get('Max Packet Length'),
        'SRC_TO_DST_SECOND_BYTES': get('Subflow Fwd Bytes'),
        'DST_TO_SRC_SECOND_BYTES': get('Subflow Bwd Bytes'),
        'RETRANSMITTED_IN_BYTES': np.zeros(N, dtype=np.float32),
        'RETRANSMITTED_IN_PKTS': np.zeros(N, dtype=np.float32),
        'RETRANSMITTED_OUT_BYTES': np.zeros(N, dtype=np.float32),
        'RETRANSMITTED_OUT_PKTS': np.zeros(N, dtype=np.float32),
        'SRC_TO_DST_AVG_THROUGHPUT': get('Flow Bytes/s'),
        'DST_TO_SRC_AVG_THROUGHPUT': get('Flow Packets/s'),
        'NUM_PKTS_UP_TO_128_BYTES': np.zeros(N, dtype=np.float32),
        'NUM_PKTS_128_TO_256_BYTES': np.zeros(N, dtype=np.float32),
        'NUM_PKTS_256_TO_512_BYTES': np.zeros(N, dtype=np.float32),
        'NUM_PKTS_512_TO_1024_BYTES': np.zeros(N, dtype=np.float32),
        'NUM_PKTS_1024_TO_1514_BYTES': np.zeros(N, dtype=np.float32),
        'TCP_WIN_MAX_IN': get('Init_Win_bytes_forward'),
        'TCP_WIN_MAX_OUT': get('Init_Win_bytes_backward'),
        'ICMP_TYPE': np.zeros(N, dtype=np.float32),
        'ICMP_IPV4_TYPE': np.zeros(N, dtype=np.float32),
        'DNS_QUERY_ID': np.zeros(N, dtype=np.float32),
        'DNS_QUERY_TYPE': np.zeros(N, dtype=np.float32),
        'DNS_TTL_ANSWER': np.zeros(N, dtype=np.float32),
        'FTP_COMMAND_RET_CODE': np.zeros(N, dtype=np.float32)
    }

    # Stack in strict CICIDS2018_FEATURES order
    X_raw = np.column_stack([feature_dict[f] for f in CICIDS2018_FEATURES])
    np.nan_to_num(X_raw, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    f32_max = np.finfo(np.float32).max
    np.clip(X_raw, -f32_max, f32_max, out=X_raw)
    return X_raw

def evaluate_cross_dataset():
    logger.info("=" * 70)
    logger.info("STARTING CROSS-DATASET STRESS TEST: CIC-IDS-2017 (OUT-OF-DISTRIBUTION)")
    logger.info("=" * 70)

    scaler_path = os.path.join(MODELS_DIR, "cipher_scaler.pkl")
    cipher_ckpt = os.path.join(MODELS_DIR, "cipher_finetuned.pth")
    c17_dir = os.path.join(PROJECT_ROOT, "archive/old/vm_shared/CIC-IDS-2017/cleaned_dataset")

    # Load trained CIPHER model and scaler
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)

    cipher = build_cipher_model(device=DEVICE)
    cipher.load_state_dict(torch.load(cipher_ckpt, map_location=DEVICE))
    cipher.eval()

    results_summary = {}

    # ──────────────────────────────────────────────────────────────────────────
    # EXPERIMENT 1: Cross-Domain DDoS Transferability (Friday-DDoS)
    # ──────────────────────────────────────────────────────────────────────────
    ddos_file = os.path.join(c17_dir, "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX_cleaned.csv")
    logger.info("Experiment 1: Evaluating on %s ...", os.path.basename(ddos_file))
    
    # Sample 30,000 flows for evaluation
    df_ddos = pd.read_csv(ddos_file)
    df_ddos = df_ddos.sample(n=min(30000, len(df_ddos)), random_state=42)
    
    labels_ddos_str = df_ddos['Label'].str.strip().values
    y_true_bin_ddos = (labels_ddos_str == 'DDoS').astype(int)
    
    X_ddos_raw = adapt_2017_df_to_cipher_features(df_ddos)
    X_ddos_scaled = scaler.transform(X_ddos_raw)
    
    # Batch inference
    loader = DataLoader(TensorDataset(torch.tensor(X_ddos_scaled, dtype=torch.float32)),
                        batch_size=2048, shuffle=False)
    
    preds_classes = []
    anomaly_scores = []
    
    with torch.no_grad():
        for (batch_x,) in loader:
            batch_x = batch_x.to(DEVICE)
            gx, gei, gea, gbatch = make_dummy_graph_batch(len(batch_x), DEVICE)
            out = cipher.forward(batch_x, gx, gei, gea, gbatch)
            
            p_class = torch.argmax(out["logits"], dim=-1).cpu().numpy()
            anom = out["anomaly_score"].cpu().numpy()
            
            preds_classes.extend(p_class)
            anomaly_scores.extend(anom)
            
    preds_classes = np.array(preds_classes)
    anomaly_scores = np.array(anomaly_scores)
    
    # Binary detection: class != 0 means detected as attack
    y_pred_bin_ddos = (preds_classes != 0).astype(int)
    
    acc_ddos = accuracy_score(y_true_bin_ddos, y_pred_bin_ddos)
    rec_ddos = recall_score(y_true_bin_ddos, y_pred_bin_ddos, zero_division=0) # Attack Detection Rate
    prec_ddos = precision_score(y_true_bin_ddos, y_pred_bin_ddos, zero_division=0)
    f1_ddos = f1_score(y_true_bin_ddos, y_pred_bin_ddos, zero_division=0)
    
    tn, fp, fn, tp = confusion_matrix(y_true_bin_ddos, y_pred_bin_ddos).ravel()
    far_ddos = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    logger.info("Experiment 1 (2017 DDoS): Detection Rate=%.4f (%.2f%%) | Accuracy=%.4f | Precision=%.4f | F1=%.4f | FAR=%.4f",
                rec_ddos, rec_ddos*100, acc_ddos, prec_ddos, f1_ddos, far_ddos)
    
    results_summary["Experiment_1_Cross_Domain_DDoS"] = {
        "dataset_source": "CIC-IDS-2017 (Friday-DDoS)",
        "sample_size": len(df_ddos),
        "true_attack_count": int(np.sum(y_true_bin_ddos)),
        "true_benign_count": int(len(y_true_bin_ddos) - np.sum(y_true_bin_ddos)),
        "Detection_Rate_Recall": round(float(rec_ddos), 4),
        "Accuracy": round(float(acc_ddos), 4),
        "Precision": round(float(prec_ddos), 4),
        "F1_Score": round(float(f1_ddos), 4),
        "False_Alarm_Rate_FPR": round(float(far_ddos), 4)
    }

    # ──────────────────────────────────────────────────────────────────────────
    # EXPERIMENT 2: True Zero-Day Anomaly Detection (Friday-PortScan)
    # PortScan was NEVER seen in the 2018 training set!
    # ──────────────────────────────────────────────────────────────────────────
    portscan_file = os.path.join(c17_dir, "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX_cleaned.csv")
    logger.info("Experiment 2 (Zero-Day): Evaluating on %s ...", os.path.basename(portscan_file))
    
    df_ps = pd.read_csv(portscan_file)
    df_ps = df_ps.sample(n=min(30000, len(df_ps)), random_state=42)
    
    labels_ps_str = df_ps['Label'].str.strip().values
    y_true_bin_ps = (labels_ps_str == 'PortScan').astype(int)
    
    X_ps_raw = adapt_2017_df_to_cipher_features(df_ps)
    X_ps_scaled = scaler.transform(X_ps_raw)
    
    loader_ps = DataLoader(TensorDataset(torch.tensor(X_ps_scaled, dtype=torch.float32)),
                           batch_size=2048, shuffle=False)
    
    preds_classes_ps = []
    anomaly_scores_ps = []
    
    with torch.no_grad():
        for (batch_x,) in loader_ps:
            batch_x = batch_x.to(DEVICE)
            gx, gei, gea, gbatch = make_dummy_graph_batch(len(batch_x), DEVICE)
            out = cipher.forward(batch_x, gx, gei, gea, gbatch)
            
            p_class = torch.argmax(out["logits"], dim=-1).cpu().numpy()
            anom = out["anomaly_score"].cpu().numpy()
            
            preds_classes_ps.extend(p_class)
            anomaly_scores_ps.extend(anom)
            
    preds_classes_ps = np.array(preds_classes_ps)
    anomaly_scores_ps = np.array(anomaly_scores_ps)
    
    # 1. Supervised head transfer: Did it detect it as non-benign?
    y_pred_bin_ps = (preds_classes_ps != 0).astype(int)
    rec_ps = recall_score(y_true_bin_ps, y_pred_bin_ps, zero_division=0)
    acc_ps = accuracy_score(y_true_bin_ps, y_pred_bin_ps)
    
    # 2. Self-Supervised Anomaly Residual (Reconstruction MSE):
    # Does the anomaly score discriminate zero-day PortScan from Benign?
    auc_zero_day = roc_auc_score(y_true_bin_ps, anomaly_scores_ps)
    
    # Anomaly score statistics
    benign_anom_mean = float(np.mean(anomaly_scores_ps[y_true_bin_ps == 0]))
    portscan_anom_mean = float(np.mean(anomaly_scores_ps[y_true_bin_ps == 1]))
    
    logger.info("Experiment 2 (Zero-Day PortScan): Anomaly Residual AUC-ROC=%.4f | Benign MSE=%.2f vs PortScan MSE=%.2f",
                auc_zero_day, benign_anom_mean, portscan_anom_mean)
    logger.info("Experiment 2: Zero-Day Attack Flagging Rate=%.4f (%.2f%%)", rec_ps, rec_ps * 100)

    results_summary["Experiment_2_Zero_Day_PortScan"] = {
        "dataset_source": "CIC-IDS-2017 (Friday-PortScan)",
        "sample_size": len(df_ps),
        "zero_day_attack_name": "PortScan (Unseen in 2018 Training Set)",
        "portscan_flow_count": int(np.sum(y_true_bin_ps)),
        "benign_flow_count": int(len(y_true_bin_ps) - np.sum(y_true_bin_ps)),
        "Self_Supervised_Anomaly_AUC_ROC": round(float(auc_zero_day), 4),
        "Benign_Mean_Reconstruction_MSE": round(benign_anom_mean, 4),
        "PortScan_Mean_Reconstruction_MSE": round(portscan_anom_mean, 4),
        "Zero_Day_Flagging_Rate_Recall": round(float(rec_ps), 4),
        "Overall_Accuracy": round(float(acc_ps), 4)
    }

    # ──────────────────────────────────────────────────────────────────────────
    # EXPERIMENT 3: Cross-Tool DoS Transferability (Wednesday-workingHours)
    # Contains: DoS Hulk, DoS GoldenEye, DoS slowloris, DoS Slowhttptest
    # ──────────────────────────────────────────────────────────────────────────
    wed_file = os.path.join(c17_dir, "Wednesday-workingHours.pcap_ISCX_cleaned.csv")
    logger.info("Experiment 3: Evaluating on %s ...", os.path.basename(wed_file))
    
    df_wed = pd.read_csv(wed_file)
    df_wed = df_wed.sample(n=min(30000, len(df_wed)), random_state=42)
    
    labels_wed_str = df_wed['Label'].str.strip().values
    y_true_bin_wed = (labels_wed_str != 'BENIGN').astype(int)
    
    X_wed_raw = adapt_2017_df_to_cipher_features(df_wed)
    X_wed_scaled = scaler.transform(X_wed_raw)
    
    loader_wed = DataLoader(TensorDataset(torch.tensor(X_wed_scaled, dtype=torch.float32)),
                            batch_size=2048, shuffle=False)
    
    preds_classes_wed = []
    with torch.no_grad():
        for (batch_x,) in loader_wed:
            batch_x = batch_x.to(DEVICE)
            gx, gei, gea, gbatch = make_dummy_graph_batch(len(batch_x), DEVICE)
            out = cipher.forward(batch_x, gx, gei, gea, gbatch)
            p_class = torch.argmax(out["logits"], dim=-1).cpu().numpy()
            preds_classes_wed.extend(p_class)
            
    preds_classes_wed = np.array(preds_classes_wed)
    y_pred_bin_wed = (preds_classes_wed != 0).astype(int)
    
    rec_wed = recall_score(y_true_bin_wed, y_pred_bin_wed, zero_division=0)
    acc_wed = accuracy_score(y_true_bin_wed, y_pred_bin_wed)
    f1_wed = f1_score(y_true_bin_wed, y_pred_bin_wed, zero_division=0)
    
    logger.info("Experiment 3 (2017 DoS Multi-Attack): Detection Rate=%.4f (%.2f%%) | Accuracy=%.4f | F1=%.4f",
                rec_wed, rec_wed * 100, acc_wed, f1_wed)

    results_summary["Experiment_3_Cross_Tool_DoS"] = {
        "dataset_source": "CIC-IDS-2017 (Wednesday-DoS)",
        "sample_size": len(df_wed),
        "true_dos_attack_count": int(np.sum(y_true_bin_wed)),
        "true_benign_count": int(len(y_true_bin_wed) - np.sum(y_true_bin_wed)),
        "Detection_Rate_Recall": round(float(rec_wed), 4),
        "Accuracy": round(float(acc_wed), 4),
        "F1_Score": round(float(f1_wed), 4)
    }

    # Save comprehensive cross-dataset findings
    out_file = os.path.join(PROJECT_ROOT, "docs/cross_dataset_benchmark_results.json")
    with open(out_file, "w") as f:
        json.dump(results_summary, f, indent=2)
        
    logger.info("=" * 70)
    logger.info("CROSS-DATASET EVALUATION COMPLETE! Saved to: %s", out_file)
    logger.info("=" * 70)

if __name__ == "__main__":
    evaluate_cross_dataset()
