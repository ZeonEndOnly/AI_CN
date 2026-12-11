"""
config.py — Central configuration for CIC-IDS-2018 Big Data Pipeline.
All scripts import constants from here.

Dataset: CSE-CIC-IDS2018 (Canadian Institute for Cybersecurity)
  - ~21 GB uncompressed CSV
  - 16.2 million network flow records
  - 80 columns (77 features + label + leakage cols)
  - 14 attack categories + Benign
  - Source: s3://cse-cic-ids2018/

Hadoop Stack:
  HDFS   → stores raw CSVs and all processed outputs
  Hive   → schema management + SQL-style EDA queries
  PySpark → distributed ETL (Stage 3)
  Parquet → columnar output format (60% size reduction vs. CSV)
"""

import torch
import os

# ─────────────────────────────────────────────
# HADOOP / HDFS PATHS
# ─────────────────────────────────────────────
HDFS_HOST        = os.environ.get("HDFS_HOST", "hdfs://localhost:9000")
HDFS_RAW_DIR     = "/ids2018/raw"            # Stage 1: raw CSVs land here
HDFS_PARQUET_DIR = "/ids2018/parquet"        # Stage 3: cleaned Parquet output
HDFS_ORC_DIR     = "/ids2018/processed"      # Stage 3: ORC for Hive table
HDFS_STATS_DIR   = "/ids2018/stats"          # Stage 3: feature statistics JSON
HDFS_MODEL_DIR   = "/ids2018/models"         # Stage 4: model checkpoints

# HDFS full URIs
HDFS_RAW_URI     = HDFS_HOST + HDFS_RAW_DIR
HDFS_PARQUET_URI = HDFS_HOST + HDFS_PARQUET_DIR
HDFS_ORC_URI     = HDFS_HOST + HDFS_ORC_DIR
HDFS_STATS_URI   = HDFS_HOST + HDFS_STATS_DIR
HDFS_MODEL_URI   = HDFS_HOST + HDFS_MODEL_DIR

# Hive
HIVE_DATABASE    = "ids2018"
HIVE_RAW_TABLE   = "raw_flows"
HIVE_ORC_TABLE   = "processed_flows_orc"

# ─────────────────────────────────────────────
# LOCAL PATHS (for model checkpoints + dev)
# ─────────────────────────────────────────────
ROOT_DIR        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR      = os.path.join(ROOT_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

SST_PRETRAIN_CKPT = os.path.join(MODELS_DIR, "sst_pretrained.pth")
SST_FINETUNE_CKPT = os.path.join(MODELS_DIR, "sst_finetuned.pth")
SST_SCALER_PATH   = os.path.join(MODELS_DIR, "sst_scaler.pkl")

# ─────────────────────────────────────────────
# CIC-IDS-2018 FEATURE DEFINITIONS
# ─────────────────────────────────────────────

# Columns to DROP (data leakage — model must learn traffic patterns, not IPs/timestamps)
LEAKAGE_COLS = {
    'src_ip', 'dst_ip', 'src_port', 'timestamp', 'flow_id',
    'src ip', 'dst ip', 'src port', 'flow id',
}

# 77 feature columns used for model input
CICIDS2018_FEATURES = [
    'L4_SRC_PORT', 'L4_DST_PORT', 'PROTOCOL', 'L7_PROTO', 'IN_BYTES', 'IN_PKTS', 
    'OUT_BYTES', 'OUT_PKTS', 'TCP_FLAGS', 'CLIENT_TCP_FLAGS', 'SERVER_TCP_FLAGS', 
    'FLOW_DURATION_MILLISECONDS', 'DURATION_IN', 'DURATION_OUT', 'MIN_TTL', 'MAX_TTL', 
    'LONGEST_FLOW_PKT', 'SHORTEST_FLOW_PKT', 'MIN_IP_PKT_LEN', 'MAX_IP_PKT_LEN', 
    'SRC_TO_DST_SECOND_BYTES', 'DST_TO_SRC_SECOND_BYTES', 'RETRANSMITTED_IN_BYTES', 
    'RETRANSMITTED_IN_PKTS', 'RETRANSMITTED_OUT_BYTES', 'RETRANSMITTED_OUT_PKTS', 
    'SRC_TO_DST_AVG_THROUGHPUT', 'DST_TO_SRC_AVG_THROUGHPUT', 'NUM_PKTS_UP_TO_128_BYTES', 
    'NUM_PKTS_128_TO_256_BYTES', 'NUM_PKTS_256_TO_512_BYTES', 'NUM_PKTS_512_TO_1024_BYTES', 
    'NUM_PKTS_1024_TO_1514_BYTES', 'TCP_WIN_MAX_IN', 'TCP_WIN_MAX_OUT', 'ICMP_TYPE', 
    'ICMP_IPV4_TYPE', 'DNS_QUERY_ID', 'DNS_QUERY_TYPE', 'DNS_TTL_ANSWER', 'FTP_COMMAND_RET_CODE'
]

# Label mapping: raw CSV string → (canonical name, integer ID)
CICIDS2018_LABEL_MAP_RAW = {
    'benign':                    ('Benign',                    0),
    'dos attacks-hulk':          ('DoS attacks-Hulk',          1),
    'dos attacks-slowhttptest':  ('DoS attacks-SlowHTTPTest',  2),
    'dos attacks-slowloris':     ('DoS attacks-Slowloris',     3),
    'dos attacks-goldeneye':     ('DoS attacks-GoldenEye',     4),
    'ddos attacks-loic-http':    ('DDoS attacks-LOIC-HTTP',    5),
    'ddos attack-hoic':          ('DDOS attack-HOIC',          6),
    'ddos attack-loic-udp':      ('DDOS attack-LOIC-UDP',      7),
    'brute force -web':          ('Brute Force -Web',          8),
    'brute force -xss':          ('Brute Force -XSS',          9),
    'sql injection':             ('SQL Injection',             10),
    'ftp-bruteforce':            ('FTP-BruteForce',           11),
    'ssh-bruteforce':            ('SSH-Bruteforce',           12),
    'infilteration':             ('Infilteration',            13),
    'bot':                       ('Bot',                      14),
}

# id → canonical name
CICIDS2018_CLASS_LABELS = {v[1]: v[0] for v in CICIDS2018_LABEL_MAP_RAW.values()}
# canonical name → id
CICIDS2018_LABEL_MAP    = {v[0]: v[1] for v in CICIDS2018_LABEL_MAP_RAW.values()}

NUM_CLASSES = len(CICIDS2018_CLASS_LABELS)   # 15

# ─────────────────────────────────────────────
# SST MODEL HYPERPARAMETERS
# ─────────────────────────────────────────────
SST_CONFIG = {
    "num_features":       len(CICIDS2018_FEATURES),  # 77
    "num_classes":        NUM_CLASSES,               # 15
    "d_model":            256,
    "nhead":              8,
    "num_encoder_layers": 6,
    "dim_feedforward":    512,
    "dropout":            0.1,
    "mask_ratio":         0.15,
    "batch_size":         512,
    "lr":                 1e-4,
    "weight_decay":       1e-5,
    "pretrain_epochs":    30,
    "finetune_epochs":    50,
    "warmup_steps":       1000,
}

# ─────────────────────────────────────────────
# GAT-LSTM MODEL HYPERPARAMETERS (Gen 1 baseline)
# ─────────────────────────────────────────────
# Feature set used by the old multi-class GAT-LSTM model (35 features)
GATLSTM_FEATURES = [
    "flow_duration", "flow_byts_s", "flow_pkts_s",
    "fwd_pkt_len_mean", "bwd_pkt_len_mean", "fwd_pkt_len_std", "bwd_pkt_len_std",
    "fwd_pkt_len_max", "bwd_pkt_len_max", "fwd_pkt_len_min", "bwd_pkt_len_min",
    "flow_iat_mean", "flow_iat_std", "flow_iat_max", "flow_iat_min",
    "fwd_iat_tot", "fwd_iat_mean", "fwd_iat_std", "fwd_iat_max", "fwd_iat_min",
    "bwd_iat_tot", "bwd_iat_mean", "bwd_iat_std", "bwd_iat_max", "bwd_iat_min",
    "fin_flag_cnt", "syn_flag_cnt", "rst_flag_cnt", "psh_flag_cnt", "ack_flag_cnt",
    "urg_flag_cnt", "tot_fwd_pkts", "tot_bwd_pkts",
    "pkt_len_mean", "pkt_len_std",
]

GAT_LSTM_CONFIG = {
    "in_channels":     len(GATLSTM_FEATURES),  # 35
    "gat_out":         64,
    "lstm_hidden":     96,
    "num_classes":     NUM_CLASSES,             # 15
    "dropout":         0.3,
    "heads":           2,
    "sequence_length": 15,
}

# ─────────────────────────────────────────────
import os
import torch
import numpy as np

# ── Project Roots ─────────────────────────────────────────────────────────────
# This ensures that no matter where the script is executed from (root or scripts/),
# the paths will always resolve correctly.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

# ── Directories & Paths ───────────────────────────────────────────────────────
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
SCALER_PATH = os.path.join(MODELS_DIR, "cipher_scaler.pkl")
CIPHER_MODEL_PATH = os.path.join(MODELS_DIR, "cipher_model.pth")
RL_MODEL_PATH = os.path.join(MODELS_DIR, "ppo_cipher_agent.zip")

# ─────────────────────────────────────────────
# RUNTIME
# ─────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED   = 42
