"""
config.py — Central configuration for CIPHER.

Dataset: NF-CSE-CIC-IDS2018-v2 (UQ NetFlow v2 feature set, 43 columns
including source and destination IPs). The model uses the 41 non-identifier
features listed in CICIDS2018_FEATURES. The NetFlow v3 release of the same
dataset adds temporal features; see src/data.py for how they are detected.

Legacy Hadoop / GAT-LSTM settings are kept at the bottom so the code under
legacy/ still documents what it used.
"""

import os

import torch

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "docs", "results")

DEFAULT_DATA_PATH = os.path.join(DATA_DIR, "NF-CSE-CIC-IDS2018-v2.parquet")

SCALER_PATH = os.path.join(MODELS_DIR, "cipher_scaler.pkl")
META_PATH = os.path.join(MODELS_DIR, "cipher_meta.json")
CIPHER_PRETRAIN_CKPT = os.path.join(MODELS_DIR, "cipher_pretrained.pth")
CIPHER_FINETUNE_CKPT = os.path.join(MODELS_DIR, "cipher_finetuned.pth")
RL_MODEL_PATH = os.path.join(MODELS_DIR, "ppo_cipher_agent.zip")

# Older names kept for scripts that still import them
SST_PRETRAIN_CKPT = os.path.join(MODELS_DIR, "sst_pretrained.pth")
SST_FINETUNE_CKPT = os.path.join(MODELS_DIR, "sst_finetuned.pth")
SST_SCALER_PATH = os.path.join(MODELS_DIR, "sst_scaler.pkl")

# ─────────────────────────────────────────────
# RUNTIME
# ─────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42

# ─────────────────────────────────────────────
# NETFLOW v2 FEATURES
# ─────────────────────────────────────────────
# 41 model features: the 43 NetFlow v2 columns minus IPV4_SRC_ADDR / IPV4_DST_ADDR.
CICIDS2018_FEATURES = [
    "L4_SRC_PORT", "L4_DST_PORT", "PROTOCOL", "L7_PROTO", "IN_BYTES", "IN_PKTS",
    "OUT_BYTES", "OUT_PKTS", "TCP_FLAGS", "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS",
    "FLOW_DURATION_MILLISECONDS", "DURATION_IN", "DURATION_OUT", "MIN_TTL", "MAX_TTL",
    "LONGEST_FLOW_PKT", "SHORTEST_FLOW_PKT", "MIN_IP_PKT_LEN", "MAX_IP_PKT_LEN",
    "SRC_TO_DST_SECOND_BYTES", "DST_TO_SRC_SECOND_BYTES", "RETRANSMITTED_IN_BYTES",
    "RETRANSMITTED_IN_PKTS", "RETRANSMITTED_OUT_BYTES", "RETRANSMITTED_OUT_PKTS",
    "SRC_TO_DST_AVG_THROUGHPUT", "DST_TO_SRC_AVG_THROUGHPUT", "NUM_PKTS_UP_TO_128_BYTES",
    "NUM_PKTS_128_TO_256_BYTES", "NUM_PKTS_256_TO_512_BYTES", "NUM_PKTS_512_TO_1024_BYTES",
    "NUM_PKTS_1024_TO_1514_BYTES", "TCP_WIN_MAX_IN", "TCP_WIN_MAX_OUT", "ICMP_TYPE",
    "ICMP_IPV4_TYPE", "DNS_QUERY_ID", "DNS_QUERY_TYPE", "DNS_TTL_ANSWER", "FTP_COMMAND_RET_CODE",
]

# Label mapping: lower-cased raw `Attack` string → (canonical name, integer ID)
CICIDS2018_LABEL_MAP_RAW = {
    "benign":                   ("Benign",                   0),
    "dos attacks-hulk":         ("DoS attacks-Hulk",         1),
    "dos attacks-slowhttptest": ("DoS attacks-SlowHTTPTest", 2),
    "dos attacks-slowloris":    ("DoS attacks-Slowloris",    3),
    "dos attacks-goldeneye":    ("DoS attacks-GoldenEye",    4),
    "ddos attacks-loic-http":   ("DDoS attacks-LOIC-HTTP",   5),
    "ddos attack-hoic":         ("DDOS attack-HOIC",         6),
    "ddos attack-loic-udp":     ("DDOS attack-LOIC-UDP",     7),
    "brute force -web":         ("Brute Force -Web",         8),
    "brute force -xss":         ("Brute Force -XSS",         9),
    "sql injection":            ("SQL Injection",            10),
    "ftp-bruteforce":           ("FTP-BruteForce",           11),
    "ssh-bruteforce":           ("SSH-Bruteforce",           12),
    "infilteration":            ("Infilteration",            13),
    "bot":                      ("Bot",                      14),
}

CICIDS2018_CLASS_LABELS = {v[1]: v[0] for v in CICIDS2018_LABEL_MAP_RAW.values()}  # id → name
CICIDS2018_LABEL_MAP = {v[0]: v[1] for v in CICIDS2018_LABEL_MAP_RAW.values()}     # name → id
NUM_CLASSES = len(CICIDS2018_CLASS_LABELS)  # 15

# ─────────────────────────────────────────────
# SST TRANSFORMER HYPERPARAMETERS
# ─────────────────────────────────────────────
SST_CONFIG = {
    "num_features":       len(CICIDS2018_FEATURES),  # 41 (overridden per feature set)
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
# LEGACY: GAT-LSTM (Gen 1, CIC-IDS-2017) and Hadoop pipeline (Gen 2)
# ─────────────────────────────────────────────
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
    "num_classes":     NUM_CLASSES,
    "dropout":         0.3,
    "heads":           2,
    "sequence_length": 15,
}

HDFS_HOST = os.environ.get("HDFS_HOST", "hdfs://localhost:9000")
