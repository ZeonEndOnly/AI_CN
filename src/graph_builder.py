"""
graph_builder.py — Converts NF-CSE-CIC-IDS2018-v2 Parquet rows into two
parallel data formats required by the CIPHER dual-pathway model:

  Format A (tabular): Raw 77-feature tensors for the SST Transformer path.
                      Shape: (B, 77) float tensor.

  Format B (graph):   IP-graph PyTorch Geometric HeteroData objects for the
                      GraphSAGE encoder path. Each snapshot covers a configurable
                      time window (default 60 s) of network flows.

Usage
-----
  from src.graph_builder import GraphBuilder
  builder = GraphBuilder(window_secs=60)
  tabular_batch, graph_list = builder.build(df_window)

Graph Schema (HeteroData)
-------------------------
  Nodes: 'host'  — one node per unique IP seen in the window
         Features: [bytes_in, bytes_out, pkts_in, pkts_out, syn_ratio,
                    ack_ratio, fin_ratio, n_connections]  → (N, 8)

  Edges: 'flow'  — one edge per network flow (src_ip → dst_ip)
         Features: [flow_duration, flow_byts_s, flow_pkts_s,
                    syn_flag_cnt, ack_flag_cnt, rst_flag_cnt,
                    fwd_pkt_len_mean, bwd_pkt_len_mean]   → (E, 8)
         Label:    integer attack class  → (E,)

Citation
--------
  GraphSAGE: Hamilton et al., 2017. "Inductive Representation Learning on
             Large Graphs." NeurIPS. arXiv:1706.02216
  E-GraphSAGE: Ferreira & Gomes, 2022. "E-GraphSAGE: A Graph Neural
               Network based Intrusion Detection System for IoT."
               IEEE/IFIP NOMS.
  Dataset: Sarhan et al., 2022. "Towards a Standard Feature Set for Network
           Intrusion Detection System Datasets." Mobile Networks & Apps.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData

from src.config import CICIDS2018_FEATURES, CICIDS2018_LABEL_MAP, DEVICE

logger = logging.getLogger(__name__)

# ── Node-level aggregated features (one row per host IP per window) ───────
NODE_AGG_COLS = [
    "IN_BYTES",
    "OUT_BYTES",
    "IN_PKTS",
    "OUT_PKTS",
    "TCP_FLAGS",
    "FLOW_DURATION_MILLISECONDS",
    "SRC_TO_DST_AVG_THROUGHPUT",
    "DST_TO_SRC_AVG_THROUGHPUT",
]
N_NODE_FEATURES = len(NODE_AGG_COLS)  # 8

# ── Edge-level features (one row per flow, raw values scaled later) ───────
EDGE_COLS = [
    "FLOW_DURATION_MILLISECONDS",
    "IN_BYTES",
    "OUT_BYTES",
    "IN_PKTS",
    "OUT_PKTS",
    "TCP_FLAGS",
    "LONGEST_FLOW_PKT",
    "SHORTEST_FLOW_PKT",
]
N_EDGE_FEATURES = len(EDGE_COLS)   # 8


@dataclass
class WindowStats:
    """Lightweight stats about a built window — for logging/debug."""
    n_flows: int = 0
    n_hosts: int = 0
    n_edges: int = 0
    attack_ratio: float = 0.0
    label_counts: Dict[int, int] = field(default_factory=dict)


class GraphBuilder:
    """
    Dual-format dataset builder for the CIPHER model.

    Parameters
    ----------
    window_secs : int
        Duration (in seconds) of each temporal snapshot window.
        Flows within the same window form one graph.
        Default: 60 seconds (recommended for CIC-IDS-2018 data rate).
    min_flows : int
        Minimum number of flows required to build a valid window.
        Windows with fewer flows are skipped.
    device : torch.device
        Target device for tensors ('cuda' or 'cpu').
    """

    def __init__(
        self,
        window_secs: int = 60,
        min_flows: int = 10,
        device: torch.device = DEVICE,
    ):
        self.window_secs = window_secs
        self.min_flows   = min_flows
        self.device      = device
        logger.info(
            "GraphBuilder initialised | window=%ds | min_flows=%d | device=%s",
            window_secs, min_flows, device,
        )

    # ── Public API ────────────────────────────────────────────────────────

    def build(
        self, df: pd.DataFrame
    ) -> Tuple[torch.Tensor, HeteroData, WindowStats]:
        """
        Build one window's tabular tensor AND graph from a DataFrame slice.

        Parameters
        ----------
        df : pd.DataFrame
            Rows corresponding to one time window. Must contain all columns
            in CICIDS2018_FEATURES plus 'label_id', optionally 'src_ip' /
            'dst_ip'. If IP columns are absent, integer-index IPs are used.

        Returns
        -------
        tabular : torch.Tensor, shape (N_flows, 77)
            Normalised feature tensor for the SST Transformer pathway.
        graph   : HeteroData
            PyG HeteroData object for the GraphSAGE pathway.
        stats   : WindowStats
        """
        df = df.reset_index(drop=True)
        stats = WindowStats(n_flows=len(df))

        if len(df) < self.min_flows:
            logger.warning("Window has only %d flows (min=%d), skipping.", len(df), self.min_flows)
            return None, None, stats

        # ── Format A: tabular ─────────────────────────────────────────────
        feature_cols = [c for c in CICIDS2018_FEATURES if c in df.columns]
        tab_np = df[feature_cols].fillna(0.0).replace([np.inf, -np.inf], 0.0).values.astype(np.float32)
        tabular = torch.tensor(tab_np, dtype=torch.float32)   # (E, 77)

        # ── Format B: graph ───────────────────────────────────────────────
        graph, stats = self._build_graph(df, stats)

        return tabular, graph, stats

    def build_batched_windows(
        self, df: pd.DataFrame, timestamp_col: str = "timestamp"
    ) -> List[Tuple[torch.Tensor, HeteroData, WindowStats]]:
        """
        Slice a full DataFrame into fixed-duration windows and build each.

        Parameters
        ----------
        df : pd.DataFrame
            Full dataset. Must have a 'timestamp' column (or specify).
        timestamp_col : str
            Column name containing Unix-epoch timestamps (float/int seconds).

        Returns
        -------
        List of (tabular, graph, stats) tuples — one per window.
        """
        if timestamp_col not in df.columns:
            logger.warning(
                "'%s' column not found. Building single window from full df.",
                timestamp_col,
            )
            return [self.build(df)]

        df = df.sort_values(timestamp_col).reset_index(drop=True)
        t_min = df[timestamp_col].min()
        t_max = df[timestamp_col].max()

        windows = []
        t = t_min
        while t < t_max:
            mask = (df[timestamp_col] >= t) & (df[timestamp_col] < t + self.window_secs)
            slice_df = df[mask]
            result = self.build(slice_df)
            if result[0] is not None:
                windows.append(result)
            t += self.window_secs

        logger.info("Built %d windows from %.1f seconds of traffic.", len(windows), t_max - t_min)
        return windows

    # ── Internal helpers ──────────────────────────────────────────────────

    def _build_graph(
        self, df: pd.DataFrame, stats: WindowStats
    ) -> Tuple[HeteroData, WindowStats]:
        """
        Construct a PyG HeteroData graph from a window DataFrame.

        Graph topology:
          - One node  per unique IP (src or dst)
          - One edge  per flow (src_ip → dst_ip)
          - Node features: 8 aggregated flow statistics (sum per host)
          - Edge features: 8 per-flow statistics
          - Edge labels:   label_id (integer attack class)
        """
        # ── Resolve IP columns ────────────────────────────────────────────
        src_col = _find_col(df, ["src_ip", "source_ip", "src ip"])
        dst_col = _find_col(df, ["dst_ip", "dest_ip", "destination_ip", "dst ip"])

        if src_col and dst_col:
            src_ips = df[src_col].astype(str).tolist()
            dst_ips = df[dst_col].astype(str).tolist()
        elif "L4_SRC_PORT" in df.columns and "L4_DST_PORT" in df.columns:
            # Fallback for NetFlow Kaggle dataset (IPs removed for anonymization)
            # Use L4 ports to build a port-interaction graph
            src_ips = ["port_" + str(p) for p in df["L4_SRC_PORT"].tolist()]
            dst_ips = ["port_" + str(p) for p in df["L4_DST_PORT"].tolist()]
        else:
            # Fallback: use row-index-based pseudo IPs
            src_ips = [f"src_{i}" for i in range(len(df))]
            dst_ips = [f"dst_{i}" for i in range(len(df))]

        # Build IP → node-index mapping
        all_ips = list(dict.fromkeys(src_ips + dst_ips))   # preserve insertion order
        ip_to_idx = {ip: i for i, ip in enumerate(all_ips)}
        n_nodes = len(all_ips)
        stats.n_hosts = n_nodes

        # ── Node feature matrix (N, 8) ────────────────────────────────────
        node_feats = np.zeros((n_nodes, N_NODE_FEATURES), dtype=np.float32)

        # Aggregate by source IP (outgoing traffic per host)
        agg_cols_present = [c for c in NODE_AGG_COLS if c in df.columns]
        for col_idx, col in enumerate(NODE_AGG_COLS):
            if col not in df.columns:
                continue
            for ip, val in zip(src_ips, df[col].fillna(0).values):
                node_feats[ip_to_idx[ip], col_idx] += float(val)

        # ── Edge index (2, E) ─────────────────────────────────────────────
        edge_src = np.array([ip_to_idx[ip] for ip in src_ips], dtype=np.int64)
        edge_dst = np.array([ip_to_idx[ip] for ip in dst_ips], dtype=np.int64)
        edge_index = np.stack([edge_src, edge_dst], axis=0)  # (2, E)
        stats.n_edges = edge_index.shape[1]

        # ── Edge feature matrix (E, 8) ────────────────────────────────────
        edge_feats_np = np.zeros((len(df), N_EDGE_FEATURES), dtype=np.float32)
        for col_idx, col in enumerate(EDGE_COLS):
            if col in df.columns:
                edge_feats_np[:, col_idx] = df[col].fillna(0).replace([np.inf, -np.inf], 0).values

        # ── Edge labels ───────────────────────────────────────────────────
        if "label_id" in df.columns:
            edge_labels = torch.tensor(df["label_id"].values, dtype=torch.long)
        else:
            edge_labels = torch.zeros(len(df), dtype=torch.long)

        # ── Label distribution stats ──────────────────────────────────────
        label_counts = df["label_id"].value_counts().to_dict() if "label_id" in df.columns else {}
        stats.label_counts = label_counts
        n_attack = sum(v for k, v in label_counts.items() if k != 0)
        stats.attack_ratio = n_attack / max(len(df), 1)

        # ── Assemble HeteroData ───────────────────────────────────────────
        graph = HeteroData()
        graph["host"].x = torch.tensor(node_feats, dtype=torch.float32)
        graph["host", "sends", "host"].edge_index = torch.tensor(edge_index, dtype=torch.long)
        graph["host", "sends", "host"].edge_attr  = torch.tensor(edge_feats_np, dtype=torch.float32)
        graph["host", "sends", "host"].y           = edge_labels

        return graph, stats


# ── Utility helpers ───────────────────────────────────────────────────────

def _find_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    """Return the first matching column name (case-insensitive), or None."""
    df_cols_lower = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in df_cols_lower:
            return df_cols_lower[c.lower()]
    return None


def load_nf_parquet(path: str, sample_frac: float = 1.0) -> pd.DataFrame:
    """
    Load NF-CSE-CIC-IDS2018-v2 Parquet file and normalise column names.

    The NF dataset uses 43 NetFlow features + Label column.
    We map the 'Label' → 'label_id' using the config label map.

    Parameters
    ----------
    path : str
        Path to the Parquet file (or directory of Parquet files).
    sample_frac : float
        Fraction of rows to sample (default 1.0 = all rows).
        Use 0.1 for rapid development smoke tests.

    Returns
    -------
    pd.DataFrame with normalised column names and integer label_id.
    """
    df = pd.read_parquet(path)

    # Do not globally lowercase columns as Kaggle Parquet is already clean and uppercase
    df.columns = [c.strip() for c in df.columns]

    # Map label string → integer ID using the 'Attack' column
    if "Attack" in df.columns:
        # Convert all to lower for robust matching against config map keys
        raw_labels = df["Attack"].str.strip().str.lower()
        map_lower = {k.lower(): v[1] for k, v in _raw_label_map_extended().items()}
        df["label_id"] = raw_labels.map(map_lower).fillna(0).astype(int)
    elif "label_id" not in df.columns:
        df["label_id"] = 0

    if sample_frac < 1.0:
        df = df.sample(frac=sample_frac, random_state=42).reset_index(drop=True)

    logger.info(
        "Loaded %d flows, %d columns | label dist: %s",
        len(df), len(df.columns),
        df["label_id"].value_counts().head(5).to_dict(),
    )
    return df


def _raw_label_map_extended() -> dict:
    """Extend the config label map with common NF-dataset label variants."""
    from src.config import CICIDS2018_LABEL_MAP_RAW
    base = dict(CICIDS2018_LABEL_MAP_RAW)
    # NF-v2 uses 'benign' and numeric labels; add safe aliases
    base.update({
        "0":            ("Benign", 0),
        "normal":       ("Benign", 0),
        "ddos":         ("DDoS attacks-LOIC-HTTP", 5),
        "dos":          ("DoS attacks-Hulk", 1),
        "web attacks":  ("Brute Force -Web", 8),
    })
    return base


if __name__ == "__main__":
    # ── Quick smoke test ──────────────────────────────────────────────────
    import sys
    logging.basicConfig(level=logging.INFO, stream=sys.stdout)

    print("GraphBuilder smoke test — generating synthetic data...")
    rng = np.random.default_rng(42)
    n = 500

    df_fake = pd.DataFrame({
        "src_ip":           [f"10.0.0.{rng.integers(1, 20)}" for _ in range(n)],
        "dst_ip":           [f"172.16.0.{rng.integers(1, 10)}" for _ in range(n)],
        "timestamp":        np.sort(rng.uniform(0, 600, n)),
        "label_id":         rng.choice([0, 1, 5, 8], n, p=[0.7, 0.1, 0.1, 0.1]),
        **{col: rng.uniform(0, 100, n) for col in CICIDS2018_FEATURES if col in [
            "flow_byts_s", "flow_pkts_s", "flow_duration",
            "syn_flag_cnt", "ack_flag_cnt", "rst_flag_cnt",
            "fin_flag_cnt", "fwd_pkt_len_mean", "bwd_pkt_len_mean",
        ]},
    })
    # Fill remaining features with zeros
    for col in CICIDS2018_FEATURES:
        if col not in df_fake.columns:
            df_fake[col] = rng.uniform(0, 50, n).astype(np.float32)

    builder = GraphBuilder(window_secs=60, min_flows=5, device=torch.device("cpu"))
    windows = builder.build_batched_windows(df_fake, timestamp_col="timestamp")

    print(f"\nBuilt {len(windows)} windows from 600s of synthetic traffic")
    for i, (tab, graph, stats) in enumerate(windows[:3]):
        print(f"\nWindow {i}:")
        print(f"  Flows:        {stats.n_flows}")
        print(f"  Hosts:        {stats.n_hosts}")
        print(f"  Edges:        {stats.n_edges}")
        print(f"  Attack ratio: {stats.attack_ratio:.1%}")
        print(f"  Tabular:      {tab.shape}")
        print(f"  Graph nodes:  {graph['host'].x.shape}")
        print(f"  Graph edges:  {graph['host', 'sends', 'host'].edge_attr.shape}")
    print("\n[PASS] GraphBuilder smoke test PASSED")
