"""
dataset.py — Dataset utilities for both the old GAT-LSTM pipeline
             and the new SST Transformer pipeline.

Classes
-------
GraphSequenceDataset   — Salvaged from old/train_MC.py (with AmbiguityFilter support)
CICFlowDataset         — New: plain tabular Dataset for SST from CSV/Parquet files
collate_sequences      — Custom collate fn for GraphSequenceDataset
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pickle
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data, Batch
import networkx as nx
from tqdm import tqdm

from src.config import (
    GATLSTM_FEATURES, CICIDS2017_LABEL_MAP,
    CICIDS2018_FEATURES, CICIDS2018_LABEL_MAP,
    CICIDS2017_GRAPHS_PKL, CICIDS2018_CSV_DIR, CICIDS2018_PARQUET_DIR,
    GAT_LSTM_CONFIG,
)

SEQUENCE_LENGTH = GAT_LSTM_CONFIG["sequence_length"]

# ══════════════════════════════════════════════════════════════════════════════
# GAT-LSTM Graph Dataset (Salvaged — minimal edits for config integration)
# ══════════════════════════════════════════════════════════════════════════════

def robust_graph_to_pyg(nx_graph: nx.DiGraph, features=GATLSTM_FEATURES) -> Data:
    """Convert a single pre-scaled NetworkX graph to a PyG Data object."""
    if len(nx_graph.nodes()) == 0:
        return None
    node_features = [
        [float(nx_graph.nodes[n].get(f, 0.0)) for f in features]
        for n in nx_graph.nodes()
    ]
    x        = torch.tensor(node_features, dtype=torch.float32)
    node_map = {n: i for i, n in enumerate(nx_graph.nodes())}
    edges    = [[node_map[s], node_map[d]] for s, d in nx_graph.edges()]
    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
    return Data(x=x, edge_index=edge_index)


class GraphSequenceDataset(Dataset):
    """
    Builds sliding windows of SEQUENCE_LENGTH graph snapshots.
    Each sample is (list[PyG Data], int label).
    AmbiguityFilter support preserved from old/train_MC.py.
    """

    def __init__(self, graph_snapshots: list, ambiguity_filter=None,
                 features: list = GATLSTM_FEATURES,
                 label_map: dict = CICIDS2017_LABEL_MAP):
        self.samples            = []
        self.ambiguous_indices  = set()

        for i in tqdm(range(len(graph_snapshots) - SEQUENCE_LENGTH + 1),
                      desc="Building graph sequences"):
            seq_raw = graph_snapshots[i: i + SEQUENCE_LENGTH]
            seq_pyg = [robust_graph_to_pyg(g['graph'], features) for g in seq_raw]

            if any(g is None or g.x is None or g.x.size(0) == 0 for g in seq_pyg):
                continue

            all_labels = []
            for g_data in seq_raw:
                if 'graph' in g_data and nx.is_directed(g_data['graph']):
                    all_labels.extend(
                        nx.get_edge_attributes(g_data['graph'], 'label_id',
                                               default=0).values()
                    )

            if not all_labels:
                continue

            seq_label = 0
            if any(l != 0 for l in all_labels):
                seq_label = max(l for l in all_labels if l != 0)

            idx = len(self.samples)
            self.samples.append((seq_pyg, seq_label))

            if ambiguity_filter and seq_label == 0:
                if ambiguity_filter.is_ambiguous(seq_pyg, seq_label):
                    self.ambiguous_indices.add(idx)

        if ambiguity_filter:
            print(f"[dataset] {len(self.ambiguous_indices)} ambiguous BENIGN samples flagged.")

    def __len__(self):  return len(self.samples)
    def __getitem__(self, idx): return self.samples[idx]


def collate_sequences(batch):
    """Custom collate for GraphSequenceDataset → batched PyG object."""
    sequences, labels    = zip(*batch)
    graphs_flat          = [g for seq in sequences for g in seq]
    batched              = Batch.from_data_list(graphs_flat)
    batched.num_sequences = len(sequences)
    return batched, torch.tensor(labels, dtype=torch.long)


# ══════════════════════════════════════════════════════════════════════════════
# SST Tabular Dataset (New — CIC-IDS-2018)
# ══════════════════════════════════════════════════════════════════════════════

BENIGN_LABEL_2018 = "Benign"

def _normalise_col(name: str) -> str:
    """Lowercase + replace spaces/dashes with underscores."""
    return name.strip().lower().replace(' ', '_').replace('-', '_')


class CICFlowDataset(Dataset):
    """
    Reads CIC-IDS-2018 Parquet or CSV files into a flat tabular Dataset.

    Each sample is:
        x     : (F,)  float32 tensor of CICIDS2018_FEATURES (already normalised)
        label : int   class index (0 = Benign)

    Parameters
    ----------
    data_dir    : directory with .parquet or .csv files
    scaler      : fitted sklearn StandardScaler (if None, data is used raw)
    benign_only : if True, only return Benign rows (for self-supervised pre-training)
    file_ext    : 'parquet' or 'csv'
    """

    def __init__(self, data_dir: str, scaler=None,
                 benign_only: bool = False,
                 file_ext: str = 'parquet',
                 label_map: dict = CICIDS2018_LABEL_MAP,
                 features: list = CICIDS2018_FEATURES):

        self.features  = features
        self.label_map = label_map

        files = [os.path.join(data_dir, f)
                 for f in os.listdir(data_dir) if f.endswith(f'.{file_ext}')]
        if not files:
            raise FileNotFoundError(
                f"No .{file_ext} files found in {data_dir}.\n"
                "Run src/spark_pipeline.py first to generate Parquet files."
            )

        dfs = []
        for fp in sorted(files):
            if file_ext == 'parquet':
                dfs.append(pd.read_parquet(fp))
            else:
                dfs.append(pd.read_csv(fp, low_memory=False, encoding='latin1'))
        df = pd.concat(dfs, ignore_index=True)

        # Normalise column names
        df.columns = [_normalise_col(c) for c in df.columns]

        # Ensure feature columns exist
        missing = [f for f in features if f not in df.columns]
        if missing:
            print(f"[dataset] WARNING: {len(missing)} feature columns missing, "
                  f"filling with 0: {missing[:5]} …")
            for m in missing:
                df[m] = 0.0

        # Map labels
        label_col = 'label' if 'label' in df.columns else [c for c in df.columns if 'label' in c][0]
        df['label_id'] = df[label_col].apply(lambda x: label_map.get(str(x).strip(), 0))

        if benign_only:
            df = df[df[label_col].str.strip() == BENIGN_LABEL_2018].reset_index(drop=True)
            print(f"[dataset] Benign-only mode: {len(df):,} rows retained.")

        # Convert features to float32
        df[features] = df[features].replace([np.inf, -np.inf], np.nan).fillna(0)
        X = df[features].values.astype(np.float32)

        if scaler is not None:
            X = scaler.transform(X).astype(np.float32)

        self.X      = torch.from_numpy(X)
        self.labels = torch.from_numpy(df['label_id'].values.astype(np.int64))

        print(f"[dataset] CICFlowDataset loaded: {len(self.X):,} rows, "
              f"{X.shape[1]} features, "
              f"{len(df['label_id'].unique())} classes.")

    def __len__(self):           return len(self.X)
    def __getitem__(self, idx):  return self.X[idx], self.labels[idx]


def get_class_weights(dataset: CICFlowDataset,
                      num_classes: int) -> torch.Tensor:
    """Compute inverse-frequency class weights for CrossEntropyLoss."""
    from sklearn.utils.class_weight import compute_class_weight
    labels = dataset.labels.numpy()
    unique = np.unique(labels)
    weights = compute_class_weight('balanced', classes=unique, y=labels)
    w = torch.zeros(num_classes, dtype=torch.float32)
    for cls, wt in zip(unique, weights):
        w[cls] = wt
    return w
