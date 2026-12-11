"""
graph_pipeline.py — Salvaged & cleaned from old/graph_MC.py
Converts CIC-IDS-2017 raw CSVs into time-windowed NetworkX graph snapshots.
The output .pkl is already present at CICIDS2017_GRAPHS_PKL (no need to re-run),
but this script is kept for transparency and reproducibility.

Usage (if re-running):
    python src/graph_pipeline.py
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import networkx as nx
import pickle
from tqdm import tqdm
from collections import Counter
from src.config import (
    CICIDS2017_CSV_DIR, CICIDS2017_GRAPHS_PKL,
    GATLSTM_FEATURES, CICIDS2017_LABEL_MAP
)

# ─── Parameters ───────────────────────────────────────────────────────────────
TIME_WINDOW_SECONDS = 60
CHUNK_SIZE = 100_000

FEATURE_CLIP_BOUNDS = {
    'flow duration':               (0, 120 * 1e6),
    'total fwd packets':           (0, 2e5),
    'total backward packets':      (0, 3e5),
    'total length of fwd packets': (0, 2e8),
    'total length of bwd packets': (0, 2e9),
    'flow bytes/s':                (0, 1e9),
    'flow packets/s':              (0, 2e6),
}

COLUMNS_TO_USE = [
    'flow id', 'source ip', 'source port', 'destination ip',
    'protocol', 'timestamp', *GATLSTM_FEATURES, 'label'
]


def clean_and_clip(df: pd.DataFrame) -> pd.DataFrame:
    for feat in GATLSTM_FEATURES:
        if feat in df.columns:
            df[feat] = df[feat].replace([np.inf, -np.inf], np.nan).fillna(0)
            lo, hi = FEATURE_CLIP_BOUNDS.get(feat, (None, None))
            if lo is not None or hi is not None:
                df[feat] = df[feat].clip(lower=lo, upper=hi)
    return df


def create_graph_snapshots(csv_dir: str = CICIDS2017_CSV_DIR,
                           output_pkl: str = CICIDS2017_GRAPHS_PKL,
                           time_window_s: int = TIME_WINDOW_SECONDS,
                           verbose: bool = True) -> None:
    """
    Reads all CIC-IDS-2017 CSV files chunk-by-chunk, builds directed
    NetworkX graphs per time-window, and pickles the snapshot list.
    Already-processed data lives at CICIDS2017_GRAPHS_PKL; call this only
    if you need to regenerate.
    """
    files = [os.path.join(csv_dir, f)
             for f in os.listdir(csv_dir) if f.endswith('.csv')]
    if not files:
        print(f"[graph_pipeline] No CSV files found in {csv_dir}")
        return

    all_chunks = []
    total_rows = 0

    for file in files:
        if verbose:
            print(f"[graph_pipeline] Reading {os.path.basename(file)} …")
        try:
            for chunk in tqdm(pd.read_csv(file, chunksize=CHUNK_SIZE,
                                          encoding='latin1', low_memory=False),
                              desc=os.path.basename(file)):
                chunk.columns = chunk.columns.str.strip().str.lower()
                # Fill missing columns
                for col in COLUMNS_TO_USE:
                    if col not in chunk.columns:
                        chunk[col] = ('UNKNOWN'
                                      if col in {'source ip', 'destination ip',
                                                  'label', 'timestamp', 'flow id'}
                                      else 0)
                filtered = chunk[COLUMNS_TO_USE].copy()
                filtered = clean_and_clip(filtered)
                filtered.dropna(subset=['timestamp', 'source ip', 'destination ip'],
                                inplace=True)
                filtered = filtered[filtered['timestamp'] != 'UNKNOWN']
                total_rows += len(filtered)
                all_chunks.append(filtered)
        except Exception as exc:
            print(f"[graph_pipeline] ERROR reading {os.path.basename(file)}: {exc}")
            continue

    if not all_chunks:
        print("[graph_pipeline] No valid data found. Aborting.")
        return

    print(f"[graph_pipeline] Loaded {total_rows:,} valid rows.")
    df = pd.concat(all_chunks, ignore_index=True)
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    df.dropna(subset=['timestamp'], inplace=True)
    df = df.sort_values('timestamp').reset_index(drop=True)
    df['time_window'] = df['timestamp'].dt.floor(f'{time_window_s}s')

    graph_snapshots = []
    label_counter   = Counter()

    for window_start, group in tqdm(df.groupby('time_window'),
                                    desc="Building graph snapshots"):
        group = group[
            (group['source ip'] != 'UNKNOWN') &
            (group['destination ip'] != 'UNKNOWN')
        ].copy()
        if group.empty:
            continue

        group['label_id'] = group['label'].apply(lambda x: CICIDS2017_LABEL_MAP.get(x, 0))

        G = nx.from_pandas_edgelist(
            group,
            source='source ip',
            target='destination ip',
            edge_attr=GATLSTM_FEATURES + ['label_id'],
            create_using=nx.DiGraph()
        )
        label_counter.update(group['label_id'])

        # Vectorised node-feature aggregation (in + out)
        src_feats  = group.groupby('source ip')[GATLSTM_FEATURES].sum()
        dst_feats  = group.groupby('destination ip')[GATLSTM_FEATURES].sum()
        node_feats = src_feats.add(dst_feats, fill_value=0)
        nx.set_node_attributes(G, node_feats.to_dict('index'))

        graph_snapshots.append({'timestamp': window_start, 'graph': G})

    print("\n[graph_pipeline] Label distribution:")
    total = sum(label_counter.values())
    for lbl_id, cnt in sorted(label_counter.items()):
        name = [k for k, v in CICIDS2017_LABEL_MAP.items() if v == lbl_id][0]
        print(f"   {lbl_id:2d} ({name:20s}): {cnt:>10,}  ({cnt/total*100:.2f}%)")

    os.makedirs(os.path.dirname(output_pkl), exist_ok=True)
    with open(output_pkl, 'wb') as f:
        pickle.dump(graph_snapshots, f)
    print(f"[graph_pipeline] Saved {len(graph_snapshots)} snapshots → {output_pkl}")


if __name__ == '__main__':
    create_graph_snapshots()
