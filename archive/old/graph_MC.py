import os
import pandas as pd
import numpy as np
import networkx as nx
import pickle
from tqdm import tqdm
from collections import Counter

# --- Configuration ---
DATASET_DIR = r'vm_shared/CIC-IDS-2017/GeneratedLabelledFlows/TrafficLabelling'
TIME_WINDOW_SECONDS = 60
CHUNK_SIZE = 100000
OUTPUT_DIR = r'vm_shared/CIC-IDS-2017/processed_graphs_cicids'
OUTPUT_FILE = os.path.join(OUTPUT_DIR, f'graphs_cicids_multiclass_{TIME_WINDOW_SECONDS}s_window_RYU_ALIGNED.pkl')

LABEL_MAP = {
    'BENIGN': 0, 'DDoS': 1, 'DoS Hulk': 2, 'PortScan': 3,
    'Brute Force': 4, 'Infiltration': 5, 'Bot': 6, 'Web Attack': 7,
}

# The "Ryu-Obtainable" Feature Set
RYU_OBTAINABLE_FEATURES = [
    'destination port', 'flow duration', 'total fwd packets', 'total backward packets',
    'total length of fwd packets', 'total length of bwd packets', 'fwd packet length max',
    'fwd packet length min', 'fwd packet length mean', 'bwd packet length max',
    'bwd packet length min', 'bwd packet length mean', 'flow bytes/s', 'flow packets/s',
    'flow iat mean', 'flow iat max', 'flow iat min', 'fwd psh flags', 'bwd psh flags',
    'syn flag count', 'rst flag count', 'ack flag count', 'urg flag count', 'min packet length',
    'max packet length', 'packet length mean', 'packet length std', 'down/up ratio',
    'average packet size', 'avg fwd segment size', 'avg bwd segment size',
    'init_win_bytes_forward', 'init_win_bytes_backward', 'act_data_pkt_fwd',
    'min_seg_size_forward'
]

FEATURE_CLIP_BOUNDS = {
    'flow duration': (0, 120 * 1e6), 'total fwd packets': (0, 2e5), 'total backward packets': (0, 3e5),
    'total length of fwd packets': (0, 2e8), 'total length of bwd packets': (0, 2e9),
    'flow bytes/s': (0, 1e9), 'flow packets/s': (0, 2e6),
}

def clean_and_clip(df):
    for feat in RYU_OBTAINABLE_FEATURES:
        if feat in df.columns:
            df[feat] = df[feat].replace([np.inf, -np.inf], np.nan).fillna(0)
            lower, upper = FEATURE_CLIP_BOUNDS.get(feat, (None, None))
            if lower is not None or upper is not None:
                df[feat] = df[feat].clip(lower=lower, upper=upper)
    return df

# This function is no longer needed in the main loop, but can be kept for reference or other uses.
# We will calculate node features much faster using pandas.
def assign_node_features_from_edges(G):
    for feat in RYU_OBTAINABLE_FEATURES:
        vals = {}
        for node in G.nodes():
            connected = list(G.out_edges(node, data=True)) + list(G.in_edges(node, data=True))
            totals = [float(data[feat]) for _, _, data in connected if feat in data and pd.notna(data[feat])]
            vals[node] = np.mean(totals) if totals else 0.0
        nx.set_node_attributes(G, vals, feat)
    return G

def create_graph_pipeline(verbose=True):
    files = [os.path.join(DATASET_DIR, f) for f in os.listdir(DATASET_DIR) if f.endswith('.csv')]
    if not files:
        print(f"No CSV files found in {DATASET_DIR}")
        return

    all_chunks = []
    columns_to_use = [
        'flow id', 'source ip', 'source port', 'destination ip', 'protocol', 'timestamp',
        *RYU_OBTAINABLE_FEATURES, 'label'
    ]
    
    total_rows = 0
    for file in files:
        if verbose: print(f"Processing {os.path.basename(file)}")
        try:
            chunks = pd.read_csv(file, chunksize=CHUNK_SIZE, encoding='latin1', low_memory=False)
            for chunk in tqdm(chunks, desc=os.path.basename(file)):
                chunk.columns = chunk.columns.str.strip().str.lower()
                
                for col in columns_to_use:
                    if col not in chunk.columns:
                        chunk[col] = 'UNKNOWN' if col in ['source ip', 'destination ip', 'label', 'timestamp', 'flow id'] else 0
                
                filtered = chunk[columns_to_use].copy()
                filtered = clean_and_clip(filtered)
                
                filtered.dropna(subset=['timestamp', 'source ip', 'destination ip'], inplace=True)
                filtered = filtered[filtered.timestamp != 'UNKNOWN']
                
                total_rows += len(filtered)
                all_chunks.append(filtered)
        except Exception as e:
            print(f"\nERROR: Could not process file {os.path.basename(file)}. Reason: {e}")
            continue

    if not all_chunks:
        print("No valid data was processed. Exiting.")
        return

    print(f"\nLoaded {total_rows} valid rows from all files.")
    
    df = pd.concat(all_chunks, ignore_index=True)
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    df.dropna(subset=['timestamp'], inplace=True)
    df = df.sort_values('timestamp').reset_index(drop=True)
    df['time_window'] = df['timestamp'].dt.floor(f'{TIME_WINDOW_SECONDS}s')

    grouped = df.groupby('time_window')
    graph_snapshots = []
    label_counter = Counter()

    for window_start, group in tqdm(grouped, desc="Building graph snapshots"):
        # Filter out invalid IP rows before processing
        group = group[(group['source ip'] != 'UNKNOWN') & (group['destination ip'] != 'UNKNOWN')].copy()
        if group.empty:
            continue

        # ✅ --- START OF OPTIMIZED SECTION ---

        # 1. Bulk Create Graph from Edges
        # Create a temporary 'label_id' column for bulk attribute loading
        group['label_id'] = group['label'].apply(lambda x: LABEL_MAP.get(x, 0))
        
        # Add all edges and their attributes in one fast operation
        G = nx.from_pandas_edgelist(
            group,
            source='source ip',
            target='destination ip',
            edge_attr=RYU_OBTAINABLE_FEATURES + ['label_id'],
            create_using=nx.DiGraph()
        )
        
        # Update the label counter from the processed group
        label_counter.update(group['label_id'])

        # 2. Pre-calculate Node Features using Pandas (Much Faster)
        # Calculate features for outgoing flows
        source_features = group.groupby('source ip')[RYU_OBTAINABLE_FEATURES].sum()
        # Calculate features for incoming flows
        dest_features = group.groupby('destination ip')[RYU_OBTAINABLE_FEATURES].sum()
        
        # Combine incoming and outgoing features to get total node features
        node_features_df = source_features.add(dest_features, fill_value=0)
        
        # Convert the DataFrame to a dictionary format suitable for networkx
        node_attrs = node_features_df.to_dict('index')
        
        # Set all node attributes in one go
        nx.set_node_attributes(G, node_attrs)
        
        # ✅ --- END OF OPTIMIZED SECTION ---
        
        graph_snapshots.append({'timestamp': window_start, 'graph': G})


    print("\n--- Summary of Processed Edge Labels ---")
    total_labels = sum(label_counter.values())
    for lbl, cnt in sorted(label_counter.items()):
        label_name = [k for k,v in LABEL_MAP.items() if v==lbl][0]
        pct = (cnt / total_labels) * 100
        print(f"   Label {lbl} ({label_name}): {cnt} edges ({pct:.4f}%)")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(OUTPUT_FILE, 'wb') as f:
        pickle.dump(graph_snapshots, f)
    print(f"\nAligned graphs with {len(RYU_OBTAINABLE_FEATURES)} features saved at {OUTPUT_FILE}")

if __name__ == '__main__':
    create_graph_pipeline()