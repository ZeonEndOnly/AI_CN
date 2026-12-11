import os
import pandas as pd
import numpy as np
import networkx as nx
import pickle
from tqdm import tqdm
from collections import Counter

# --- Configuration (ensure these paths are correct) ---
DATASET_DIR = r'vm_shared/CIC-IDS-2017/GeneratedLabelledFlows/TrafficLabelling'
TIME_WINDOW_SECONDS = 60
CHUNK_SIZE = 100000
OUTPUT_DIR = r'vm_shared/CIC-IDS-2017/processed_graphs_cicids'
OUTPUT_FILE = os.path.join(OUTPUT_DIR, f'graphs_cicids_multiclass_{TIME_WINDOW_SECONDS}s_window.pkl')

LABEL_MAP = {
    'BENIGN': 0, 'DDoS': 1, 'DoS Hulk': 2, 'PortScan': 3,
    'Brute Force': 4, 'Infiltration': 5, 'Bot': 6, 'Web Attack': 7,
}

# ✅ UPDATED: The full, comprehensive list of features from CIC-IDS-2017
ALL_CICIDS_FEATURES = [
    'destination port', 'flow duration', 'total fwd packets', 'total backward packets',
    'total length of fwd packets', 'total length of bwd packets', 'fwd packet length max',
    'fwd packet length min', 'fwd packet length mean', 'fwd packet length std',
    'bwd packet length max', 'bwd packet length min', 'bwd packet length mean',
    'bwd packet length std', 'flow bytes/s', 'flow packets/s', 'flow iat mean',
    'flow iat std', 'flow iat max', 'flow iat min', 'fwd iat total', 'fwd iat mean',
    'fwd iat std', 'fwd iat max', 'fwd iat min', 'bwd iat total', 'bwd iat mean',
    'bwd iat std', 'bwd iat max', 'bwd iat min', 'fwd psh flags', 'bwd psh flags',
    'fwd urg flags', 'bwd urg flags', 'fwd header length', 'bwd header length',
    'fwd packets/s', 'bwd packets/s', 'min packet length', 'max packet length',
    'packet length mean', 'packet length std', 'packet length variance',
    'fin flag count', 'syn flag count', 'rst flag count', 'psh flag count',
    'ack flag count', 'urg flag count', 'cwe flag count', 'ece flag count',
    'down/up ratio', 'average packet size', 'avg fwd segment size',
    'avg bwd segment size', 'fwd avg bytes/bulk',
    'fwd avg packets/bulk', 'fwd avg bulk rate', 'bwd avg bytes/bulk',
    'bwd avg packets/bulk', 'bwd avg bulk rate', 'subflow fwd packets',
    'subflow fwd bytes', 'subflow bwd packets', 'subflow bwd bytes',
    'init_win_bytes_forward', 'init_win_bytes_backward', 'act_data_pkt_fwd',
    'min_seg_size_forward', 'active mean', 'active std', 'active max',
    'active min', 'idle mean', 'idle std', 'idle max', 'idle min'
]


# ✅ UPDATED: Expanded clipping bounds for the new features
FEATURE_CLIP_BOUNDS = {
    # Basic Flow
    'flow duration': (0, 120 * 1e6), # Max duration is 120s in microseconds
    'total fwd packets': (0, 2e5),
    'total backward packets': (0, 3e5),
    'total length of fwd packets': (0, 2e8),
    'total length of bwd packets': (0, 2e9),
    'flow bytes/s': (0, 1e9),
    'flow packets/s': (0, 2e6),
    # Packet Lengths
    'fwd packet length max': (0, 10000), 'fwd packet length min': (0, 2000),
    'fwd packet length mean': (0, 6000), 'fwd packet length std': (0, 3000),
    'bwd packet length max': (0, 10000), 'bwd packet length min': (0, 2000),
    'bwd packet length mean': (0, 6000), 'bwd packet length std': (0, 3000),
    'min packet length': (0, 2000), 'max packet length': (0, 10000),
    'packet length mean': (0, 6000), 'packet length std': (0, 3000),
    'packet length variance': (0, 1e7),
    # IATs (Inter-Arrival Times)
    'flow iat mean': (0, 1e8), 'flow iat std': (0, 5e7),
    'flow iat max': (0, 120 * 1e6), 'flow iat min': (0, 1e8),
    'fwd iat total': (0, 120 * 1e6), 'fwd iat mean': (0, 1e8),
    'fwd iat std': (0, 5e7), 'fwd iat max': (0, 120 * 1e6), 'fwd iat min': (0, 1e8),
    'bwd iat total': (0, 120 * 1e6), 'bwd iat mean': (0, 1e8),
    'bwd iat std': (0, 5e7), 'bwd iat max': (0, 120 * 1e6), 'bwd iat min': (0, 1e8),
    # Flags and Ratios (Flags are counts, so large upper bound is safe)
    'fwd psh flags': (0, 1), 'bwd psh flags': (0, 1), # These are often binary per flow
    'fwd urg flags': (0, 1), 'bwd urg flags': (0, 1),
    'fin flag count': (0, 10000), 'syn flag count': (0, 10000), 'rst flag count': (0, 10000),
    'psh flag count': (0, 10000), 'ack flag count': (0, 10000), 'urg flag count': (0, 10000),
    'cwe flag count': (0, 10000), 'ece flag count': (0, 10000),
    'down/up ratio': (0, 100),
    # Active/Idle (in microseconds)
    'active mean': (0, 1e8), 'active std': (0, 5e7), 'active max': (0, 1e8), 'active min': (0, 1e8),
    'idle mean': (0, 120 * 1e6), 'idle std': (0, 5e7), 'idle max': (0, 120 * 1e6), 'idle min': (0, 120 * 1e6),
}


def clean_and_clip(df):
    for feat in ALL_CICIDS_FEATURES:
        if feat in df.columns:
            # Replace inf and -inf with NaN, then fill NaN with 0
            df[feat].replace([np.inf, -np.inf], np.nan, inplace=True)
            df[feat].fillna(0, inplace=True)
            
            # Clip values to defined bounds
            lower, upper = FEATURE_CLIP_BOUNDS.get(feat, (None, None))
            if lower is not None or upper is not None:
                df[feat] = df[feat].clip(lower=lower, upper=upper)
    return df

def assign_node_features_from_edges(G):
    for feat in ALL_CICIDS_FEATURES:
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
    # ✅ UPDATED: Use the comprehensive feature list for column selection
    columns_to_use = [
        'flow id', 'source ip', 'source port', 'destination ip', 'destination port', 
        'protocol', 'timestamp', *ALL_CICIDS_FEATURES, 'label'
    ]
    
    total_rows = 0
    for file in files:
        if verbose:
            print(f"Processing {os.path.basename(file)}")
        
        try:
            chunks = pd.read_csv(file, chunksize=CHUNK_SIZE, encoding='latin1', low_memory=False)
            for chunk in tqdm(chunks, desc=os.path.basename(file)):
                chunk.columns = chunk.columns.str.strip().str.lower()

                # Robustly handle missing columns by creating them with default values
                for col in columns_to_use:
                    if col not in chunk.columns:
                        if col in ['source ip', 'destination ip', 'label', 'timestamp', 'flow id']:
                            chunk[col] = 'UNKNOWN'
                        else: # Assume numeric for all other features
                            chunk[col] = 0
                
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
        print("No valid data was processed successfully. Exiting.")
        return

    print(f"\nLoaded {total_rows} valid rows from all files.")
    
    df = pd.concat(all_chunks, ignore_index=True)
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    df.dropna(subset=['timestamp'], inplace=True) # Final check for valid timestamps
    df = df.sort_values('timestamp').reset_index(drop=True)
    df['time_window'] = df['timestamp'].dt.floor(f'{TIME_WINDOW_SECONDS}s')

    grouped = df.groupby('time_window')
    graph_snapshots = []
    label_counter = Counter()

    for window_start, group in tqdm(grouped, desc="Building graph snapshots"):
        G = nx.DiGraph()
        for _, row in group.iterrows():
            if row['source ip'] == 'UNKNOWN' or row['destination ip'] == 'UNKNOWN':
                continue

            src = row['source ip']
            dst = row['destination ip']
            G.add_node(src)
            G.add_node(dst)
            
            label_text = row['label'] if pd.notna(row['label']) else 'BENIGN'
            label = LABEL_MAP.get(label_text, 0) # Default to BENIGN
            
            # ✅ UPDATED: Use the comprehensive feature list for edge attributes
            edge_attrs = {feat: row[feat] for feat in ALL_CICIDS_FEATURES}
            edge_attrs['label_id'] = label
            G.add_edge(src, dst, **edge_attrs)
            label_counter[label] += 1
            
        if G.number_of_nodes() > 0:
            G = assign_node_features_from_edges(G)
            graph_snapshots.append({'timestamp': window_start, 'graph': G})

    # Print final summary statistics
    print("\n--- Summary of Processed Edge Labels ---")
    total_labels = sum(label_counter.values())
    if total_labels > 0:
        for lbl, cnt in sorted(label_counter.items()):
            label_name = [k for k,v in LABEL_MAP.items() if v==lbl][0]
            pct = (cnt / total_labels) * 100
            print(f"   Label {lbl} ({label_name}): {cnt} edges ({pct:.4f}%)")
    else:
        print("No labeled edges were created.")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(OUTPUT_FILE, 'wb') as f:
        pickle.dump(graph_snapshots, f)
    print(f"\nGraphs with {len(ALL_CICIDS_FEATURES)} features saved at {OUTPUT_FILE}")

if __name__ == '__main__':
    create_graph_pipeline()