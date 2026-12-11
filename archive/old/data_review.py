import pickle
import networkx as nx
import pandas as pd
from collections import Counter

GRAPH_DATA_PATH = 'vm_shared\CIC-IDS-2017\processed_graphs_cicids\graphs_cicids_all_days_60s_window.pkl'
FEATURES = ['flow_pkts_s', 'protocol', 'duration', 'flow_byts_s']

def analyze_dataset():
    with open(GRAPH_DATA_PATH, 'rb') as f:
        graph_snapshots = pickle.load(f)

    print(f"Total graph snapshots: {len(graph_snapshots)}\n")

    total_nodes = 0
    total_edges = 0
    all_node_features = []
    label_counts = Counter()
    graphs_with_no_edges = 0

    for i, snap in enumerate(graph_snapshots[:50]):  # inspect first 50 snapshots
        G = snap['graph']

        num_nodes = G.number_of_nodes()
        num_edges = G.number_of_edges()
        total_nodes += num_nodes
        total_edges += num_edges

        if num_edges == 0:
            graphs_with_no_edges += 1

        # Collect node features
        for node in G.nodes():
            attrs = G.nodes[node]
            features = tuple(attrs.get(f, None) for f in FEATURES)
            all_node_features.append(features)

        # Count labels on edges
        for _,_,data in G.edges(data=True):
            label = data.get('label', 'UNKNOWN')
            label_counts[label.upper()] += 1

    print(f"Graphs with no edges in first 50 snapshots: {graphs_with_no_edges}")
    print(f"Average nodes per graph: {total_nodes / 50:.2f}")
    print(f"Average edges per graph: {total_edges / 50:.2f}")
    print("\nSample node features (first 10 nodes):")
    for feat in all_node_features[:10]:
        print(feat)

    # Feature completeness: any missing?
    missing_counts = {f:0 for f in FEATURES}
    for feat_tuple in all_node_features:
        for idx, value in enumerate(feat_tuple):
            if value is None:
                missing_counts[FEATURES[idx]] += 1
    print("\nMissing feature counts across sampled nodes:", missing_counts)

    # Summary of edge labels
    print("\nEdge label distribution:")
    for label, count in label_counts.most_common():
        print(f"{label}: {count}")

if __name__ == "__main__":
    analyze_dataset()
