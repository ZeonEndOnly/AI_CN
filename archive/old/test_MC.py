import torch
import pickle
import numpy as np
import argparse
import os
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
import networkx as nx
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool
from torch_geometric.data import Data, Batch
from torch.utils.data import DataLoader, Subset

# --- Configuration (matching train_MC.py) ---
MODEL_SAVE_PATH = 'gat_lstm_final_tuned_model.pth' # Must match filename from train_MC.py
SCALER_SAVE_PATH = 'standard_feature_scaler.pkl'
AMBIGUITY_FILTER_SAVE_PATH = 'ambiguity_filter.pkl' # Not used here, but kept for context
TEST_DATASET_LOAD_PATH = 'independent_test_dataset.pkl' # New: Path to load the independent test set

# --- Constants (matching train_MC.py) ---
SEQUENCE_LENGTH = 15
EDGE_FEATURES = [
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
CLASS_LABELS = {
    0: 'BENIGN', 1: 'DDoS', 2: 'DoS Hulk', 3: 'PortScan',
    4: 'Brute Force', 5: 'Infiltration', 6: 'Bot', 7: 'Web Attack',
}
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- Model Definitions ---
class AdvancedGATEncoder(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, heads=2, dropout=0.3):
        super().__init__()
        self.gat1 = GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout)
        self.bn1 = nn.BatchNorm1d(hidden_channels * heads)
        self.gat2 = GATConv(hidden_channels * heads, out_channels, heads=1, dropout=dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        x = self.gat1(x, edge_index)
        x = self.bn1(x)
        x = F.elu(x)
        x = self.dropout(x)
        x = self.gat2(x, edge_index)
        return x

class GAT_LSTM_Classifier(nn.Module):
    def __init__(self, in_channels, gat_out, lstm_hidden, num_classes, dropout=0.3, heads=2):
        super().__init__()
        self.gnn = AdvancedGATEncoder(in_channels, gat_out, gat_out, heads=heads, dropout=dropout)
        self.lstm = nn.LSTM(
            input_size=gat_out, hidden_size=lstm_hidden, num_layers=2,
            batch_first=True, dropout=dropout, bidirectional=True,
        )
        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden * 2, 128),
            nn.ReLU(),
            nn.LayerNorm(128),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    # ✅ --- CORRECTED: Only return logits in test_MC.py's model forward method ---
    def forward(self, graph_batch):
        gnn_embeds = self.gnn(graph_batch.x, graph_batch.edge_index)
        graph_embeds = global_mean_pool(gnn_embeds, graph_batch.batch)
        num_sequences = graph_batch.num_sequences
        sequences = graph_embeds.view(num_sequences, SEQUENCE_LENGTH, -1)
        _, (hidden, _) = self.lstm(sequences)
        final_hidden = torch.cat([hidden[-2,:,:], hidden[-1,:,:]], dim=1)
        logits = self.classifier(final_hidden)
        return logits # <-- Only return logits here
    # --- END CORRECTION ---

# --- Data Preprocessing Helper (from train_MC.py, needed for robust_graph_to_pyg_data) ---
def robust_graph_to_pyg_data(nx_graph):
    if len(nx_graph.nodes()) == 0: return None
    node_features = [[float(nx_graph.nodes[node].get(feat, 0.0)) for feat in EDGE_FEATURES] for node in nx_graph.nodes()]
    x = torch.tensor(node_features, dtype=torch.float32)
    node_map = {n: i for i, n in enumerate(nx_graph.nodes())}
    edges = [[node_map[src], node_map[dst]] for src, dst in nx_graph.edges()]
    edge_index = torch.empty((2, 0), dtype=torch.long) if not edges else torch.tensor(edges, dtype=torch.long).t().contiguous()
    return Data(x=x, edge_index=edge_index)

# ✅ --- GraphSequenceDataset class definition ---
# Copied directly from train_MC.py
class GraphSequenceDataset(torch.utils.data.Dataset):
    """Creates sequences of graphs from the pre-processed snapshot list."""
    def __init__(self, graph_snapshots, ambiguity_filter=None): 
        self.samples = []
        
        print("Processing graph snapshots into sequences for test set...") 
        for i in tqdm(range(len(graph_snapshots) - SEQUENCE_LENGTH + 1), desc="Sequences"):
            seq_raw = graph_snapshots[i:i+SEQUENCE_LENGTH]
            seq_pyg = [robust_graph_to_pyg_data(g['graph']) for g in seq_raw]
            if any(g is None or g.x is None or g.x.size(0) == 0 for g in seq_pyg): continue

            all_labels_in_seq = []
            for g_data in seq_raw:
                if 'graph' in g_data and nx.is_directed(g_data['graph']):
                    all_labels_in_seq.extend(nx.get_edge_attributes(g_data['graph'], 'label_id', default=0).values())

            if not all_labels_in_seq: continue
            
            seq_label = 0
            if any(label != 0 for label in all_labels_in_seq):
                seq_label = max(l for l in all_labels_in_seq if l != 0)
            
            self.samples.append((seq_pyg, seq_label))
            
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx): return self.samples[idx]
# --- END OF ADDED CLASS ---

# --- Collate Function (identical to train_MC.py) ---
def collate_sequences(batch):
    sequences, labels = zip(*batch)
    graphs_to_batch = [graph for seq in sequences for graph in seq]
    batched_graphs = Batch.from_data_list(graphs_to_batch)
    batched_graphs.num_sequences = len(sequences)
    return batched_graphs, torch.tensor(labels, dtype=torch.long)

def main(args):
    print(f"Using device: {DEVICE}")
    print("Loading pre-trained model and scaler...")

    # Load the scaler
    try:
        with open(SCALER_SAVE_PATH, "rb") as fs:
            scaler = pickle.load(fs)
    except FileNotFoundError:
        print(f"Error: Scaler file not found at {SCALER_SAVE_PATH}. Cannot proceed.")
        return

    # Initialize model with the same architecture parameters as training
    model = GAT_LSTM_Classifier(
        in_channels=len(EDGE_FEATURES), gat_out=args.gat_out,
        lstm_hidden=args.lstm_hidden, num_classes=len(CLASS_LABELS),
        dropout=args.dropout, heads=args.heads 
    ).to(DEVICE)

    # Load the best model weights
    try:
        model.load_state_dict(torch.load(MODEL_SAVE_PATH))
    except FileNotFoundError:
        print(f"Error: Model file not found at {MODEL_SAVE_PATH}. Please train the model first.")
        return
    model.eval() # Set model to evaluation mode

    print("Loading independent test dataset...")
    try:
        with open(TEST_DATASET_LOAD_PATH, "rb") as f:
            test_dataset = pickle.load(f) 
    except FileNotFoundError:
        print(f"Error: Independent test dataset not found at {TEST_DATASET_LOAD_PATH}.")
        print("Please ensure 'train_MC.py' has been run to create this file.")
        return
    except AttributeError as e:
         print(f"Pickle loading error: {e}. Ensure 'GraphSequenceDataset' class definition is present in test_MC.py.")
         return

    print(f"\nLoaded an independent test set with {len(test_dataset)} sequences.")

    # Create DataLoader for the test set
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_sequences, num_workers=args.num_workers, pin_memory=True)

    print("\nRunning evaluation:")
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batched_sequences, labels in tqdm(test_loader):
            batched_sequences = batched_sequences.to(DEVICE)
            labels = labels.to(DEVICE)

            # ✅ --- CORRECTED: Only unpack one value now ---
            logits = model(batched_sequences) # No longer unpacking 'graph_embeds'
            # --- END CORRECTION ---
            
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

    print("\n==================================================")
    print("                GAT-LSTM MODEL TEST REPORT         ")
    print("==================================================")

    print("\n--- Classification Report ---")
    unique_classes_in_report = sorted(list(set(all_labels) | set(all_preds)))
    target_names = [CLASS_LABELS.get(i, f"Unknown-{i}") for i in unique_classes_in_report]
    print(classification_report(all_labels, all_preds,
                                target_names=target_names,
                                zero_division=0))

    print("\n--- Confusion Matrix ---")
    print(confusion_matrix(all_labels, all_preds))

    print("\n==================================================")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Test a GAT-LSTM model.')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for testing.')
    parser.add_argument('--gat_out', type=int, default=64, help='Output dimension of GAT layers (must match training).')
    parser.add_argument('--lstm_hidden', type=int, default=96, help='Hidden dimension of LSTM layers (must match training).')
    parser.add_argument('--heads', type=int, default=2, help='Number of attention heads in GAT (must match training).')
    parser.add_argument('--dropout', type=float, default=0.3, help='Dropout rate (must match training).')
    parser.add_argument('--num_workers', type=int, default=0, help='Number of workers for DataLoader. Set to 0 for single-process loading (often best on Windows/VMs).')
    
    args = parser.parse_args()
    main(args)