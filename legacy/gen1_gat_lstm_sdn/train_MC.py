import torch
import pickle
import numpy as np
import argparse
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from tqdm import tqdm
import networkx as nx
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool
from torch_geometric.data import Data, Batch
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from sklearn.decomposition import PCA # For AmbiguityFilter

# --- Configuration ---
DEFAULT_DATASET_PATH = r'vm_shared/CIC-IDS-2017/processed_graphs_cicids/graphs_cicids_multiclass_60s_window_RYU_ALIGNED.pkl'
MODEL_SAVE_PATH = 'gat_lstm_final_tuned_model.pth'
SCALER_SAVE_PATH = 'standard_feature_scaler.pkl'
AMBIGUITY_FILTER_SAVE_PATH = 'ambiguity_filter.pkl'
TEST_DATASET_SAVE_PATH = 'independent_test_dataset.pkl' # New: Path to save the independent test set

# --- Constants ---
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

# --- Model Definitions (unchanged) ---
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

    def forward(self, graph_batch):
        gnn_embeds = self.gnn(graph_batch.x, graph_batch.edge_index)
        graph_embeds = global_mean_pool(gnn_embeds, graph_batch.batch)
        num_sequences = graph_batch.num_sequences
        sequences = graph_embeds.view(num_sequences, SEQUENCE_LENGTH, -1)
        _, (hidden, _) = self.lstm(sequences)
        final_hidden = torch.cat([hidden[-2,:,:], hidden[-1,:,:]], dim=1)
        logits = self.classifier(final_hidden)
        return logits, graph_embeds

# --- Data Preprocessing Functions (unchanged, except for a minor robustness check) ---
def extract_all_node_features(graph_snapshots):
    """Extracts features from all nodes across all graphs for scaler fitting."""
    node_mat = []
    for g_data in tqdm(graph_snapshots, desc="Extracting features for scaler"):
        nx_graph = g_data['graph']
        node_mat.extend([
            [float(nx_graph.nodes[node].get(feat, 0.0)) for feat in EDGE_FEATURES]
            for node in nx_graph.nodes()
        ])
    return np.array(node_mat)

def scale_and_cache_node_features(graph_snapshots, scaler):
    """Applies the fitted scaler to all node features in-place."""
    print("Applying scaler and caching node features...")
    for g_data in tqdm(graph_snapshots):
        nx_graph = g_data['graph']
        nodes = list(nx_graph.nodes())
        if not nodes: continue
        node_features = np.array([
            [float(nx_graph.nodes[node].get(feat, 0.0)) for feat in EDGE_FEATURES]
            for node in nodes
        ])
        if node_features.size == 0: continue # Robustness check
        scaled_features = scaler.transform(node_features)
        for idx, node in enumerate(nodes):
            for feat_idx, feat in enumerate(EDGE_FEATURES):
                nx_graph.nodes[node][feat] = float(scaled_features[idx, feat_idx])

def robust_graph_to_pyg_data(nx_graph):
    """Converts a single pre-scaled NetworkX graph to a PyG Data object."""
    if len(nx_graph.nodes()) == 0: return None
    node_features = [[float(nx_graph.nodes[node].get(feat, 0.0)) for feat in EDGE_FEATURES] for node in nx_graph.nodes()]
    x = torch.tensor(node_features, dtype=torch.float32)
    node_map = {n: i for i, n in enumerate(nx_graph.nodes())}
    edges = [[node_map[src], node_map[dst]] for src, dst in nx_graph.edges()]
    edge_index = torch.empty((2, 0), dtype=torch.long) if not edges else torch.tensor(edges, dtype=torch.long).t().contiguous()
    return Data(x=x, edge_index=edge_index)

# --- Ambiguity Filtering Logic (unchanged) ---
class AmbiguityFilter:
    def __init__(self, gnn_encoder, num_components=5, threshold=0.1, class_labels=CLASS_LABELS):
        self.gnn_encoder = gnn_encoder.to(DEVICE)
        self.gnn_encoder.eval()
        self.pca = PCA(n_components=num_components)
        self.centroids = {}
        self.threshold = threshold
        self.class_labels = class_labels

    def fit(self, graph_sequences, labels):
        print("\nFitting Ambiguity Filter...")
        all_embeddings = []
        all_labels = []
        with torch.no_grad():
            for seq_graphs, label in tqdm(zip(graph_sequences, labels), total=len(graph_sequences), desc="Generating embeddings for filter"):
                if not seq_graphs: continue
                batched_pyg_graphs = Batch.from_data_list(seq_graphs)
                x_cuda = batched_pyg_graphs.x.to(DEVICE)
                edge_index_cuda = batched_pyg_graphs.edge_index.to(DEVICE)
                batch_cuda = batched_pyg_graphs.batch.to(DEVICE)
                gnn_embeds = self.gnn_encoder(x_cuda, edge_index_cuda)
                graph_embeds = global_mean_pool(gnn_embeds, batch_cuda).cpu().numpy()
                if graph_embeds.shape[0] == 0: continue
                last_graph_embedding = graph_embeds[-1, :]
                all_embeddings.append(last_graph_embedding)
                all_labels.append(label)

        if not all_embeddings:
            print("Warning: No embeddings generated for Ambiguity Filter. Filter will be inactive.")
            return

        all_embeddings = np.array(all_embeddings)
        all_labels = np.array(all_labels)
        if all_embeddings.shape[0] < self.pca.n_components:
             print(f"Warning: Fewer samples ({all_embeddings.shape[0]}) than PCA components ({self.pca.n_components}). Reducing components.")
             self.pca.n_components = max(1, all_embeddings.shape[0])

        print("Fitting PCA...")
        self.pca.fit(all_embeddings)
        pca_embeddings = self.pca.transform(all_embeddings)

        print("Computing class centroids...")
        for label_val in np.unique(all_labels):
            class_pca_embeds = pca_embeddings[all_labels == label_val]
            if len(class_pca_embeds) > 0:
                self.centroids[label_val] = np.mean(class_pca_embeds, axis=0)
                print(f"  Centroid for {self.class_labels.get(label_val)} (Label {label_val}) computed.")
            else:
                self.centroids[label_val] = None
        print("Ambiguity Filter fitted successfully.")

    def is_ambiguous(self, graph_sequence, actual_label):
        if actual_label != 0: return False
        if not graph_sequence: return False

        last_graph_pyg = graph_sequence[-1]
        if last_graph_pyg is None or last_graph_pyg.x is None or last_graph_pyg.x.size(0) == 0:
            return False

        with torch.no_grad():
            x = last_graph_pyg.x.to(DEVICE)
            edge_index = last_graph_pyg.edge_index.to(DEVICE)
            batch = torch.zeros(x.size(0), dtype=torch.long, device=DEVICE)
            gnn_embeds = self.gnn_encoder(x, edge_index)
            graph_embed = global_mean_pool(gnn_embeds, batch).cpu().numpy().flatten()
            if graph_embed.size == 0: return False

        pca_embed = self.pca.transform(graph_embed.reshape(1, -1)).flatten()
        min_attack_dist = float('inf')
        for label_val, centroid in self.centroids.items():
            if label_val != 0 and centroid is not None:
                dist = np.linalg.norm(pca_embed - centroid)
                min_attack_dist = min(min_attack_dist, dist)

        return min_attack_dist < self.threshold

# --- Dataset and DataLoader (unchanged) ---
class GraphSequenceDataset(torch.utils.data.Dataset):
    """Creates sequences of graphs from the pre-processed snapshot list with optional ambiguity filtering."""
    def __init__(self, graph_snapshots, ambiguity_filter=None):
        self.samples = []
        self.ambiguous_indices = set()

        print("Creating graph sequences...")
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

            sample_index = len(self.samples)
            self.samples.append((seq_pyg, seq_label))

            if ambiguity_filter and seq_label == 0:
                if ambiguity_filter.is_ambiguous(seq_pyg, seq_label):
                    self.ambiguous_indices.add(sample_index)

        if ambiguity_filter:
            print(f"Identified {len(self.ambiguous_indices)} ambiguous BENIGN samples.")

    def __len__(self): return len(self.samples)
    def __getitem__(self, idx): return self.samples[idx]

def collate_sequences(batch):
    sequences, labels = zip(*batch)
    graphs_to_batch = [graph for seq in sequences for graph in seq]
    batched_graphs = Batch.from_data_list(graphs_to_batch)
    batched_graphs.num_sequences = len(sequences)
    return batched_graphs, torch.tensor(labels, dtype=torch.long)

# --- Training & Evaluation (unchanged) ---
def train_and_evaluate(model, train_loader, val_loader, device, criterion, num_epochs=150, lr=1e-3, weight_decay=1e-5):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_f1 = 0.0
    
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        
        for batch_idx, (batched_sequences, labels) in enumerate(tqdm(train_loader, desc=f'Training Epoch {epoch+1}')):
            batched_sequences = batched_sequences.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            logits, _ = model(batched_sequences)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        avg_loss = total_loss / max(1, len(train_loader))

        model.eval()
        all_preds, all_labels_val = [], []
        with torch.no_grad():
            for batched_sequences, labels in val_loader:
                batched_sequences = batched_sequences.to(device)
                labels = labels.to(device)
                logits, _ = model(batched_sequences)
                preds = logits.argmax(dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_labels_val.extend(labels.cpu().numpy())
        
        val_f1 = f1_score(all_labels_val, all_preds, average='weighted', zero_division=0)
        print(f"Epoch {epoch+1}/{num_epochs} - Train Loss: {avg_loss:.4f} | Validation F1: {val_f1:.4f}")
        
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"✅ New best model saved with F1 Score: {val_f1:.4f}")

    print(f"\nTraining complete. Best validation F1: {best_val_f1:.4f}")

    print("Loading best saved model state for final evaluation on validation set.")
    model.load_state_dict(torch.load(MODEL_SAVE_PATH))

    print("\n--- FINAL VALIDATION REPORT (using best model) ---")
    model.eval()
    all_preds_final, all_labels_final = [], []
    with torch.no_grad():
        for batched_sequences, labels in val_loader:
            batched_sequences = batched_sequences.to(device)
            labels = labels.to(device)
            logits, _ = model(batched_sequences)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds_final.extend(preds)
            all_labels_final.extend(labels.cpu().numpy())
    
    unique_classes_in_report = sorted(list(set(all_labels_final) | set(all_preds_final)))
    target_names = [CLASS_LABELS.get(i, f"Unknown-{i}") for i in unique_classes_in_report]
    print(classification_report(all_labels_final, all_preds_final,
                                target_names=target_names,
                                zero_division=0))
    print("\nConfusion Matrix:\n", confusion_matrix(all_labels_final, all_preds_final))

def main(args):
    print(f"Using device: {DEVICE}")
    print("Loading raw dataset...")
    with open(args.dataset_path, "rb") as f:
        graphs = pickle.load(f)

    print("Fitting feature scaler on the entire dataset (before any splits)...")
    all_node_features = extract_all_node_features(graphs)
    if all_node_features.size == 0:
        print("Error: No node features extracted. Check dataset or feature names.")
        return
    scaler = StandardScaler().fit(all_node_features)
    with open(SCALER_SAVE_PATH, "wb") as fs: pickle.dump(scaler, fs)

    scale_and_cache_node_features(graphs, scaler)

    temp_gnn_encoder = AdvancedGATEncoder(
        in_channels=len(EDGE_FEATURES), hidden_channels=args.gat_out,
        out_channels=args.gat_out, heads=args.heads, dropout=args.dropout
    ).to(DEVICE)

    temp_full_dataset = GraphSequenceDataset(graphs, ambiguity_filter=None)
    all_sequence_labels = [label for _, label in temp_full_dataset.samples]

    ambiguity_filter = None
    if args.filter_ambiguous:
        ambiguity_filter = AmbiguityFilter(temp_gnn_encoder, num_components=args.pca_components, threshold=args.ambiguity_threshold)
        ambiguity_filter.fit([s[0] for s in temp_full_dataset.samples], all_sequence_labels)
        with open(AMBIGUITY_FILTER_SAVE_PATH, "wb") as af_file: pickle.dump(ambiguity_filter, af_file)
        
    # --- NEW SPLITTING LOGIC ---
    print("\nPerforming 80/10/10 Train/Validation/Test split...")
    # First split: 90% for train+val, 10% for test
    train_val_indices, test_indices = train_test_split(
        range(len(temp_full_dataset)), test_size=0.10, stratify=all_sequence_labels, random_state=42
    )
    test_dataset_raw = Subset(temp_full_dataset, test_indices) # This is the raw test set subset
    
    # Save the independent test dataset before any further filtering
    with open(TEST_DATASET_SAVE_PATH, 'wb') as f:
        pickle.dump(test_dataset_raw, f)
    print(f"Independent test dataset saved to {TEST_DATASET_SAVE_PATH} (size: {len(test_dataset_raw)} sequences).")

    # Now split the 90% (train+val) into actual train and validation sets
    train_val_labels = [all_sequence_labels[i] for i in train_val_indices]
    train_indices, val_indices = train_test_split(
        train_val_indices, test_size=(0.10 / 0.90), stratify=train_val_labels, random_state=42 # 10% of total / 90% of total
    )

    # Recreate the full_dataset with potential ambiguity filtering, but ONLY for train/val now
    # The actual samples used will be from the indices
    full_dataset_for_train_val = GraphSequenceDataset(graphs, ambiguity_filter=ambiguity_filter)

    # Apply ambiguity filtering to the training set only
    if args.filter_ambiguous and ambiguity_filter:
        initial_train_len = len(train_indices)
        train_indices = [idx for idx in train_indices if idx not in full_dataset_for_train_val.ambiguous_indices]
        print(f"Removed {initial_train_len - len(train_indices)} ambiguous BENIGN samples from training.")

    train_dataset = Subset(full_dataset_for_train_val, train_indices)
    val_dataset = Subset(full_dataset_for_train_val, val_indices)
    
    print(f"Training set size: {len(train_dataset)} sequences.")
    print(f"Validation set size: {len(val_dataset)} sequences.")

    final_labels_for_train = [full_dataset_for_train_val.samples[i][1] for i in train_indices]

    if not final_labels_for_train or len(set(final_labels_for_train)) < 2:
        print("Error: Training set contains less than two classes after filtering or is empty. Cannot train.")
        return
        
    unique_classes, counts = np.unique(final_labels_for_train, return_counts=True)
    print("Training class distribution after filtering (if applied):", dict(zip([CLASS_LABELS.get(c,c) for c in unique_classes], counts)))

    weights = compute_class_weight(
        class_weight='balanced',
        classes=unique_classes,
        y=final_labels_for_train
    )
    class_weights = torch.zeros(len(CLASS_LABELS), dtype=torch.float32)
    class_map = {c: w for c, w in zip(unique_classes, weights)}
    for i in range(len(CLASS_LABELS)):
        class_weights[i] = class_map.get(i, 0)
    class_weights = class_weights.to(DEVICE)
    print("Calculated Class Weights:", class_weights)

    sampler_labels_for_subset = [full_dataset_for_train_val.samples[idx][1] for idx in train_indices]
    sampler_weights = [class_weights[label] for label in sampler_labels_for_subset]
    sampler = WeightedRandomSampler(sampler_weights, num_samples=len(sampler_weights), replacement=True)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=sampler, collate_fn=collate_sequences, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_sequences, num_workers=args.num_workers, pin_memory=True)

    model = GAT_LSTM_Classifier(
        in_channels=len(EDGE_FEATURES), gat_out=args.gat_out,
        lstm_hidden=args.lstm_hidden, num_classes=len(CLASS_LABELS),
        dropout=args.dropout, heads=args.heads
    ).to(DEVICE)
    
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    train_and_evaluate(model, train_loader, val_loader, DEVICE, criterion,
                       num_epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train a GAT-LSTM model for intrusion detection.')
    parser.add_argument('--dataset_path', type=str, default=DEFAULT_DATASET_PATH, help='Path to the processed graph dataset.')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for training.')
    parser.add_argument('--epochs', type=int, default=150, help='Number of training epochs.')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate.')
    parser.add_argument('--weight_decay', type=float, default=1e-5, help='L2 regularization (weight decay).')
    parser.add_argument('--gat_out', type=int, default=64, help='Output dimension of GAT layers.')
    parser.add_argument('--lstm_hidden', type=int, default=96, help='Hidden dimension of LSTM layers.')
    parser.add_argument('--heads', type=int, default=2, help='Number of attention heads in GAT.')
    parser.add_argument('--dropout', type=float, default=0.3, help='Dropout rate.')
    parser.add_argument('--num_workers', type=int, default=0, help='Number of workers for DataLoader. Set to 0 for single-process loading (often best on Windows/VMs).')

    parser.add_argument('--filter_ambiguous', action='store_true', help='Enable dynamic ambiguity filtering for BENIGN samples.')
    parser.add_argument('--pca_components', type=int, default=5, help='Number of PCA components for ambiguity filtering.')
    parser.add_argument('--ambiguity_threshold', type=float, default=1, help='Distance threshold to classify BENIGN sample as ambiguous.')

    args = parser.parse_args()
    main(args)