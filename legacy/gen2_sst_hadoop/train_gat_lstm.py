"""
train_gat_lstm.py — Train/evaluate the salvaged GAT-LSTM on CIC-IDS-2017.

This is the cleaned version of old/train_MC.py.
Key changes:
  - All hardcoded paths → src/config.py
  - AmbiguityFilter import from src/models.py
  - No logic changes to training loop or data pipeline

Usage:
    python src/train_gat_lstm.py
    python src/train_gat_lstm.py --epochs 50 --filter_ambiguous
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pickle
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.decomposition import PCA
from tqdm import tqdm
from torch_geometric.data import Batch
from torch_geometric.nn import global_mean_pool

from src.config import (
    CICIDS2017_GRAPHS_PKL, GATLSTM_FEATURES, CICIDS2017_CLASS_LABELS,
    GAT_LSTM_CONFIG, DEVICE, SEED,
    GAT_LSTM_MODEL_PATH, GAT_LSTM_SCALER_PATH, INDEP_TEST_SET_PATH,
    AMBIGUITY_FILTER_PATH, MODELS_DIR,
)
from src.models import AdvancedGATEncoder, GAT_LSTM_Classifier, build_gat_lstm
from src.dataset import GraphSequenceDataset, collate_sequences, robust_graph_to_pyg

torch.manual_seed(SEED)
np.random.seed(SEED)

NUM_CLASSES     = GAT_LSTM_CONFIG["num_classes"]
SEQ_LEN         = GAT_LSTM_CONFIG["sequence_length"]

# Output paths for the *new* trained models (don't overwrite old ones)
NEW_MODEL_PATH  = os.path.join(MODELS_DIR, "gat_lstm_retrained.pth")
NEW_SCALER_PATH = os.path.join(MODELS_DIR, "gat_lstm_scaler.pkl")
NEW_TEST_PATH   = os.path.join(MODELS_DIR, "gat_lstm_test_set.pkl")


# ─── Feature Scaling ─────────────────────────────────────────────────────────

def extract_all_node_features(graph_snapshots):
    node_mat = []
    for g_data in tqdm(graph_snapshots, desc="Extracting features for scaler"):
        nx_graph = g_data['graph']
        node_mat.extend([
            [float(nx_graph.nodes[n].get(f, 0.0)) for f in GATLSTM_FEATURES]
            for n in nx_graph.nodes()
        ])
    return np.array(node_mat)


def scale_and_cache(graph_snapshots, scaler):
    for g_data in tqdm(graph_snapshots, desc="Scaling node features"):
        nx_graph = g_data['graph']
        nodes    = list(nx_graph.nodes())
        if not nodes:
            continue
        feats = np.array([
            [float(nx_graph.nodes[n].get(f, 0.0)) for f in GATLSTM_FEATURES]
            for n in nodes
        ])
        if feats.size == 0:
            continue
        scaled = scaler.transform(feats)
        for i, n in enumerate(nodes):
            for j, f in enumerate(GATLSTM_FEATURES):
                nx_graph.nodes[n][f] = float(scaled[i, j])


# ─── AmbiguityFilter (Salvaged verbatim from old/train_MC.py) ────────────────

class AmbiguityFilter:
    """
    PCA-based filter that removes BENIGN training samples that lie
    suspiciously close to known attack cluster centroids in embedding space.
    Salvaged unchanged from old/train_MC.py.
    """
    def __init__(self, gnn_encoder, num_components=5,
                 threshold=0.1, class_labels=CICIDS2017_CLASS_LABELS):
        self.gnn_encoder  = gnn_encoder.to(DEVICE).eval()
        self.pca          = PCA(n_components=num_components)
        self.centroids    = {}
        self.threshold    = threshold
        self.class_labels = class_labels

    def fit(self, graph_sequences, labels):
        print("\n[AmbiguityFilter] Fitting …")
        all_embeddings, all_labels = [], []

        with torch.no_grad():
            for seq_pyg, label in tqdm(zip(graph_sequences, labels),
                                        total=len(graph_sequences),
                                        desc="Generating embeddings"):
                if not seq_pyg:
                    continue
                batched     = Batch.from_data_list(seq_pyg)
                x_d         = batched.x.to(DEVICE)
                ei_d        = batched.edge_index.to(DEVICE)
                batch_d     = batched.batch.to(DEVICE)
                gnn_embeds  = self.gnn_encoder(x_d, ei_d)
                g_embed     = global_mean_pool(gnn_embeds, batch_d).cpu().numpy()
                if g_embed.shape[0] == 0:
                    continue
                all_embeddings.append(g_embed[-1])
                all_labels.append(label)

        if not all_embeddings:
            print("[AmbiguityFilter] No embeddings — filter inactive.")
            return

        all_embeddings = np.array(all_embeddings)
        all_labels     = np.array(all_labels)
        n_comp = min(self.pca.n_components, all_embeddings.shape[0])
        self.pca.n_components = n_comp
        self.pca.fit(all_embeddings)
        pca_emb = self.pca.transform(all_embeddings)

        for lv in np.unique(all_labels):
            sub = pca_emb[all_labels == lv]
            self.centroids[lv] = np.mean(sub, axis=0) if len(sub) > 0 else None
            name = self.class_labels.get(lv, str(lv))
            print(f"   Centroid for {name} (label {lv}) computed.")
        print("[AmbiguityFilter] Fitted.")

    def is_ambiguous(self, graph_sequence, actual_label):
        if actual_label != 0 or not graph_sequence:
            return False
        last = graph_sequence[-1]
        if last is None or last.x is None or last.x.size(0) == 0:
            return False
        with torch.no_grad():
            x  = last.x.to(DEVICE)
            ei = last.edge_index.to(DEVICE)
            b  = torch.zeros(x.size(0), dtype=torch.long, device=DEVICE)
            g  = self.gnn_encoder(x, ei)
            e  = global_mean_pool(g, b).cpu().numpy().flatten()
            if e.size == 0:
                return False
        pca_e = self.pca.transform(e.reshape(1, -1)).flatten()
        min_d = min(
            np.linalg.norm(pca_e - c)
            for lv, c in self.centroids.items()
            if lv != 0 and c is not None
        )
        return min_d < self.threshold


# ─── Training Loop ───────────────────────────────────────────────────────────

def train_and_evaluate(model, train_loader, val_loader,
                       criterion, num_epochs, lr, weight_decay):
    optimizer  = torch.optim.AdamW(model.parameters(),
                                   lr=lr, weight_decay=weight_decay)
    best_f1    = 0.0
    save_path  = NEW_MODEL_PATH

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        for batched, labels in tqdm(train_loader, desc=f"Train Epoch {epoch+1}"):
            batched = batched.to(DEVICE)
            labels  = labels.to(DEVICE)
            optimizer.zero_grad()
            logits, _ = model(batched)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / max(1, len(train_loader))

        model.eval()
        preds_all, labels_all = [], []
        with torch.no_grad():
            for batched, labels in val_loader:
                batched = batched.to(DEVICE)
                logits, _ = model(batched)
                preds_all.extend(logits.argmax(1).cpu().numpy())
                labels_all.extend(labels.numpy())

        val_f1 = f1_score(labels_all, preds_all, average='weighted', zero_division=0)
        print(f"  Epoch {epoch+1}/{num_epochs} | Loss: {avg_loss:.4f} | Val F1: {val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), save_path)
            print(f"  ✅ Saved best model (F1={val_f1:.4f})")

    print(f"\n[train_gat_lstm] Training done. Best Val F1: {best_f1:.4f}")
    print("[train_gat_lstm] Loading best weights for final report …")
    model.load_state_dict(torch.load(save_path, map_location=DEVICE))
    model.eval()

    preds_all, labels_all = [], []
    with torch.no_grad():
        for batched, labels in val_loader:
            batched = batched.to(DEVICE)
            logits, _ = model(batched)
            preds_all.extend(logits.argmax(1).cpu().numpy())
            labels_all.extend(labels.numpy())

    unique = sorted(set(labels_all) | set(preds_all))
    names  = [CICIDS2017_CLASS_LABELS.get(i, f"Unknown-{i}") for i in unique]
    print("\n--- Validation Classification Report ---")
    print(classification_report(labels_all, preds_all,
                                 target_names=names, zero_division=0))
    print("Confusion Matrix:\n", confusion_matrix(labels_all, preds_all))


# ─── Main ────────────────────────────────────────────────────────────────────

def main(args):
    print(f"[train_gat_lstm] Device: {DEVICE}")

    print("[train_gat_lstm] Loading processed graph dataset …")
    with open(CICIDS2017_GRAPHS_PKL, 'rb') as f:
        graphs = pickle.load(f)

    print("[train_gat_lstm] Fitting StandardScaler …")
    all_feats = extract_all_node_features(graphs)
    scaler    = StandardScaler().fit(all_feats)
    with open(NEW_SCALER_PATH, 'wb') as f:
        pickle.dump(scaler, f)

    scale_and_cache(graphs, scaler)

    # Temp encoder for AmbiguityFilter
    temp_encoder = AdvancedGATEncoder(
        in_channels=len(GATLSTM_FEATURES),
        hidden_channels=GAT_LSTM_CONFIG["gat_out"],
        out_channels=GAT_LSTM_CONFIG["gat_out"],
        heads=GAT_LSTM_CONFIG["heads"],
        dropout=GAT_LSTM_CONFIG["dropout"],
    ).to(DEVICE)

    full_ds  = GraphSequenceDataset(graphs, ambiguity_filter=None)
    all_lbls = [lbl for _, lbl in full_ds.samples]

    ambiguity_filter = None
    if args.filter_ambiguous:
        ambiguity_filter = AmbiguityFilter(
            temp_encoder,
            num_components=args.pca_components,
            threshold=args.ambiguity_threshold,
        )
        ambiguity_filter.fit([s[0] for s in full_ds.samples], all_lbls)
        with open(os.path.join(MODELS_DIR, "ambiguity_filter.pkl"), 'wb') as f:
            pickle.dump(ambiguity_filter, f)

    # 80 / 10 / 10 split
    tr_val_idx, te_idx = train_test_split(
        range(len(full_ds)), test_size=0.10,
        stratify=all_lbls, random_state=SEED)
    test_ds = Subset(full_ds, te_idx)
    with open(NEW_TEST_PATH, 'wb') as f:
        pickle.dump(test_ds, f)

    tr_val_lbls = [all_lbls[i] for i in tr_val_idx]
    tr_idx, val_idx = train_test_split(
        tr_val_idx, test_size=(0.10 / 0.90),
        stratify=tr_val_lbls, random_state=SEED)

    full_ds_af = GraphSequenceDataset(graphs, ambiguity_filter=ambiguity_filter)
    if args.filter_ambiguous:
        before = len(tr_idx)
        tr_idx = [i for i in tr_idx if i not in full_ds_af.ambiguous_indices]
        print(f"[train_gat_lstm] Removed {before - len(tr_idx)} ambiguous BENIGN samples.")

    tr_ds  = Subset(full_ds_af, tr_idx)
    val_ds = Subset(full_ds_af, val_idx)

    final_tr_lbls  = [full_ds_af.samples[i][1] for i in tr_idx]
    unique, counts = np.unique(final_tr_lbls, return_counts=True)
    print("[train_gat_lstm] Class distribution:",
          dict(zip([CICIDS2017_CLASS_LABELS.get(c, c) for c in unique], counts)))

    weights       = compute_class_weight('balanced', classes=unique, y=final_tr_lbls)
    class_weights = torch.zeros(NUM_CLASSES, dtype=torch.float32)
    for c, w in zip(unique, weights):
        class_weights[c] = w
    class_weights = class_weights.to(DEVICE)

    sampler_w = [class_weights[l] for l in final_tr_lbls]
    sampler   = WeightedRandomSampler(sampler_w, len(sampler_w), replacement=True)

    train_loader = DataLoader(tr_ds,  batch_size=args.batch_size,
                              sampler=sampler, collate_fn=collate_sequences,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=args.batch_size,
                              shuffle=False, collate_fn=collate_sequences,
                              num_workers=args.num_workers, pin_memory=True)

    model     = build_gat_lstm().to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    train_and_evaluate(model, train_loader, val_loader, criterion,
                       num_epochs=args.epochs, lr=args.lr,
                       weight_decay=args.weight_decay)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train GAT-LSTM (CIC-IDS-2017)")
    p.add_argument("--epochs",               type=int,   default=150)
    p.add_argument("--batch_size",           type=int,   default=32)
    p.add_argument("--lr",                   type=float, default=1e-3)
    p.add_argument("--weight_decay",         type=float, default=1e-5)
    p.add_argument("--num_workers",          type=int,   default=0)
    p.add_argument("--filter_ambiguous",     action="store_true")
    p.add_argument("--pca_components",       type=int,   default=5)
    p.add_argument("--ambiguity_threshold",  type=float, default=1.0)
    args = p.parse_args()
    main(args)
