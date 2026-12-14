"""
models.py — All neural network architectures in one place.

Contains:
  1. AdvancedGATEncoder      — GAT graph encoder (salvaged, unchanged)
  2. GAT_LSTM_Classifier     — Full GAT-LSTM model (salvaged, unchanged)
  3. TabularEmbedder         — Projects each raw feature into d_model-dim embedding
  4. SSTTransformer          — Self-Supervised Tabular Transformer (new architecture)
  5. AnomalyDetector         — Thin wrapper: runs SST in zero-shot anomaly mode

Architecture narrative
───────────────────────
GAT-LSTM (old, CIC-IDS-2017)
  Raw flows → NetworkX graph → PyG Data → GAT encoder → graph pooling → LSTM → class logit

SST (new, CIC-IDS-2018)
  Pre-training:  row of 77 features → mask 15% → Transformer Encoder → reconstruct masked values
  Fine-tuning:   use [CLS] token embedding → linear head → 15-class classification
  Zero-day mode: pass any flow, measure per-feature MSE → high error = anomaly
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool
from torch_geometric.data import Data, Batch
import math
from src.config import GAT_LSTM_CONFIG, SST_CONFIG, DEVICE


# ══════════════════════════════════════════════════════════════════════════════
# 1 & 2 — GAT-LSTM (Salvaged from old/train_MC.py — zero changes to logic)
# ══════════════════════════════════════════════════════════════════════════════

class AdvancedGATEncoder(nn.Module):
    """Two-layer Graph Attention encoder with BatchNorm + ELU."""

    def __init__(self, in_channels: int, hidden_channels: int,
                 out_channels: int, heads: int = 2, dropout: float = 0.3):
        super().__init__()
        self.gat1    = GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout)
        self.bn1     = nn.BatchNorm1d(hidden_channels * heads)
        self.gat2    = GATConv(hidden_channels * heads, out_channels, heads=1, dropout=dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        x = self.gat1(x, edge_index)
        x = self.bn1(x)
        x = F.elu(x)
        x = self.dropout(x)
        x = self.gat2(x, edge_index)
        return x


class GAT_LSTM_Classifier(nn.Module):
    """
    Bidirectional GAT-LSTM for temporal graph sequences.
    in_channels  : node feature dim (35 for GATLSTM_FEATURES)
    gat_out      : GAT output dim per node (64)
    lstm_hidden  : LSTM hidden units (96)
    num_classes  : 8 for CIC-IDS-2017
    """

    def __init__(self, in_channels: int, gat_out: int, lstm_hidden: int,
                 num_classes: int, dropout: float = 0.3, heads: int = 2):
        super().__init__()
        self.gnn  = AdvancedGATEncoder(in_channels, gat_out, gat_out,
                                       heads=heads, dropout=dropout)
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
        self.sequence_length = GAT_LSTM_CONFIG["sequence_length"]

    def forward(self, graph_batch):
        gnn_embeds   = self.gnn(graph_batch.x, graph_batch.edge_index)
        graph_embeds = global_mean_pool(gnn_embeds, graph_batch.batch)
        sequences    = graph_embeds.view(graph_batch.num_sequences,
                                         self.sequence_length, -1)
        _, (hidden, _) = self.lstm(sequences)
        final_hidden   = torch.cat([hidden[-2], hidden[-1]], dim=1)
        logits         = self.classifier(final_hidden)
        return logits, graph_embeds   # return both for AmbiguityFilter compatibility


# ══════════════════════════════════════════════════════════════════════════════
# 3 — Tabular Feature Embedder (new)
# ══════════════════════════════════════════════════════════════════════════════

class TabularEmbedder(nn.Module):
    """
    Projects each of the F raw scalar features into a d_model-dimensional vector.
    Each feature gets its own learned linear projection + positional-style bias,
    so the Transformer can attend across the feature axis (treating columns as tokens).

    Output shape: (B, F, d_model)
    """

    def __init__(self, num_features: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        # One projection per feature (weight-shared projection is simpler but
        # feature-specific weights let the model know *which* feature it is
        # without needing a categorical embedding table).
        self.proj = nn.Linear(1, d_model)

        # Learnable feature-position bias (analogous to positional encoding)
        self.feature_bias = nn.Parameter(torch.randn(num_features, d_model) * 0.02)

        self.norm    = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, F) — batch of raw feature vectors
        returns : (B, F, d_model)
        """
        # Unsqueeze feature dim → (B, F, 1) → project → (B, F, d_model)
        embedded = self.proj(x.unsqueeze(-1))          # (B, F, d_model)
        embedded = embedded + self.feature_bias        # add feature identity bias
        return self.dropout(self.norm(embedded))


# ══════════════════════════════════════════════════════════════════════════════
# 4 — Self-Supervised Tabular Transformer (new — the novel contribution)
# ══════════════════════════════════════════════════════════════════════════════

class SSTTransformer(nn.Module):
    """
    Self-Supervised Tabular Transformer for network intrusion detection.

    The model treats each row of network-flow features as a "sentence" where
    every column is a "word".  It uses a [CLS] token prepended to the feature
    sequence for downstream classification.

    ── Pre-training (self-supervised) ──────────────────────────────────────
    Randomly mask mask_ratio fraction of feature values → replace with a
    learned [MASK] embedding → Transformer Encoder → reconstruct the original
    masked values via a per-feature linear decoder head.
    Loss: MSE on masked positions only.

    ── Fine-tuning (supervised) ─────────────────────────────────────────────
    Freeze Transformer backbone (optional) → feed [CLS] token output →
    classification head → cross-entropy loss on 15 attack classes.

    ── Zero-day anomaly mode ────────────────────────────────────────────────
    Pass any flow through the pre-trained reconstruction decoder.
    Per-feature MSE spikes indicate fields that "don't fit" normal traffic.
    Mean reconstruction error is the anomaly score — threshold triggers alert.
    """

    def __init__(self, cfg: dict = SST_CONFIG):
        super().__init__()
        self.cfg         = cfg
        self.num_features = cfg["num_features"]    # F = 77
        self.d_model      = cfg["d_model"]          # 256
        self.mask_ratio   = cfg["mask_ratio"]       # 0.15

        # ── Token embeddings ────────────────────────────────────────────────
        self.embedder    = TabularEmbedder(self.num_features, self.d_model,
                                           cfg["dropout"])
        self.cls_token   = nn.Parameter(torch.randn(1, 1, self.d_model) * 0.02)
        self.mask_embed  = nn.Parameter(torch.randn(1, 1, self.d_model) * 0.02)

        # ── Transformer Encoder ─────────────────────────────────────────────
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=cfg["nhead"],
            dim_feedforward=cfg["dim_feedforward"],
            dropout=cfg["dropout"],
            activation='gelu',
            batch_first=True,           # (B, S, d_model)
            norm_first=True,            # Pre-LN (more stable)
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=cfg["num_encoder_layers"],
            norm=nn.LayerNorm(self.d_model),
        )

        # ── Pre-training head: reconstruct original feature values ───────────
        # Per-feature decoder: (B, d_model) → (B, 1) for each feature
        self.recon_head = nn.Linear(self.d_model, 1)

        # ── Fine-tuning head: classify from CLS token ────────────────────────
        self.classifier = nn.Sequential(
            nn.Linear(self.d_model, 256),
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Dropout(cfg["dropout"]),
            nn.Linear(256, cfg["num_classes"]),
        )

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    # ── Internal helpers ─────────────────────────────────────────────────────

    def _encode(self, x: torch.Tensor,
                mask_indices: torch.Tensor = None) -> torch.Tensor:
        """
        Embed features, optionally replace masked positions with mask_embed,
        prepend CLS token, run Transformer encoder.

        x            : (B, F) raw normalised features
        mask_indices : (B, F) bool tensor, True = position is masked

        Returns encoded sequence (B, F+1, d_model).
        """
        B = x.size(0)
        tokens = self.embedder(x)                   # (B, F, d_model)

        if mask_indices is not None:
            # Prevent in-place modification to avoid autograd view errors (important for SHAP)
            tokens = tokens.clone()
            # Replace masked feature embeddings with the learnable mask vector
            tokens[mask_indices] = self.mask_embed.squeeze(0).squeeze(0)

        cls = self.cls_token.expand(B, -1, -1)       # (B, 1, d_model)
        seq = torch.cat([cls, tokens], dim=1)        # (B, F+1, d_model)
        return self.encoder(seq)                     # (B, F+1, d_model)

    # ── Public forward passes ────────────────────────────────────────────────

    def pretrain_forward(self, x: torch.Tensor):
        """
        Self-supervised forward pass.

        Returns
        -------
        recon  : (B, F) — reconstructed feature values for ALL positions
        mask   : (B, F) bool — True where feature was masked
        loss   : scalar MSE loss on masked positions
        """
        B, n_feat = x.shape
        device = x.device

        # Sample random mask
        num_masked = max(1, int(n_feat * self.mask_ratio))
        # For each sample independently shuffle feature indices
        rand = torch.rand(B, n_feat, device=device)
        mask = rand < (num_masked / n_feat)               # (B, n_feat) bool

        encoded = self._encode(x, mask_indices=mask) # (B, n_feat+1, d_model)
        feat_tokens = encoded[:, 1:, :]              # (B, n_feat, d_model) — skip CLS

        recon = self.recon_head(feat_tokens).squeeze(-1)  # (B, n_feat)

        # MSE only on masked positions
        loss = F.mse_loss(recon[mask], x[mask])

        return recon, mask, loss

    def classify_forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Supervised classification forward pass (no masking).
        Uses CLS token → classifier head.

        Returns logits (B, num_classes).
        """
        encoded  = self._encode(x)                   # (B, F+1, d_model)
        cls_emb  = encoded[:, 0, :]                  # (B, d_model)
        return self.classifier(cls_emb)

    @torch.no_grad()
    def anomaly_score(self, x: torch.Tensor) -> torch.Tensor:
        """
        Zero-day anomaly mode (inference only).
        Mask each feature in turn and measure reconstruction error.
        Returns per-sample anomaly score (mean MSE across all features).

        x : (B, F) — normalised feature batch
        Returns : (B,) float tensor of anomaly scores
        """
        self.eval()
        B, F = x.shape
        recon, mask, _ = self.pretrain_forward(x)
        per_feature_mse = (recon - x) ** 2          # (B, F)
        return per_feature_mse.mean(dim=1)           # (B,)


    @torch.no_grad()
    def masked_reconstruction_error(self, x: torch.Tensor, n_groups: int = None) -> torch.Tensor:
        """
        Deterministic anomaly score: split the features into ``n_groups`` fixed
        groups, mask one group at a time, and average the squared error of each
        feature when it was the one hidden. Every feature is scored exactly once,
        so the result does not depend on a random mask.

        x : (B, F) normalised features. Returns (B,) scores.
        """
        self.eval()
        B, n_feat = x.shape
        if n_groups is None:
            n_groups = max(1, int(round(1.0 / self.mask_ratio)))
        groups = torch.arange(n_feat, device=x.device) % n_groups
        err = torch.zeros_like(x)
        for g in range(n_groups):
            mask = (groups == g).unsqueeze(0).expand(B, -1)
            encoded = self._encode(x, mask_indices=mask)
            recon = self.recon_head(encoded[:, 1:, :]).squeeze(-1)
            err = torch.where(mask, (recon - x) ** 2, err)
        return err.mean(dim=1)


# ══════════════════════════════════════════════════════════════════════════════
# 5 — Thin Anomaly Detector wrapper (convenience)
# ══════════════════════════════════════════════════════════════════════════════

class AnomalyDetector:
    """
    Wraps a trained SSTTransformer and applies a threshold to produce alerts.

    threshold : mean MSE above which a flow is flagged as anomalous.
                Calibrate on a held-out benign validation set (e.g., 99th
                percentile of benign reconstruction errors).
    """

    def __init__(self, model: SSTTransformer, threshold: float = 0.5):
        self.model     = model.to(DEVICE)
        self.threshold = threshold

    def predict(self, x: torch.Tensor):
        """
        x : (B, F) tensor of normalised features
        Returns (scores, flags) where flags is a bool tensor.
        """
        x      = x.to(DEVICE)
        scores = self.model.anomaly_score(x)         # (B,)
        flags  = scores > self.threshold
        return scores.cpu(), flags.cpu()


# ── Factory helpers ──────────────────────────────────────────────────────────

def build_gat_lstm() -> GAT_LSTM_Classifier:
    """Build GAT-LSTM with config defaults."""
    cfg = GAT_LSTM_CONFIG
    return GAT_LSTM_Classifier(
        in_channels=cfg["in_channels"],
        gat_out=cfg["gat_out"],
        lstm_hidden=cfg["lstm_hidden"],
        num_classes=cfg["num_classes"],
        dropout=cfg["dropout"],
        heads=cfg["heads"],
    )


def build_sst() -> SSTTransformer:
    """Build SST with config defaults."""
    return SSTTransformer(SST_CONFIG)


def load_gat_lstm(path: str) -> GAT_LSTM_Classifier:
    """Load a saved GAT-LSTM checkpoint."""
    model = build_gat_lstm().to(DEVICE)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.eval()
    return model


def load_sst(path: str) -> SSTTransformer:
    """Load a saved SST checkpoint."""
    model = build_sst().to(DEVICE)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.eval()
    return model
