"""
cipher_model.py — CIPHER Dual-Pathway Detection Engine

Novel contribution: Cross-attention fusion bridge between GraphSAGE (structural/topology)
and SST Transformer (flow-level contextual) pathways.

Architecture:
  Path A: GraphSAGEEncoder(8 node feats, 8 edge feats) → graph_emb (B, 128)
  Path B: SSTTransformer(77 flow feats)                → flow_emb  (B, 256)
  Bridge: CrossAttentionFusion(graph_emb, flow_emb)    → fused_emb (B, 256)
  Head:   Classifier(fused_emb)                        → logits    (B, 15)
         +AnomalyHead(flow_emb)                        → anomaly   (B,)

Training strategy:
  Phase A (self-supervised): SST pre-training on benign flows only
                             Loss: MSE on masked feature positions
  Phase B (joint fine-tune): Full CIPHER with multi-task loss
                             L_total = 0.8 × L_CE + 0.2 × L_recon

Citations:
  GraphSAGE:    Hamilton et al., 2017. NeurIPS. arXiv:1706.02216
  E-GraphSAGE:  Ferreira & Gomes, 2022. IEEE/IFIP NOMS.
  Transformer:  Vaswani et al., 2017. NeurIPS. arXiv:1706.03762
  BERT pre-train: Devlin et al., 2019. NAACL. arXiv:1810.04805
  TabTransformer: Huang et al., 2020. arXiv:2012.06678
  Cross-attention: Taken from standard Transformer cross-attention formulation.
"""

from __future__ import annotations

import math
import logging
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, global_mean_pool
from torch_geometric.data import HeteroData, Data

from src.config import SST_CONFIG, DEVICE

logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════════════════
# PATHWAY A — GraphSAGE Encoder (structural / topology)
# ══════════════════════════════════════════════════════════════════════════════

class GraphSAGEEncoder(nn.Module):
    """
    3-layer GraphSAGE encoder for the IP-graph pathway.

    Follows the E-GraphSAGE design [Ferreira & Gomes, 2022] that uses
    edge features alongside node features, which is critical for flow-based
    intrusion detection where edge attributes carry attack signatures.

    Parameters
    ----------
    in_node_feats  : node feature dimension (default 8)
    in_edge_feats  : edge feature dimension (default 8)
    hidden_dim     : hidden layer width (default 64)
    out_dim        : output embedding dimension (default 128)
    dropout        : dropout rate (default 0.2)
    """

    def __init__(
        self,
        in_node_feats: int = 8,
        in_edge_feats: int = 8,
        hidden_dim: int = 64,
        out_dim: int = 128,
        dropout: float = 0.2,
    ):
        super().__init__()
        # Edge feature projection: compress edge feats into node feature space
        self.edge_proj = nn.Linear(in_edge_feats, in_node_feats)

        # 3-layer GraphSAGE stack
        self.conv1 = SAGEConv(in_node_feats * 2, hidden_dim)   # *2: node + edge projection
        self.conv2 = SAGEConv(hidden_dim, hidden_dim)
        self.conv3 = SAGEConv(hidden_dim, out_dim)

        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.bn3 = nn.BatchNorm1d(out_dim)

        self.dropout = nn.Dropout(dropout)
        self.act     = nn.ELU()

    def forward(
        self,
        x: torch.Tensor,                # (N, in_node_feats)
        edge_index: torch.Tensor,       # (2, E)
        edge_attr: torch.Tensor,        # (E, in_edge_feats)
        batch: torch.Tensor,            # (N,) — graph membership indices
    ) -> torch.Tensor:                  # (B, out_dim) — one vec per graph
        """
        Forward pass returning graph-level embeddings.

        Edge features are aggregated into source nodes before GraphSAGE
        message passing, following the E-GraphSAGE strategy.
        """
        # Project edge features and scatter-sum onto source nodes
        edge_proj = self.act(self.edge_proj(edge_attr))   # (E, in_node_feats)
        src_nodes  = edge_index[0]                         # (E,)

        node_edge_agg = torch.zeros_like(x, dtype=edge_proj.dtype)
        node_edge_agg.scatter_add_(0, src_nodes.unsqueeze(1).expand_as(edge_proj), edge_proj)

        # Concatenate node features with aggregated edge contributions
        x_cat = torch.cat([x, node_edge_agg], dim=-1)     # (N, in_node_feats*2)

        # 3 rounds of GraphSAGE message passing
        x_cat = self.act(self.bn1(self.conv1(x_cat, edge_index)))
        x_cat = self.dropout(x_cat)
        x_cat = self.act(self.bn2(self.conv2(x_cat, edge_index)))
        x_cat = self.dropout(x_cat)
        x_cat = self.act(self.bn3(self.conv3(x_cat, edge_index)))

        # Global mean pooling → one graph embedding per batch element
        return global_mean_pool(x_cat, batch)              # (B, out_dim)


# ══════════════════════════════════════════════════════════════════════════════
# PATHWAY B — SST Transformer (imported from existing src/models.py)
# ══════════════════════════════════════════════════════════════════════════════
# Re-exported here for use within CIPHERFusionModel.
# Full implementation lives in src/models.py (SSTTransformer class).

from src.models import SSTTransformer, TabularEmbedder


# ══════════════════════════════════════════════════════════════════════════════
# BRIDGE — Cross-Attention Fusion
# ══════════════════════════════════════════════════════════════════════════════

class CrossAttentionFusion(nn.Module):
    """
    Cross-attention bridge between the graph pathway (query) and the flow
    transformer pathway (key/value).

    Motivation: The flow-level SST embedding knows about individual packet
    statistics (bytes, flags, timing). The graph-level embedding knows about
    network topology (who is talking to whom). Cross-attention allows the
    flow representation to "ask questions" of the structural context —
    e.g., "Is the observed packet-rate spike also reflected in unusual
    graph connectivity?" — before making a classification decision.

    This is the NOVEL CONTRIBUTION of the CIPHER architecture.

    Implementation follows the standard cross-attention formulation from
    Vaswani et al. (2017), adapted for fixed-size embedding vectors:
      Attention(Q, K, V) = softmax(QKᵀ / √d_k) · V
    where Q is the graph embedding (projected) and K,V are the flow embedding.

    Parameters
    ----------
    graph_dim : int  — dimension of GraphSAGE output (128)
    flow_dim  : int  — dimension of SST [CLS] embedding (256)
    out_dim   : int  — output dimension (256)
    nhead     : int  — number of attention heads (4)
    dropout   : float
    """

    def __init__(
        self,
        graph_dim: int = 128,
        flow_dim: int  = 256,
        out_dim: int   = 256,
        nhead: int     = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert out_dim % nhead == 0, "out_dim must be divisible by nhead"
        self.nhead   = nhead
        self.d_k     = out_dim // nhead

        # Project all three inputs to the same out_dim for multi-head attention
        self.q_proj  = nn.Linear(graph_dim, out_dim)
        self.k_proj  = nn.Linear(flow_dim,  out_dim)
        self.v_proj  = nn.Linear(flow_dim,  out_dim)
        self.out_proj = nn.Linear(out_dim,  out_dim)

        self.norm    = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)
        self.scale   = math.sqrt(self.d_k)

    def forward(
        self,
        graph_emb: torch.Tensor,   # (B, graph_dim)
        flow_emb:  torch.Tensor,   # (B, flow_dim)
    ) -> torch.Tensor:             # (B, out_dim)
        B = graph_emb.size(0)

        Q = self.q_proj(graph_emb).view(B, self.nhead, self.d_k)   # (B, H, d_k)
        K = self.k_proj(flow_emb).view(B, self.nhead, self.d_k)    # (B, H, d_k)
        V = self.v_proj(flow_emb).view(B, self.nhead, self.d_k)    # (B, H, d_k)

        # Scaled dot-product attention — per head, Q·K is a scalar
        # attn_score: (B, H)
        attn_score  = (Q * K).sum(dim=-1) / self.scale              # (B, H)
        attn_weight = torch.softmax(attn_score, dim=-1).unsqueeze(-1)  # (B, H, 1)

        # Weighted value per head, then concatenate heads → (B, H*d_k) = (B, out_dim)
        fused = (attn_weight * V)          # (B, H, d_k)
        fused = fused.reshape(B, -1)       # (B, H*d_k) == (B, out_dim)

        # Residual connection from flow embedding projected to out_dim
        residual = self.k_proj(flow_emb)                            # (B, out_dim)
        fused    = self.norm(self.dropout(self.out_proj(fused)) + residual)

        return fused   # (B, out_dim)


# ══════════════════════════════════════════════════════════════════════════════
# CIPHER — Full Fusion Model
# ══════════════════════════════════════════════════════════════════════════════

class CIPHERModel(nn.Module):
    """
    CIPHER: Cognitive Intrusion Prevention via Hybrid Ensemble Reasoning.

    Dual-pathway architecture:
      [GraphSAGE] + [SST Transformer] → Cross-Attention Bridge → Classifier

    Two training modes:
      pretrain(x_tab)  — self-supervised SST pre-training (tabular only)
      forward(x_tab, graph) — full CIPHER inference

    Loss (fine-tuning):
      L_total = α × L_cross_entropy + (1-α) × L_reconstruction
      Default α = 0.8

    Parameters
    ----------
    sst_cfg : dict       — SST Transformer config (from src/config.SST_CONFIG)
    graph_node_dim : int — node feature dim from graph builder (8)
    graph_edge_dim : int — edge feature dim from graph builder (8)
    graph_hidden   : int — GraphSAGE hidden dim (64)
    graph_out_dim  : int — GraphSAGE output dim (128)
    fusion_heads   : int — cross-attention heads (4)
    dropout        : float — shared dropout rate
    recon_weight   : float — weight for reconstruction loss (0.2)
    """

    def __init__(
        self,
        sst_cfg: dict      = SST_CONFIG,
        graph_node_dim: int = 8,
        graph_edge_dim: int = 8,
        graph_hidden: int  = 64,
        graph_out_dim: int = 128,
        fusion_heads: int  = 4,
        dropout: float     = 0.2,
        recon_weight: float = 0.2,
    ):
        super().__init__()
        self.recon_weight = recon_weight
        self.num_classes  = sst_cfg["num_classes"]

        # ── Pathway A: GraphSAGE ─────────────────────────────────────────
        self.graph_encoder = GraphSAGEEncoder(
            in_node_feats=graph_node_dim,
            in_edge_feats=graph_edge_dim,
            hidden_dim=graph_hidden,
            out_dim=graph_out_dim,
            dropout=dropout,
        )

        # ── Pathway B: SST Transformer ───────────────────────────────────
        self.sst = SSTTransformer(sst_cfg)

        # ── Fusion Bridge ────────────────────────────────────────────────
        flow_dim = sst_cfg["d_model"]   # 256
        self.fusion = CrossAttentionFusion(
            graph_dim=graph_out_dim,    # 128
            flow_dim=flow_dim,          # 256
            out_dim=flow_dim,           # 256
            nhead=fusion_heads,
            dropout=dropout,
        )

        # ── Classification head ───────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Linear(flow_dim, 256),
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Dropout(dropout),
            nn.Linear(256, self.num_classes),
        )

        self._log_param_count()

    def _log_param_count(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        logger.info(
            "CIPHERModel | Total params: %s | Trainable: %s",
            f"{total:,}", f"{trainable:,}"
        )

    # ── Forward passes ────────────────────────────────────────────────────

    def pretrain_forward(self, x_tab: torch.Tensor):
        """
        Self-supervised pre-training pass (SST only — no graph needed).

        Used in Phase A: pre-train on benign flows with masked reconstruction.

        Returns
        -------
        recon : (B, F) reconstructed feature values
        mask  : (B, F) bool mask
        loss  : scalar MSE on masked positions
        """
        return self.sst.pretrain_forward(x_tab)

    def forward(
        self,
        x_tab: torch.Tensor,         # (B, 77) — flow feature matrix
        graph_x: torch.Tensor,       # (N, 8)  — node features
        graph_edge_index: torch.Tensor,  # (2, E)
        graph_edge_attr: torch.Tensor,   # (E, 8)
        graph_batch: torch.Tensor,   # (N,) — batch vector
        return_embeddings: bool = False,
    ) -> dict:
        """
        Full CIPHER forward pass.

        Parameters
        ----------
        x_tab          : (B, 77) normalised flow feature rows
        graph_x        : (N, 8)  node feature matrix for the batch
        graph_edge_index : (2, E) edge connectivity
        graph_edge_attr  : (E, 8) per-flow edge features
        graph_batch    : (N,) node-to-graph assignment
        return_embeddings : if True, also return intermediate embeddings

        Returns
        -------
        dict with keys:
          'logits'       : (B, 15) classification logits
          'anomaly_score': (B,)    reconstruction MSE (for zero-day detection)
          'recon'        : (B, 77) reconstructed features
          'graph_emb'    : (B, 128) — only if return_embeddings=True
          'flow_emb'     : (B, 256) — only if return_embeddings=True
          'fused_emb'    : (B, 256) — only if return_embeddings=True
        """
        # ── Path A: Graph ────────────────────────────────────────────────
        graph_emb = self.graph_encoder(
            graph_x, graph_edge_index, graph_edge_attr, graph_batch
        )  # (B, 128)

        # ── Path B: SST (classification + reconstruction) ─────────────────
        # SST classification (no masking during inference) — ALWAYS with grad
        sst_encoded  = self.sst._encode(x_tab)         # (B, F+1, d_model)
        flow_emb     = sst_encoded[:, 0, :]            # (B, 256) — CLS token

        # Reconstruction path — detached from gradient graph during fine-tuning.
        # The backbone is already pre-trained; reconstruction gradients here 
        # are 88x larger than CE gradients and completely drown the classifier.
        # We preserve the anomaly_score for inference but cut it from backprop.
        with torch.no_grad():
            recon, mask, recon_loss = self.sst.pretrain_forward(x_tab)
        anomaly_score = ((recon - x_tab) ** 2).mean(dim=1).detach()  # (B,)

        # ── Bridge: Cross-Attention Fusion ────────────────────────────────
        fused_emb = self.fusion(graph_emb, flow_emb)  # (B, 256)

        # ── Classification ────────────────────────────────────────────────
        logits = self.classifier(fused_emb)            # (B, 15)

        result = {
            "logits":        logits,
            "anomaly_score": anomaly_score,
            "recon":         recon,
            "recon_loss":    recon_loss,
        }
        if return_embeddings:
            result.update({
                "graph_emb": graph_emb,
                "flow_emb":  flow_emb,
                "fused_emb": fused_emb,
            })
        return result

    def compute_loss(
        self,
        forward_output: dict,
        targets: torch.Tensor,
        class_weights: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Focal Loss for extreme class imbalance.

        FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

        - gamma=2.0: standard focal loss focusing parameter
        - alpha_t: class weights (sklearn balanced, capped 50x)
        - (1 - p_t)^gamma: down-weights easy examples (e.g. obvious Benign flows)
          so the classifier focuses on hard minority attack classes.

        Why not vanilla CE with weights?
          With 35,000x weight ratios, CE denominator → 0 → loss → ∞.
          Focal loss is immune because p_t is in [0,1] and the (1-p_t)^gamma
          factor naturally normalizes the effective gradient magnitude.
        """
        logits = forward_output["logits"].float()  # cast to float32: AMP gives float16, focal loss needs precision

        # Per-sample CE (unreduced, for focal weighting)
        log_probs = F.log_softmax(logits, dim=-1)            # (B, C)
        targets_1hot = F.one_hot(targets, num_classes=logits.size(1)).float()  # (B, C)

        # p_t: probability assigned to the CORRECT class
        log_pt = (log_probs * targets_1hot).sum(dim=-1)      # (B,)
        pt     = log_pt.exp()                                # (B,)

        # Focal factor
        focal_factor = (1.0 - pt) ** gamma                  # (B,)

        # Per-sample alpha weight from class_weights
        if class_weights is not None:
            alpha_t = class_weights[targets]                 # (B,)
        else:
            alpha_t = torch.ones_like(pt)

        # Focal loss per sample, then mean
        loss_per_sample = -alpha_t * focal_factor * log_pt  # (B,)
        ce_loss = loss_per_sample.mean()

        # Label smoothing correction (approximate, applied to mean)
        if True:  # always apply mild smoothing
            smooth = 0.05
            # uniform CE contribution
            uniform_log_prob = log_probs.mean(dim=-1)        # (B,)
            smooth_loss = -(alpha_t * focal_factor * uniform_log_prob * smooth).mean()
            ce_loss = (1 - smooth) * ce_loss + smooth_loss

        recon_loss = forward_output["recon_loss"].detach()
        total_loss = ce_loss

        metrics = {
            "loss_total": total_loss.item(),
            "loss_ce":    ce_loss.item(),
            "loss_recon": recon_loss.item(),
        }
        return total_loss, metrics

    @torch.no_grad()
    def predict(
        self,
        x_tab: torch.Tensor,
        graph_x: torch.Tensor,
        graph_edge_index: torch.Tensor,
        graph_edge_attr: torch.Tensor,
        graph_batch: torch.Tensor,
        anomaly_threshold: float = 0.5,
    ) -> dict:
        """
        Inference-mode prediction with class probabilities and alert flags.

        Returns
        -------
        dict with:
          'pred_class'    : (B,) predicted class index
          'confidence'    : (B,) softmax probability of predicted class
          'anomaly_score' : (B,) reconstruction MSE
          'is_anomaly'    : (B,) bool — True if anomaly_score > threshold
          'probs'         : (B, 15) full softmax distribution
        """
        self.eval()
        output = self.forward(
            x_tab, graph_x, graph_edge_index, graph_edge_attr, graph_batch
        )
        probs      = F.softmax(output["logits"], dim=-1)
        confidence, pred_class = probs.max(dim=-1)

        return {
            "pred_class":    pred_class,
            "confidence":    confidence,
            "anomaly_score": output["anomaly_score"],
            "is_anomaly":    output["anomaly_score"] > anomaly_threshold,
            "probs":         probs,
        }


# ── Factory helper ────────────────────────────────────────────────────────────

def build_cipher_model(
    recon_weight: float = 0.2,
    device: torch.device = DEVICE,
) -> CIPHERModel:
    """Build a CIPHER model with default config and move to device."""
    model = CIPHERModel(
        sst_cfg       = SST_CONFIG,
        graph_node_dim = 8,
        graph_edge_dim = 8,
        graph_hidden   = 64,
        graph_out_dim  = 128,
        fusion_heads   = 4,
        dropout        = 0.2,
        recon_weight   = recon_weight,
    ).to(device)
    return model


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, stream=sys.stdout)

    print("CIPHERModel architecture smoke test...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = build_cipher_model(device=device)

    # Fake batch — use correct feature count from config
    B = 4
    n_feats = SST_CONFIG["num_features"]   # 78
    x_tab = torch.randn(B, n_feats, device=device)

    # Fake graph: 12 nodes, 20 edges, 4 graphs in batch
    N, E = 12, 20
    graph_x          = torch.randn(N, 8, device=device)
    graph_edge_index = torch.randint(0, N, (2, E), device=device)
    graph_edge_attr  = torch.randn(E, 8, device=device)
    graph_batch      = torch.tensor([0,0,0,1,1,1,2,2,2,3,3,3], device=device)

    # Pre-training pass
    recon, mask, loss_pre = model.pretrain_forward(x_tab)
    print(f"\nPre-training pass:")
    print(f"  recon shape:  {recon.shape}")
    print(f"  mask shape:   {mask.shape}")
    print(f"  recon loss:   {loss_pre.item():.4f}")

    # Full forward pass
    out = model.forward(x_tab, graph_x, graph_edge_index, graph_edge_attr, graph_batch,
                        return_embeddings=True)
    print(f"\nFull forward pass:")
    print(f"  logits:       {out['logits'].shape}")
    print(f"  anomaly_score:{out['anomaly_score'].shape}")
    print(f"  graph_emb:    {out['graph_emb'].shape}")
    print(f"  flow_emb:     {out['flow_emb'].shape}")
    print(f"  fused_emb:    {out['fused_emb'].shape}")

    # Loss
    targets = torch.randint(0, 15, (B,), device=device)
    total_loss, metrics = model.compute_loss(out, targets)
    print(f"\nLoss computation:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    # Prediction
    preds = model.predict(x_tab, graph_x, graph_edge_index, graph_edge_attr, graph_batch)
    print(f"\nPrediction:")
    print(f"  pred_class:    {preds['pred_class'].tolist()}")
    print(f"  confidence:    {[f'{c:.3f}' for c in preds['confidence'].tolist()]}")
    print(f"  anomaly_score: {[f'{s:.3f}' for s in preds['anomaly_score'].tolist()]}")

    print("\n[PASS] CIPHERModel smoke test PASSED")
