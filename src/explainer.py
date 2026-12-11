"""
explainer.py — SHAP-based Explainability for the CIPHER Model

This module unpacks the "black box" of the CIPHER Neural Network.
When an anomaly or attack is detected, this module calculates the SHAP
(SHapley Additive exPlanations) values to determine exactly which
network features (e.g., IN_BYTES, TCP_FLAGS) contributed most to the decision.

It uses a model wrapper to freeze the graph structure and explain the
high-dimensional tabular flow features, feeding into the upcoming RAG LLM.
"""

import torch
import torch.nn as nn
import numpy as np
import shap
import logging
import warnings
from typing import List, Dict, Any

from src.config import CICIDS2018_FEATURES, CICIDS2018_LABEL_MAP, DEVICE
from src.cipher_model import build_cipher_model

logger = logging.getLogger(__name__)

class CIPHERWrapper(nn.Module):
    """
    Wraps the CIPHERModel so it accepts a single tabular tensor input.
    This is required for SHAP DeepExplainer, which expects a standard
    forward(x) signature. It automatically generates the required graph
    placeholders internally.
    """
    def __init__(self, model: nn.Module, device: torch.device):
        super().__init__()
        self.model = model
        self.device = device
        
    def forward(self, x_tab: torch.Tensor) -> torch.Tensor:
        B = x_tab.size(0)
        # Generate dummy graph structure for the forward pass
        # so we can compute gradients purely with respect to the tabular features
        graph_x = torch.zeros(B, 8, device=self.device)
        graph_edge_index = torch.zeros(2, 0, dtype=torch.long, device=self.device)
        graph_edge_attr = torch.zeros(0, 8, device=self.device)
        graph_batch = torch.arange(B, device=self.device)
        
        out = self.model(x_tab, graph_x, graph_edge_index, graph_edge_attr, graph_batch)
        return out["logits"]


class CIPHERExplainer:
    def __init__(self, model: nn.Module, background_data: torch.Tensor, device: torch.device,
                 feature_names: List[str] = None):
        """
        Initialize the SHAP explainer.
        
        Parameters
        ----------
        model : nn.Module
            The trained CIPHERModel.
        background_data : torch.Tensor
            A representative sample of background/benign traffic (Shape: N, F).
            SHAP uses this as the baseline to compare anomalies against.
            Keep N small (e.g., 100-200) for performance.
        device : torch.device
            Compute device.
        """
        self.device = device
        self.wrapper = CIPHERWrapper(model, device)
        self.wrapper.eval()
        
        # Suppress SHAP PyTorch warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # GradientExplainer uses Integrated Gradients, which is mathematically exact 
            # for PyTorch transformers and avoids the additivity errors of DeepExplainer.
            self.explainer = shap.GradientExplainer(self.wrapper, background_data)
            
        self.feature_names = list(feature_names) if feature_names else CICIDS2018_FEATURES
        self.class_names = [k for k, v in sorted(CICIDS2018_LABEL_MAP.items(), key=lambda item: item[1])]

    def explain_instance(self, x_tensor: torch.Tensor, top_k: int = 5) -> Dict[str, Any]:
        """
        Explain a single anomalous network flow.
        
        Parameters
        ----------
        x_tensor : torch.Tensor
            The flow features (Shape: 1, F).
            
        Returns
        -------
        Dict containing the predicted class and top contributing features.
        """
        if x_tensor.dim() == 1:
            x_tensor = x_tensor.unsqueeze(0)
            
        x_tensor = x_tensor.to(self.device)
        
        # 1. Get model prediction
        with torch.no_grad():
            logits = self.wrapper(x_tensor)
            probs = torch.softmax(logits, dim=-1)
            pred_class_id = torch.argmax(probs, dim=-1).item()
            confidence = probs[0, pred_class_id].item()
            
        # 2. Calculate SHAP values
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # GradientExplainer returns a numpy array of shape (Batch, Features, Classes)
            shap_values = self.explainer.shap_values(x_tensor)
            
        # Extract values for the predicted class
        if isinstance(shap_values, list):
            pred_shap = shap_values[pred_class_id][0]
        else:
            # numpy array (B, F, C)
            pred_shap = shap_values[0, :, pred_class_id]
        
        # 3. Sort features by absolute contribution magnitude
        feature_importance = []
        for i, val in enumerate(pred_shap):
            feature_importance.append({
                "feature": self.feature_names[i],
                "raw_value": float(x_tensor[0, i].cpu()),
                "shap_value": float(val),
                "impact": "Increases" if val > 0 else "Decreases"
            })
            
        # Sort by absolute SHAP value (impact magnitude)
        feature_importance.sort(key=lambda x: abs(x["shap_value"]), reverse=True)
        
        return {
            "predicted_class": self.class_names[pred_class_id],
            "confidence": f"{confidence:.2%}",
            "top_features": feature_importance[:top_k]
        }


if __name__ == "__main__":
    # ── Smoke Test ────────────────────────────────────────────────────────────
    print("Testing CIPHERExplainer...")
    device = DEVICE
    
    # 1. Build untrained model for testing
    model = build_cipher_model(device=device)
    
    # 2. Create fake background data (e.g., 100 benign flows)
    n_feats = len(CICIDS2018_FEATURES)
    background_tensor = torch.randn(100, n_feats, device=device)
    
    # 3. Initialize Explainer
    print("Initializing DeepExplainer (this builds the computational graph)...")
    explainer = CIPHERExplainer(model, background_tensor, device)
    
    # 4. Explain a single "anomalous" flow
    anomalous_flow = torch.randn(1, n_feats, device=device) * 5.0  # Spiked values
    
    print("Calculating SHAP values...")
    explanation = explainer.explain_instance(anomalous_flow, top_k=3)
    
    print("\n[PASS] SHAP Explanation Generated:")
    print(f"Predicted Attack: {explanation['predicted_class']} ({explanation['confidence']})")
    print("Key Drivers:")
    for i, feat in enumerate(explanation['top_features'], 1):
        print(f"  {i}. {feat['feature']} = {feat['raw_value']:.2f}")
        print(f"     (SHAP contribution: {feat['shap_value']:+.4f} -> {feat['impact']} probability)")
