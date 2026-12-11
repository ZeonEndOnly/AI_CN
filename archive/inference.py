"""
inference.py — Real-time inference engine (cleaned from old/vm_shared/working_architecture/MC_inf_engine.py)

Supports two modes:
  1. GAT-LSTM (graph-sequence based, ZMQ input from MC_pipeline equivalent)
  2. SST (tabular row-based, accepts raw dict or numpy array directly)

For GAT-LSTM real-time use: connect to a ZMQ publisher that emits JSON graph sequences.
For SST use: call predict_sst(feature_array) directly from any script.
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import pickle
import numpy as np
import torch
import torch.nn.functional as F
from typing import Optional, Dict, Any

from src.config import (
    GATLSTM_FEATURES, CICIDS2018_FEATURES,
    CICIDS2017_CLASS_LABELS, CICIDS2018_CLASS_LABELS,
    GAT_LSTM_MODEL_PATH, GAT_LSTM_SCALER_PATH,
    SST_MODEL_PATH, SST_SCALER_PATH,
    DEVICE, MODELS_DIR,
)
from src.models import build_gat_lstm, build_sst, AnomalyDetector, load_gat_lstm, load_sst
from torch_geometric.data import Data, Batch


# ══════════════════════════════════════════════════════════════════════════════
# SST Inference  (new — tabular, no ZMQ needed)
# ══════════════════════════════════════════════════════════════════════════════

class SSTInferenceEngine:
    """
    Wraps the SST Transformer for low-latency single-row inference.

    Usage:
        engine = SSTInferenceEngine()
        result = engine.predict(feature_dict)
        # or
        result = engine.predict(np.array([...]))  # shape (77,) or (B, 77)
    """

    def __init__(self,
                 model_path: str = SST_MODEL_PATH,
                 scaler_path: str = SST_SCALER_PATH,
                 anomaly_threshold: float = 0.05):

        # Load model
        ckpt = model_path if os.path.isfile(model_path) else \
               os.path.join(MODELS_DIR, "sst_pretrained.pth")
        if not os.path.isfile(ckpt):
            raise FileNotFoundError(
                f"No SST checkpoint found at {model_path} or {ckpt}.")
        self.model = load_sst(ckpt)

        # Load scaler
        if not os.path.isfile(scaler_path):
            raise FileNotFoundError(f"SST scaler not found at {scaler_path}.")
        with open(scaler_path, 'rb') as f:
            self.scaler = pickle.load(f)

        self.detector   = AnomalyDetector(self.model, anomaly_threshold)
        self.features   = CICIDS2018_FEATURES
        self.cls_labels = CICIDS2018_CLASS_LABELS
        print(f"[SSTInferenceEngine] Loaded from {ckpt}. Device: {DEVICE}")

    def _to_tensor(self, x) -> torch.Tensor:
        """Accept dict, list, or numpy array → (1, F) or (B, F) float32 tensor."""
        if isinstance(x, dict):
            arr = np.array([float(x.get(f, 0.0)) for f in self.features],
                            dtype=np.float32)
            arr = arr.reshape(1, -1)
        elif isinstance(x, np.ndarray):
            arr = x.astype(np.float32)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
        elif isinstance(x, torch.Tensor):
            return x.float().to(DEVICE)
        else:
            arr = np.array(x, dtype=np.float32).reshape(1, -1)

        arr = self.scaler.transform(arr)
        return torch.from_numpy(arr).to(DEVICE)

    def predict(self, x) -> Dict[str, Any]:
        """
        Classify + score for anomaly.

        Returns
        -------
        dict with keys:
          prediction        : str  class name
          class_id          : int
          confidence        : float  softmax confidence
          anomaly_score     : float  mean reconstruction MSE
          is_anomaly        : bool
          all_probabilities : list[float]
        """
        tensor = self._to_tensor(x)

        with torch.no_grad():
            logits = self.model.classify_forward(tensor)
            probs  = F.softmax(logits, dim=1)
            pred   = probs.argmax(1).item()
            conf   = probs[0, pred].item()

        score, flag = self.detector.predict(tensor)

        result = {
            "prediction":        self.cls_labels.get(pred, f"Class-{pred}"),
            "class_id":          pred,
            "confidence":        round(conf, 4),
            "anomaly_score":     round(score[0].item(), 6),
            "is_anomaly":        bool(flag[0].item()),
            "all_probabilities": [round(p, 4) for p in probs[0].cpu().tolist()],
        }

        if pred == 0 and not result["is_anomaly"]:
            print(f"[SST] ✅ Benign (conf={conf:.2%})")
        else:
            print(f"[SST] 🚨 ALERT → {result['prediction']} "
                  f"(conf={conf:.2%}, anomaly_score={result['anomaly_score']:.6f})")

        return result


# ══════════════════════════════════════════════════════════════════════════════
# GAT-LSTM Inference  (salvaged + cleaned from old MC_inf_engine.py)
# ══════════════════════════════════════════════════════════════════════════════

def _json_to_pyg(json_graph: dict, scaler) -> Optional[Data]:
    """Convert ZMQ JSON graph to PyG Data object (salvaged from MC_inf_engine.py)."""
    try:
        x = torch.tensor(json_graph['x'], dtype=torch.float)
        if x.numel() > 0 and scaler is not None:
            x = torch.from_numpy(
                scaler.transform(x.numpy()).astype(np.float32))
        ei = torch.tensor(json_graph['edge_index'], dtype=torch.long).t().contiguous()
        return Data(x=x, edge_index=ei)
    except Exception as exc:
        print(f"[GAT-LSTM inference] JSON → PyG conversion error: {exc}")
        return None


def run_gat_lstm_zmq_server(
        model_path: str = None,
        scaler_path: str = None,
        input_addr:  str = "tcp://localhost:5570",
        output_addr: str = "tcp://*:5561",
        sequence_length: int = 15):
    """
    ZMQ-based real-time GAT-LSTM inference server.
    Salvaged from old/vm_shared/working_architecture/MC_inf_engine.py.
    Listens on input_addr for graph sequences, publishes predictions on output_addr.
    """
    try:
        import zmq
    except ImportError:
        print("[GAT-LSTM] ERROR: pyzmq not installed. pip install pyzmq")
        return

    # Resolve paths
    _model  = model_path  or os.path.join(MODELS_DIR, "gat_lstm_retrained.pth")
    if not os.path.isfile(_model):
        _model = GAT_LSTM_MODEL_PATH
    _scaler = scaler_path or os.path.join(MODELS_DIR, "gat_lstm_scaler.pkl")
    if not os.path.isfile(_scaler):
        _scaler = GAT_LSTM_SCALER_PATH

    print(f"[GAT-LSTM] Loading model: {_model}")
    model = load_gat_lstm(_model)

    print(f"[GAT-LSTM] Loading scaler: {_scaler}")
    with open(_scaler, 'rb') as f:
        scaler = pickle.load(f)

    ctx = zmq.Context()
    sub = ctx.socket(zmq.SUB)
    sub.connect(input_addr)
    sub.setsockopt_string(zmq.SUBSCRIBE, "")
    pub = ctx.socket(zmq.PUB)
    pub.bind(output_addr)
    print(f"[GAT-LSTM] Listening: {input_addr}  Publishing: {output_addr}")

    while True:
        try:
            if sub.poll(timeout=5000):
                msg      = sub.recv_json()
                json_seq = msg.get('graph_sequence', [])
                if len(json_seq) < sequence_length:
                    print(f"[GAT-LSTM] Sequence too short: {len(json_seq)}/{sequence_length}")
                    continue

                pyg_seq = [_json_to_pyg(g, scaler) for g in json_seq]
                valid   = [g for g in pyg_seq if g is not None]
                if len(valid) < sequence_length:
                    continue

                batch               = Batch.from_data_list(valid).to(DEVICE)
                batch.num_sequences = 1

                with torch.no_grad():
                    logits, _ = model(batch)
                    probs     = F.softmax(logits, dim=1)
                    pred      = probs.argmax(1).item()

                label = CICIDS2017_CLASS_LABELS.get(pred, "UNKNOWN")
                conf  = probs[0, pred].item()

                if pred == 0:
                    print(f"[GAT-LSTM] ✅ {label} (conf={conf:.2%})")
                else:
                    print(f"[GAT-LSTM] 🚨 ALERT: {label} (conf={conf:.2%})")

                pub.send_json({
                    "prediction":        label,
                    "is_attack":         pred != 0,
                    "confidence":        conf,
                    "all_probabilities": probs.cpu().numpy().tolist()[0],
                })
            else:
                print("[GAT-LSTM] Waiting for graph sequence …")

        except KeyboardInterrupt:
            print("[GAT-LSTM] Shutting down.")
            break
        except Exception as exc:
            print(f"[GAT-LSTM] Error: {exc}")

    sub.close(); pub.close(); ctx.term()


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Real-time inference engine")
    p.add_argument("--mode", choices=["gat_lstm", "sst_demo"],
                   default="gat_lstm")
    p.add_argument("--anomaly_threshold", type=float, default=0.05)
    args = p.parse_args()

    if args.mode == "gat_lstm":
        run_gat_lstm_zmq_server()

    elif args.mode == "sst_demo":
        engine = SSTInferenceEngine(anomaly_threshold=args.anomaly_threshold)
        # Demo with a random benign-like feature vector
        dummy = np.zeros(len(CICIDS2018_FEATURES), dtype=np.float32)
        result = engine.predict(dummy)
        print(json.dumps(result, indent=2))
