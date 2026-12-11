"""
demo_pipeline.py — CIPHER End-to-End AI Cybersecurity Pipeline

This script ties together the entire multi-agent system:
1. GNN + Transformer (CIPHER): Detects the anomaly.
2. Explainable AI (SHAP): Extracts the root cause features.
3. RAG LLM (DeepSeek + ChromaDB): Generates a MITRE ATT&CK report.
4. Reinforcement Learning (PPO): Takes autonomous mitigation action.
"""

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import pickle
import pandas as pd
import numpy as np
import logging
from stable_baselines3 import PPO

# Import custom modules
from src.config import DEVICE, MODELS_DIR, CICIDS2018_FEATURES, CICIDS2018_LABEL_MAP
from src.cipher_model import build_cipher_model
from src.explainer import CIPHERExplainer
from src.rag_analyst import RAGAnalyst, CIPHERAlert
from src.graph_builder import load_nf_parquet

logging.basicConfig(level=logging.ERROR) # Suppress warnings for clean demo output
import warnings
warnings.filterwarnings("ignore")

def load_all_models():
    print("[SYSTEM] Loading CIPHER Neural Network...")
    cipher = build_cipher_model(device=DEVICE)
    # Note: Loads weights if they exist, otherwise uses initialized weights for demo
    
    print("[SYSTEM] Loading SHAP Explainer...")
    # Generate a tiny dummy background for SHAP initialization
    dummy_bg = torch.zeros((100, len(CICIDS2018_FEATURES)), device=DEVICE)
    explainer = CIPHERExplainer(cipher, dummy_bg, DEVICE)
    
    print("[SYSTEM] Loading DeepSeek RAG Analyst...")
    analyst = RAGAnalyst(ollama_model="deepseek-r1:8b")
    
    print("[SYSTEM] Loading PPO RL Agent...")
    rl_path = os.path.join(MODELS_DIR, "ppo_cipher_agent.zip")
    rl_agent = None
    if os.path.exists(rl_path):
        rl_agent = PPO.load(rl_path)
    
    print("[SYSTEM] Loading Data Scaler...")
    scaler_path = os.path.join(MODELS_DIR, "cipher_scaler.pkl")
    scaler = None
    if os.path.exists(scaler_path):
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)
            
    # Load model weights if available
    cipher_path = os.path.join(MODELS_DIR, "cipher_finetuned.pth")
    if os.path.exists(cipher_path):
        cipher.load_state_dict(torch.load(cipher_path, map_location=DEVICE))
        cipher.eval()
            
    return cipher, explainer, analyst, rl_agent, scaler

def run_pipeline():
    print("\n" + "="*70)
    print("[INIT] INITIALIZING CIPHER MULTI-AGENT PIPELINE")
    print("="*70)
    
    cipher, explainer, analyst, rl_agent, scaler = load_all_models()
    
    # ── 1. Load a real sample from the dataset ────────────────────────────────
    print("\n[1] NETWORK SENSOR: Intercepting live network flow...")
    from src.config import PROJECT_ROOT
    df = load_nf_parquet(os.path.join(PROJECT_ROOT, "data/NF-CSE-CIC-IDS2018-v2.parquet"), sample_frac=0.0001)
    
    # Find an attack flow if possible, otherwise use the first one
    attack_flows = df[df["label_id"] != 0]
    if not attack_flows.empty:
        flow = attack_flows.iloc[0:1]
    else:
        flow = df.iloc[0:1]
        
    true_label = flow["Attack"].values[0] if "Attack" in flow.columns else "Unknown"
    print(f"    -> Flow Intercepted. True Label (for validation): {true_label}")
    
    # Preprocess
    raw_features = flow[[c for c in CICIDS2018_FEATURES if c in flow.columns]].fillna(0.0).values
    if scaler:
        scaled_features = scaler.transform(raw_features)
    else:
        scaled_features = raw_features
        
    x_tensor = torch.tensor(scaled_features, dtype=torch.float32, device=DEVICE)
    
    # ── 2. CIPHER Detection ───────────────────────────────────────────────────
    print("\n[2] CIPHER GNN: Analyzing flow...")
    with torch.no_grad():
        logits = explainer.wrapper(x_tensor)
        probs = torch.softmax(logits, dim=-1)
        pred_class_id = torch.argmax(probs, dim=-1).item()
        confidence = probs[0, pred_class_id].item()
        
    inverse_label_map = {v: k for k, v in CICIDS2018_LABEL_MAP.items()}
    predicted_attack = inverse_label_map.get(pred_class_id, "Unknown")
    
    print(f"    -> PREDICTION: {predicted_attack}")
    print(f"    -> CONFIDENCE: {confidence:.2%}")
    
    if pred_class_id == 0:
        print("\n[✓] Traffic is Benign. Pipeline resting.")
        return
        
    # ── 3. SHAP Explainability ────────────────────────────────────────────────
    print("\n[3] SHAP EXPLAINER: Extracting root-cause features...")
    explanation = explainer.explain_instance(x_tensor, top_k=3)
    
    shap_features = explanation["top_features"]
    for i, feat in enumerate(shap_features, 1):
        print(f"    -> {i}. {feat['feature']} (Value: {feat['raw_value']:.2f}) -> {feat['impact']}")
        
    # ── 4. RAG LLM Analyst ────────────────────────────────────────────────────
    print("\n[4] RAG LLM ANALYST: Querying MITRE ATT&CK and writing report...")
    alert = CIPHERAlert(
        flow_id="FLOW-9942",
        predicted_attack=predicted_attack,
        confidence=f"{confidence:.2%}",
        shap_features=shap_features
    )
    report = analyst.generate_report(alert)
    print("\n--- INCIDENT RESPONSE REPORT ---")
    print(report)
    print("--------------------------------")
    
    # ── 5. RL Response Agent ──────────────────────────────────────────────────
    print("\n[5] PPO RL AGENT: Deciding mitigation action...")
    if rl_agent:
        # Construct RL observation: [anomaly_score, class_id, confidence, bytes_in, bytes_out, repeated]
        obs = np.array([
            5.0, # Dummy anomaly score
            float(pred_class_id),
            confidence,
            raw_features[0][CICIDS2018_FEATURES.index("IN_BYTES")] if "IN_BYTES" in CICIDS2018_FEATURES else 0,
            raw_features[0][CICIDS2018_FEATURES.index("OUT_BYTES")] if "OUT_BYTES" in CICIDS2018_FEATURES else 0,
            1.0 # Assume repeated offender for demo
        ], dtype=np.float32)
        
        action, _ = rl_agent.predict(obs, deterministic=True)
        actions_map = {0: "MONITOR (No Action)", 1: "RATE LIMIT PORT", 2: "BLOCK IP ADDRESS", 3: "QUARANTINE HOST"}
        
        print(f"    -> ACTION TAKEN: ** {actions_map[int(action)]} **")
    else:
        print("    -> No RL Agent found. Mitigation skipped.")
        
    print("\n" + "="*70)
    print("[PASS] PIPELINE EXECUTION COMPLETE")
    print("="*70 + "\n")

if __name__ == "__main__":
    run_pipeline()
