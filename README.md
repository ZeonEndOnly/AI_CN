# CIPHER: Cyber Intelligence & Proactive Heuristic Response

![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)
![Ollama](https://img.shields.io/badge/Ollama-DeepSeek--R1-black.svg)
![Stable-Baselines3](https://img.shields.io/badge/RL-Stable--Baselines3-brightgreen.svg)

**CIPHER** is a cutting-edge, autonomous cybersecurity platform that leverages a multi-agent AI architecture to detect, explain, report, and mitigate network intrusions in real-time. Moving beyond traditional signature-based Intrusion Detection Systems (IDS), CIPHER uses a hybrid Graph Neural Network (GNN) and Transformer backbone to identify complex network anomalies.

---

## 🧠 System Architecture

The pipeline consists of four integrated AI agents:

1. **Detection (CIPHER GNN + Transformer):** A hybrid Neural Network trained on the CIC-IDS-2018 dataset (17.1M flows) that parses raw NetFlow data and interaction graphs to detect 14 distinct attack classes (e.g., DDoS, Brute Force, Infiltration, Botnets).
2. **Explainability (SHAP):** An XAI layer utilizing Integrated Gradients (`shap.GradientExplainer`) to unpack the neural network's black box and identify the exact network features (e.g., `IN_BYTES`, `TCP_FLAGS`) that triggered the anomaly.
3. **RAG LLM Analyst (Ollama + ChromaDB):** A Retrieval-Augmented Generation agent that maps the SHAP outputs to the **MITRE ATT&CK** enterprise framework using a local vector database, prompting `DeepSeek-r1:8b` to write professional Incident Response Reports.
4. **Autonomous Mitigation (PPO RL Agent):** A Proximal Policy Optimization reinforcement learning agent trained via `Stable-Baselines3` in a custom OpenAI Gym environment. It analyzes the alert state and learns to aggressively block attacks while heavily penalizing the disruption of benign traffic (False Positives).

### Pipeline Flow
```mermaid
graph LR
    A[Raw NetFlow] --> B[CIPHER Neural Network]
    B -->|Anomaly Detected| C[SHAP Explainer]
    C -->|Feature Drivers| D[ChromaDB / MITRE]
    D --> E[DeepSeek-R1 Analyst]
    E -->|Incident Report| F[PPO RL Agent]
    F -->|Action| G((Block / Isolate / Monitor))
```

---

## 💾 Dataset
This project uses the **NF-CSE-CIC-IDS2018-v2** dataset (converted to Parquet for high-throughput). It contains over 17.1 million network flows mapped across 43 features.

To handle massive class imbalances (e.g., millions of Benign flows vs. hundreds of SQL Injections), the training pipeline implements a PyTorch `WeightedRandomSampler` to mathematically supersample minority classes in every batch.

---

## 🚀 Getting Started

### 1. Requirements
Ensure you have Python 3.9+ and CUDA 12.1+ installed.
```bash
pip install -r requirements.txt
```
*Note: You must have [Ollama](https://ollama.com/) installed and running locally with the `deepseek-r1:8b` model pulled for the RAG Analyst to function.*

### 2. Training the CIPHER Network
To train the anomaly detection backbone on the full 17.1M row dataset (Note: requires ~8GB+ VRAM and takes several hours):
```bash
python scripts/train_cipher.py --phase both --data_path data/NF-CSE-CIC-IDS2018-v2.parquet
```

### 3. Training the RL Agent
To train the Proximal Policy Optimization (PPO) agent to take mitigation actions:
```bash
python scripts/train_rl.py
```

### 4. Running the End-to-End Pipeline
To run the full multi-agent simulation (intercepts a flow, detects anomaly, writes report, takes action):
```bash
python scripts/demo_pipeline.py
```

---

## 📈 Future Enhancements
- Exporting the CIPHER PyTorch model to ONNX for ultra-fast C++ inference.
- Connecting the RL Agent's action space to an Open vSwitch (OVS) SDN controller via Ansible playbooks.
- Dockerizing the multi-agent system into microservices.

## 📄 License
MIT License
