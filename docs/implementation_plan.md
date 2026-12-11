# Implementation Plan: Autonomous Security Operations Center (A-SOC)

This document details the step-by-step implementation plan for the revamped A-SOC project, based on the `revamped.txt` report. The plan is organized into the four core phases: Foundational Setup, Detection Engine, Decision Engine, and Integration.

---
## Phase 1: Foundational Setup (The Digital Twin & Data Pipeline)

**Goal:** Establish a stable, high-fidelity digital twin and a robust data pipeline to feed the A-SOC components.

### 1.1. Environment Setup

1.  **Activate Virtual Environment:** Ensure the Python virtual environment (`gnn_env_py39`) is active for all Python-related commands. (This is now handled by Gemini's context).
2.  **Install Python Libraries:**
    *   `pip install -r requirements.txt`
3.  **Install Network Emulation Software:**
    *   Choose and install a high-fidelity network emulation platform: **GNS3** or **EVE-NG**. (This requires manual installation outside of this plan, but is a critical prerequisite).
    *   **Decision Point:** Confirm the choice of GNS3 or EVE-NG. For initial development, GNS3 might be simpler for single-machine deployment.

### 1.2. Digital Twin Topology Definition & Automation

1.  **Design Network Topology:**
    *   Sketch a representative network topology (e.g., several subnets, servers, clients, firewalls, switches) suitable for simulating various attack scenarios. This should align with concepts like Zero Trust segments.
2.  **Automate Topology Deployment (IaC):**
    *   Learn to interact with the chosen emulator's API (GNS3 API / EVE-NG API).
    *   Develop **Ansible Playbooks** (or Terraform configurations) to:
        *   Programmatically create/destroy the network topology within GNS3/EVE-NG.
        *   Configure network devices (routers, switches, firewalls) within the emulated environment.
        *   Deploy virtual machines/containers (clients, servers, attack hosts) and configure their network interfaces.
        *   Ensure a reproducible and version-controlled digital twin setup.

### 1.3. Data Collection from Digital Twin

1.  **Integrate SDN Controller/NetFlow:**
    *   If using an SDN controller (e.g., Ryu, OpenDaylight) in the digital twin:
        *   Deploy the controller within the GNS3/EVE-NG environment.
        *   Configure switches to send flow statistics (e.g., OpenFlow messages) to the controller.
        *   Modify/Develop a script (e.g., similar to `MC_roller.py` in `old/`) to collect and process these flow statistics.
    *   If using NetFlow/IPFIX:
        *   Configure network devices in the digital twin to export NetFlow/IPFIX records.
        *   Deploy a NetFlow collector (e.g., Argus, nProbe, or a simple custom script) to capture these records.
2.  **Real-time Data Stream (e.g., ZMQ):**
    *   Establish a mechanism (e.g., ZeroMQ as in `old/`) to stream processed flow data from the collector/controller to downstream A-SOC components.

### 1.4. Offline Dataset Preprocessing for TGN

1.  **Download CSE-CIC-IDS2018:** Obtain the CSE-CIC-IDS2018 dataset.
2.  **Feature Engineering & Graph Conversion:**
    *   Develop a Python script to:
        *   Read raw network traffic data (e.g., PCAP files) or pre-processed flows from CSE-CIC-IDS2018.
        *   Extract relevant features. This is critical for resolving the 7 vs 78 feature mismatch from the old project. Define a comprehensive feature set (e.g., 20-30 features) that captures network flow characteristics, behavioral aspects, and potentially host-level information.
        *   Convert sequential flow data into dynamic graph representations suitable for a Temporal Graph Network.
        *   Define nodes (e.g., IPs, ports) and edges (e.g., connections, flow interactions) and their associated features over time.
        *   Handle time-windowing and graph sequencing.
        *   Label graph sequences with attack types (Benign, DDoS, Brute Force, etc.).
3.  **Data Storage:**
    *   Store the processed dynamic graph datasets in an efficient format (e.g., `.pkl` files containing PyTorch Geometric `Data` objects, or a graph database if scale is a concern).

---
## Phase 2: The Detection Engine (TGN Model)

**Goal:** Implement, train, and evaluate a state-of-the-art Temporal Graph Network for intrusion detection.

### 2.1. TGN Model Implementation

1.  **Define TGN Architecture:**
    *   Choose a specific TGN variant (e.g., TGAT, TGN from PyTorch Geometric or DGL).
    *   Implement the model using **PyTorch Geometric**.
    *   Design internal components: GNN layers (e.g., GAT, GraphSAGE), memory modules, temporal encoders, and a classification head for multi-class output.

### 2.2. Training & Evaluation Pipeline

1.  **Data Loaders:** Develop custom PyTorch `DataLoader`s to efficiently load the pre-processed dynamic graph sequences.
2.  **Training Script:**
    *   Implement the training loop for the TGN model.
    *   Include loss function (e.g., Cross-Entropy for multi-class), optimizer (e.g., Adam), and learning rate scheduler.
    *   **Self-Supervised Pre-training (Optional but Recommended):** Implement a pre-training phase using a task like link prediction or future event prediction on large amounts of unlabeled/benign network traffic.
    *   Implement a fine-tuning phase on the labeled attack data.
3.  **Evaluation Metrics:**
    *   Track standard classification metrics: Accuracy, Precision, Recall, F1-Score (per class and macro/micro averages), ROC AUC.
4.  **Model Saving & Loading:**
    *   Implement functionality to save model checkpoints during training and load the best-performing model.

---
## Phase 3: The Decision Engine (Reinforcement Learning Agent)

**Goal:** Train an intelligent RL agent to make optimal, dynamic response decisions in the digital twin.

### 3.1. RL Environment Definition

1.  **Integrate Digital Twin as Environment:**
    *   Create a custom OpenAI Gym-like environment interface in Python that wraps the GNS3/EVE-NG digital twin.
    *   The environment should be able to:
        *   Initialize/reset the network to a baseline state.
        *   Apply attack scenarios (via attack simulator).
        *   Receive an action from the RL agent.
        *   Execute the action on the network (via Ansible).
        *   Return the new network state (observations) and a reward.
2.  **Define State Space:**
    *   What information does the RL agent need to make a decision? (e.g., detected threat type, compromised host IDs, affected network segments, network load, security policy violations). This will be a flattened vector or a graph representation derived from the TGN's output and network telemetry.
3.  **Define Action Space:**
    *   List all possible discrete actions the agent can take (e.g., `isolate_host(id)`, `block_ip(ip)`, `reroute_traffic(segment_id)`, `throttle_port(port_id)`).
4.  **Define Reward Function:**
    *   Crucially, design a reward function that:
        *   Positively rewards neutralizing attacks quickly.
        *   Negatively rewards collateral damage (e.g., disrupting legitimate traffic, unnecessary downtime).
        *   Considers long-term security posture.

### 3.2. Attack Simulator Implementation

1.  **Develop Attack Injection Module:**
    *   Create a script that can programmatically launch various predefined attack types (DDoS, Port Scan, Malware C2, etc.) within the digital twin.
    *   Integrate this with the RL environment to challenge the agent.

### 3.3. RL Agent Training

1.  **Choose RL Algorithm:** Select an appropriate RL algorithm (e.g., DQN, PPO, A2C) from **Stable-Baselines3** or **RLlib**.
2.  **Training Loop:**
    *   Train the RL agent within the custom digital twin environment.
    *   Monitor training progress (e.g., episode rewards, convergence).
3.  **Policy Saving & Loading:** Save the trained agent's policy for inference.

---
## Phase 4: Integration and Closing the Loop

**Goal:** Assemble all A-SOC components into a fully functional, autonomous system.

### 4.1. Real-time Inference Pipeline

1.  **Integrate TGN for Detection:**
    *   Create an inference module that continuously ingests real-time flow data from the digital twin.
    *   Feed this data into the trained TGN model for threat detection.
2.  **Integrate RL Agent for Decision:**
    *   When the TGN detects a high-confidence threat, pass relevant state information to the trained RL agent.
    *   The RL agent will output the chosen optimal action.

### 4.2. SOAR Workflow Orchestration

1.  **Develop Ansible Response Playbooks:**
    *   Create specific Ansible playbooks for each defined action in the RL agent's action space (e.g., `isolate_host.yml`, `block_ip.yml`). These playbooks will interact directly with the emulated network devices.
2.  **Connect RL Agent to Playbooks:**
    *   Implement a "responder" module that translates the RL agent's chosen action into executing the corresponding Ansible playbook via Python.

### 4.3. Monitoring and Visualization

1.  **Build a Basic Dashboard:**
    *   Develop a simple web-based or CLI dashboard to:
        *   Display current network topology and status.
        *   Show real-time threat alerts from the TGN.
        *   Log actions taken by the RL agent and their outcomes.
        *   Provide insights into the overall security posture of the digital twin.

---
## Continuous Improvement & Maintenance

1.  **Regular Model Retraining:** Periodically retrain the TGN with new data, including newly identified attack patterns.
2.  **RL Agent Fine-tuning:** Continuously evaluate and fine-tune the RL agent's policy within the digital twin as the threat landscape evolves.
3.  **Digital Twin Updates:** Keep the digital twin's device images and configurations updated to reflect real-world network evolution.
4.  **Expand Action Space:** Introduce new, more sophisticated response actions for the RL agent to learn.
5.  **Explainability Integration (XAI):** As development progresses, integrate XAI techniques to make the TGN's detections and the RL agent's decisions more transparent and auditable.

