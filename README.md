# CIPHER: Cyber Intelligence and Proactive Heuristic Response

![CI](https://github.com/ZeonEndOnly/AI_CN/actions/workflows/ci.yml/badge.svg)
![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.4+-ee4c2c.svg)

CIPHER is a network intrusion detection project. It classifies NetFlow records
with a self-supervised tabular Transformer, explains each alert with SHAP,
drafts an incident report with a local LLM grounded in MITRE ATT&CK, and
proposes a response.

The project is being rebuilt around one principle: **every number in this
README must survive a leakage-aware evaluation.** The status table below says
honestly what works today.

## Status

| Component | State |
| --- | --- |
| Flow Transformer (SST): masked-feature pretraining + classifier | Working |
| Leakage-aware splits, shortcut-feature ablation, shared metrics | Working (v0.2) |
| Classical baselines on the identical split (RF, HistGBDT, XGBoost) | Working (v0.2) |
| SHAP explanations per alert | Working |
| RAG analyst (Ollama + ChromaDB + MITRE ATT&CK) | Prototype, 5-technique knowledge base |
| GraphSAGE host-graph pathway + cross-attention fusion | Code exists, **not yet trained on real graphs** (training feeds an empty graph) |
| PPO response agent | Prototype on synthetic alerts; to be replaced by a policy engine with human approval |
| Live capture lab, dashboard | Planned |

## Architecture

```mermaid
graph LR
    A[NetFlow records] --> B[Flow Transformer]
    B -->|alert| C[SHAP explainer]
    C -->|top features| D[RAG analyst<br/>MITRE ATT&CK]
    D -->|report| E[Response proposal]
    E -->|approved| F((Block / rate-limit / monitor))
```

## Quickstart

```bash
# Python 3.11+; install CPU or CUDA PyTorch first if you want a specific build
pip install -e ".[dev,baselines]"        # add ,xai,llm,rl for SHAP, the analyst and the RL prototype
pytest                                    # unit tests, no dataset needed
python scripts/benchmark_baselines.py --synthetic   # pipeline check on generated data
```

### Dataset

Download **NF-CSE-CIC-IDS2018-v2** (or the v3 release, which adds flow
timestamps) from the [UQ NetFlow datasets page](https://staff.itee.uq.edu.au/marius/NIDS_datasets/)
and place the parquet file at `data/NF-CSE-CIC-IDS2018-v2.parquet`. Data and
model checkpoints are not stored in Git.

### Train and evaluate

```bash
# Baselines and CIPHER on the same leakage-aware split
python scripts/benchmark_baselines.py --data_path data/NF-CSE-CIC-IDS2018-v3.parquet --split temporal_per_class
python scripts/train_cipher.py --phase both --data_path data/NF-CSE-CIC-IDS2018-v3.parquet \
    --split temporal_per_class --feature_set no_shortcuts --batch_size 512

# Reproduce the old random-split setting, for comparison only
python scripts/train_cipher.py --phase both --split random --feature_set full
```

Results land in `docs/results/` as JSON and Markdown tables.

## How evaluation works

* **Splits** (`src/evaluation/splits.py`). `temporal_per_class` (recommended,
  needs the v3 dataset's flow timestamps) trains on each class's earliest flows
  and tests on its latest, so flows from one attack session do not straddle the
  split and every class stays in training. `temporal` is a single global time
  cut, which leaves some attack types unseen in training (a zero-day setting).
  `blocked` cuts each class in file order, but the v2 parquet turned out to be
  fully shuffled (attack runs average about one row), so on v2 it behaves like
  `random`, which is kept only to reproduce old numbers.
* **Feature sets** (`src/data.py`). `no_shortcuts` drops ports, the DNS
  transaction id and TTLs, which can identify testbed machines rather than
  attack behaviour. Results are reported for both sets.
* **Metrics** (`src/evaluation/metrics.py`). Macro-F1, per-class recall,
  attack detection rate and false alarms per 10,000 benign flows. Accuracy is
  reported but not used as a headline, because about 88% of test flows are
  Benign.

## Earlier results and why they are being re-run

The first CIPHER evaluation (`docs/paper_benchmark_results.json`) reported 98.5%
accuracy and 0.766 macro-F1. Those numbers are retired because:

1. The split was a stratified random shuffle.
2. The "unseen" test set was a fresh 1% sample of the whole dataset, so part of
   it overlapped CIPHER's training data, while the baselines were trained on
   only 51k rows (`legacy/gen3_cipher_v1/evaluate_paper_benchmarks.py`).
3. Even so, Random Forest matched CIPHER (0.772 vs 0.766 macro-F1).
4. Cross-dataset tests on CIC-IDS2017 reached 0.44 DDoS recall
   (`docs/cross_dataset_benchmark_results.json`).

New numbers from `scripts/benchmark_baselines.py` and `scripts/train_cipher.py`
will replace this section.

## Repository layout

```
src/                 models, data loading, evaluation, explainer, analyst, RL prototype
scripts/             training, baselines, demo and older evaluation scripts
tests/               unit tests (run in CI)
docs/                design notes, earlier result files
legacy/              earlier generations (GAT-LSTM + SDN lab, Hadoop/Spark pipeline)
```

## Roadmap

1. Honest baselines and CIPHER numbers on blocked and temporal splits (in progress).
2. Wire the GraphSAGE pathway to real per-window host graphs and report an ablation, or remove it.
3. Docker Compose lab (attacker, victim, flow sensor) with one shared feature extractor for training and live inference.
4. Full MITRE ATT&CK knowledge base, structured LLM output and prompt-injection tests.
5. Policy engine with a human approval queue that applies real firewall rules in the lab.
6. Dashboard and demo video.

## License

MIT
