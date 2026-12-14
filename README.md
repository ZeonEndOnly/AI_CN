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
| Classical baselines on the identical split (RF, HistGBDT, XGBoost) | Working, results on NetFlow v3 |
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

Download **NF-CSE-CIC-IDS2018-v3** (recommended: it has flow timestamps;
v2 also works but its rows are shuffled) from the [UQ NetFlow datasets page](https://staff.itee.uq.edu.au/marius/NIDS_datasets/)
and place the file under `data/` and pass it with `--data_path`. Data and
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

## Results (NetFlow v3, time-ordered test set)

Per-class time split, no_shortcuts features, same split for every model.
Full tables, per-class recall and the zero-day test are in
[`docs/results/v3_temporal_results.md`](docs/results/v3_temporal_results.md).

| Model | Macro-F1 | Detection | False alarms / 10k benign |
| --- | --- | --- | --- |
| Random Forest | 0.631 | 95.7% | 1726.8 |
| HistGradientBoosting | 0.618 | 97.8% | 3715.6 |
| XGBoost | 0.648 | 91.5% | 194.2 |
| **CIPHER** | 0.644 | 94.3% | **107.0** |

* CIPHER ties XGBoost on macro-F1 and raises about half as many false alarms.
* Testing on later traffic costs every model 0.13 to 0.15 macro-F1 compared
  with the shuffled v2 file.
* On a global time cut, where Bot and Infiltration never appear in training,
  Random Forest and XGBoost detect 4% of attacks.
* Anomaly scores do not fix that. At 100 false alarms per 10k benign flows the
  best score catches 4.9% of the unseen attacks, and CIPHER's reconstruction
  error is inverted (AUC 0.25): Bot flows are easier to reconstruct than
  benign ones. See [`docs/results/zero_day_temporal.md`](docs/results/zero_day_temporal.md).
* SlowHTTPTest and SQL Injection are missed by every model without the
  shortcut features.

## Earlier results (retired)

The first CIPHER evaluation (`docs/paper_benchmark_results.json`) reported 98.5%
accuracy and 0.766 macro-F1. Those numbers are retired because:

1. The split was a stratified random shuffle of a file that is itself shuffled.
2. The "unseen" test set was a fresh 1% sample of the whole dataset, so part of
   it overlapped CIPHER's training data, while the baselines were trained on
   only 51k rows (`legacy/gen3_cipher_v1/evaluate_paper_benchmarks.py`).
3. Even so, Random Forest matched CIPHER (0.772 vs 0.766 macro-F1).
4. Cross-dataset tests on CIC-IDS2017 reached 0.44 DDoS recall
   (`docs/cross_dataset_benchmark_results.json`).

## Repository layout

```
src/                 models, data loading, evaluation, explainer, analyst, RL prototype
scripts/             training, baselines, demo and older evaluation scripts
tests/               unit tests (run in CI)
docs/                design notes, earlier result files
legacy/              earlier generations (GAT-LSTM + SDN lab, Hadoop/Spark pipeline)
```

## Roadmap

1. Unseen attack types: anomaly scoring was tested and failed (see results). Next ideas are per-host behaviour over time windows (the graph pathway) and better recall on the small web-attack classes.
2. Wire the GraphSAGE pathway to real per-window host graphs and report an ablation, or remove it.
3. Docker Compose lab (attacker, victim, flow sensor) with one shared feature extractor for training and live inference.
4. Full MITRE ATT&CK knowledge base, structured LLM output and prompt-injection tests.
5. Policy engine with a human approval queue that applies real firewall rules in the lab.
6. Dashboard and demo video.

## License

MIT
