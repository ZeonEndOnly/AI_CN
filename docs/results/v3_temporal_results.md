# NetFlow v3 results (2026-12-12)

Dataset: NF-CSE-CIC-IDS2018-v3 (20.1M flows), 0.3 sample in time order.
Split sizes: 4,224,261 train / 905,199 val / 905,199 test.
Hardware: RTX 4060 laptop (CIPHER), CPU (tree baselines).

## 1. Per-class time split (`--split temporal_per_class`)

Each class's earliest flows go to training and its latest 15% to test, so every
class is seen in training but the test traffic is always later than the
training traffic.

| Model | Features | Macro-F1 | Balanced acc. | Detection | False alarms / 10k benign | Accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| Majority class | full | 0.062 | 0.067 | 0.0% | 0 | 87.1% |
| Random Forest | full | 0.663 | 0.764 | 94.1% | 400.8 | 94.7% |
| HistGradientBoosting | full | 0.624 | 0.785 | 99.1% | 3940.8 | 63.8% |
| XGBoost | full | 0.622 | 0.722 | 94.5% | 239.1 | 96.4% |
| Random Forest | no_shortcuts | 0.631 | 0.760 | 95.7% | 1726.8 | 83.8% |
| HistGradientBoosting | no_shortcuts | 0.618 | 0.793 | 97.8% | 3715.6 | 66.5% |
| XGBoost | no_shortcuts | 0.648 | 0.743 | 91.5% | 194.2 | 96.7% |
| **CIPHER** | no_shortcuts | 0.644 | 0.733 | 94.3% | **107.0** | **97.8%** |

CIPHER also reached macro AUC 0.985 and weighted F1 0.976. Fine-tuning stopped
early after 5 epochs (best validation macro-F1 0.682). Total run time 2h34m.

### Per-class recall (no_shortcuts)

| Class | CIPHER | XGBoost |
| --- | --- | --- |
| Benign | 0.99 | 0.981 |
| DoS Hulk | 1.00 | 0.999 |
| DoS SlowHTTPTest | 0.00 | 0.000 |
| DoS Slowloris | 0.83 | 0.845 |
| DoS GoldenEye | 1.00 | 1.000 |
| DDoS LOIC-HTTP | 0.98 | 0.982 |
| DDoS HOIC | 1.00 | 0.926 |
| DDoS LOIC-UDP | 0.88 | 1.000 |
| Brute Force-Web | 0.14 | 0.205 |
| Brute Force-XSS | 0.96 (precision 0.04) | 0.957 |
| SQL Injection | 0.00 | 0.000 |
| FTP-BruteForce | 1.00 | 1.000 |
| SSH-Bruteforce | 1.00 | 0.999 |
| Infiltration | 0.22 | 0.260 |
| Bot | 1.00 | 0.995 |

## 2. Global time cut (`--split temporal`, zero-day setting)

The last 15% of the timeline is the test set. Bot and Infiltration never appear
in training; the test window holds Benign (826,729), Bot (62,480) and
Infiltration (15,990).

| Model | Features | Macro-F1 | Detection | False alarms / 10k benign |
| --- | --- | --- | --- | --- |
| Random Forest | no_shortcuts | 0.319 | 4.0% | 15.9 |
| XGBoost | no_shortcuts | 0.319 | 4.0% | 7.7 |

Both models score 0.000 recall on Bot and Infiltration: supervised classifiers
do not detect attack types they were not trained on.

## What this shows

* Moving from the shuffled v2 file to a time-ordered test set costs every model
  0.13 to 0.15 macro-F1 (XGBoost 0.797 to 0.648). That gap is the leakage the
  old evaluation hid.
* CIPHER and XGBoost are tied on macro-F1 (0.644 vs 0.648). CIPHER raises the
  fewest false alarms of any model (107 vs 194 per 10k benign flows) while
  detecting more attacks (94.3% vs 91.5%).
* SlowHTTPTest and SQL Injection get zero recall from every model without the
  shortcut features, and web attacks and Infiltration stay weak.
* Next: score unseen attack types with CIPHER's reconstruction-error anomaly
  score on the global time cut.

Raw JSON outputs and logs were produced by `scripts/benchmark_baselines.py` and
`scripts/train_cipher.py` and are kept with the local run (not committed).
