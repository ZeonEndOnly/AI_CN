# Zero-day test: global time cut (2026-12-14)

Command: `python scripts/eval_zero_day.py --data_path data/NF-CSE-CIC-IDS2018-v3.parquet --sample_frac 0.3 --epochs 5 --batch_size 512`

Data: NF-CSE-CIC-IDS2018-v3, 0.3 sample, no_shortcuts features. The last 15% of
the timeline is the test set: 826,729 benign, 62,480 Bot and 15,990
Infiltration flows. Neither attack type appears in training. Alarm thresholds
are set on validation benign flows only, at a budget of 100 or 10 false alarms
per 10k benign flows. "Real FA" is the rate that threshold produced on test
benign flows.

| Model | AUC (unseen types) | Caught @100/10k | Real FA | Caught @10/10k | Real FA |
| --- | --- | --- | --- | --- | --- |
| XGBoost attack probability | 0.785 | 4.9% | 62.2 | 0.3% | 7.1 |
| Isolation Forest (benign only) | 0.791 | 0.0% | 96.6 | 0.0% | 7.1 |
| CIPHER reconstruction error (benign only) | 0.251 | 0.0% | 122.2 | 0.0% | 8.2 |
| Hybrid (max percentile of XGBoost and CIPHER) | 0.662 | 4.7% | 79.8 | 0.0% | 10.8 |

## Per class (AUC vs benign; caught at 100 / 10 false alarms per 10k)

| Model | Infiltration AUC | Infiltration caught | Bot AUC | Bot caught |
| --- | --- | --- | --- | --- |
| XGBoost | 0.532 | 21.4% / 1.3% | 0.850 | 0.7% / 0.0% |
| Isolation Forest | 0.480 | 0.2% / 0.01% | 0.871 | 0.0% / 0.0% |
| CIPHER reconstruction | 0.380 | 0.2% / 0.0% | 0.218 | 0.0% / 0.0% |
| Hybrid | 0.529 | 20.6% / 0.02% | 0.696 | 0.6% / 0.0% |

## What this shows

* **No score detects the unseen attack types at a usable false-alarm rate.**
  The best result is about 21% of Infiltration caught at 62 to 80 false alarms
  per 10k benign flows.
* **CIPHER's reconstruction error is inverted.** Bot flows (AUC 0.22) are
  reconstructed *more* easily than benign traffic. A likely reason (not yet
  verified): Bot beacons are short,
  regular flows, while benign traffic is diverse, so "hard to reconstruct"
  marks unusual benign traffic rather than attacks. Flipping the sign would
  score about 0.75, but choosing the direction after seeing the test set would
  be test-set tuning, so it is not reported as a result.
* Isolation Forest and XGBoost rank Bot well (AUC 0.85 to 0.87), but Bot's
  scores sit inside the bulk of benign scores, so at realistic alarm budgets
  they catch under 1%.
* The project does **not** claim zero-day detection. Supervised and
  reconstruction-based scores trained on these features do not transfer to
  unseen attack families on a time split.

Timings on an RTX 4060 laptop: total 52 min (XGBoost 2 min, Isolation Forest
24 s, transformer pretraining and scoring 46 min; validation loss 0.655 to
0.643 over 5 epochs).
