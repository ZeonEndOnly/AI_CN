# Legacy code

Kept for history. Nothing here is imported by `src/` or `scripts/`, and it is
excluded from linting and tests. Some files import names that no longer exist
in `src/config.py`.

| Folder | Generation | What it was |
| --- | --- | --- |
| `gen1_gat_lstm_sdn/` | 1 | GAT-LSTM classifier on CIC-IDS2017 with a Mininet + Ryu SDN lab and ZeroMQ streaming. Its known flaw: training used 78 features while the runtime pipeline produced 7. |
| `gen2_sst_hadoop/` | 2 | First self-supervised tabular Transformer, with an HDFS, Hive and Spark ETL pipeline. |
| `gen3_cipher_v1/` | 3 | The first CIPHER benchmark script. Its "unseen" test set was a fresh random 1% sample of the whole dataset, so it overlapped CIPHER's training data, and baselines were trained on far fewer rows. Replaced by `scripts/benchmark_baselines.py` and the evaluation in `scripts/train_cipher.py`. |
