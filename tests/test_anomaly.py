import numpy as np

from src.evaluation.anomaly import anomaly_metrics, anomaly_table, thresholds_from_benign


def test_thresholds_respect_budget():
    rng = np.random.default_rng(0)
    benign = rng.normal(size=100_000)
    thr = thresholds_from_benign(benign, [100, 10])
    assert abs((benign > thr[100.0]).mean() * 10_000 - 100) < 5
    assert thr[10.0] > thr[100.0]


def test_anomaly_metrics_separates_unseen():
    rng = np.random.default_rng(1)
    y = np.array([0] * 5000 + [3] * 500 + [7] * 500)
    s = np.concatenate([rng.normal(size=5000), rng.normal(3, 1, 500), rng.normal(0, 1, 500)])
    thr = thresholds_from_benign(rng.normal(size=20_000), [100])
    names = {0: "Benign", 3: "Seen", 7: "Unseen"}
    m = anomaly_metrics(y, s, thr, names, unseen_ids=[3])
    assert m["auc_unseen"] > 0.95
    assert m["per_class"]["Unseen"]["auc_vs_benign"] < 0.6
    assert m["budgets"]["100"]["detection_unseen"] > 0.5
    assert m["n_unseen"] == 500
    assert "Model" in anomaly_table({"x": m})
