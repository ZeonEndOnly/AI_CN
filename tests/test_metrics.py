import numpy as np

from src.evaluation.metrics import SUMMARY_HEADER, compute_metrics, per_class_table, summary_row


def test_false_alarms_and_detection():
    y_true = np.array([0, 0, 0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 0, 0, 1, 1, 0, 2, 1])
    m = compute_metrics(y_true, y_pred, class_names={0: "Benign", 1: "DoS", 2: "Bot"})
    assert m["false_alarm_rate"] == 0.25
    assert m["false_alarms_per_10k_benign"] == 2500.0
    assert m["attack_detection_rate"] == 0.75  # 3 of 4 attacks flagged as some attack
    assert m["per_class"]["DoS"]["recall"] == 0.5
    assert 0 < m["macro_f1"] < 1


def test_macro_ignores_classes_absent_from_test():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 1])
    m = compute_metrics(y_true, y_pred, labels=[0, 1, 2])
    assert m["macro_f1"] == 1.0


def test_auc_and_tables():
    rng = np.random.default_rng(1)
    y_true = np.repeat([0, 1, 2], 50)
    scores = rng.random((150, 3))
    scores[np.arange(150), y_true] += 1.0
    m = compute_metrics(y_true, scores.argmax(1), scores, labels=[0, 1, 2])
    assert m["macro_auc_ovr"] > 0.9 and m["binary_auc"] > 0.9
    row = summary_row("model", m)
    assert row.startswith("| model |")
    assert row.count("|") == SUMMARY_HEADER.split("\n")[0].count("|")
    assert "| 0 |" in per_class_table({"a": m})
