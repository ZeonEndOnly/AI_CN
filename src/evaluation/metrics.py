"""
metrics.py — One metric report for every model, so comparisons are fair.

Headline numbers are macro-F1 and per-class recall, not accuracy: on CIC-IDS2018
about 88% of flows are Benign, so accuracy mostly measures the Benign class.
Analyst-facing numbers are the attack detection rate and false alarms per
10,000 benign flows.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: Optional[np.ndarray] = None,
    class_names: Optional[Dict[int, str]] = None,
    benign_id: int = 0,
    labels: Optional[Sequence[int]] = None,
) -> Dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if labels is None:
        labels = sorted(set(np.unique(y_true)) | set(np.unique(y_pred)))
    labels = list(labels)
    present = [c for c in labels if (y_true == c).any()]

    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    per_class = {}
    for i, c in enumerate(labels):
        name = class_names.get(int(c), str(c)) if class_names else str(c)
        per_class[name] = {
            "precision": float(p[i]),
            "recall": float(r[i]),
            "f1": float(f[i]),
            "support": int(s[i]),
        }

    true_attack = y_true != benign_id
    pred_attack = y_pred != benign_id
    n_benign = int((~true_attack).sum())
    false_alarms = int((pred_attack & ~true_attack).sum())

    out = {
        "n_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        # Macro over classes present in the test set, so a class absent from
        # this split neither helps nor hurts.
        "macro_f1": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=present, average="weighted", zero_division=0)),
        "attack_detection_rate": float(pred_attack[true_attack].mean()) if true_attack.any() else None,
        "false_alarm_rate": float(false_alarms / n_benign) if n_benign else None,
        "false_alarms_per_10k_benign": float(1e4 * false_alarms / n_benign) if n_benign else None,
        "per_class": per_class,
    }

    if y_score is not None:
        y_score = np.asarray(y_score)
        try:
            if y_score.ndim == 2 and len(present) > 2:
                col = {c: i for i, c in enumerate(labels)}
                sub = y_score[:, [col[c] for c in present]]
                sub = sub / np.clip(sub.sum(axis=1, keepdims=True), 1e-12, None)
                mask = np.isin(y_true, present)
                out["macro_auc_ovr"] = float(
                    roc_auc_score(y_true[mask], sub[mask], labels=present, multi_class="ovr", average="macro")
                )
            attack_score = 1 - y_score[:, labels.index(benign_id)] if y_score.ndim == 2 else y_score
            if true_attack.any() and (~true_attack).any():
                out["binary_auc"] = float(roc_auc_score(true_attack, attack_score))
        except ValueError:
            pass
    return out


def summary_row(name: str, m: Dict) -> str:
    def fmt(v, pct=False):
        if v is None:
            return "n/a"
        return f"{100 * v:.1f}%" if pct else f"{v:.3f}"

    fa = m["false_alarms_per_10k_benign"]
    fa_txt = "n/a" if fa is None else f"{fa:.1f}"
    return (
        f"| {name} | {fmt(m['macro_f1'])} | {fmt(m['balanced_accuracy'])} | "
        f"{fmt(m['attack_detection_rate'], True)} | {fa_txt} | {fmt(m['accuracy'], True)} |"
    )


SUMMARY_HEADER = (
    "| Model | Macro-F1 | Balanced acc. | Attack detection | False alarms / 10k benign | Accuracy |\n"
    "| --- | --- | --- | --- | --- | --- |"
)


def per_class_table(results: Dict[str, Dict]) -> str:
    """Markdown table of per-class recall, one column per model."""
    models = list(results)
    classes = list(next(iter(results.values()))["per_class"])
    lines = ["| Class | Support | " + " | ".join(models) + " |",
             "| --- | --- | " + " | ".join("---" for _ in models) + " |"]
    for c in classes:
        support = results[models[0]]["per_class"][c]["support"]
        if support == 0:
            continue
        recalls = " | ".join(f"{results[m]['per_class'][c]['recall']:.3f}" for m in models)
        lines.append(f"| {c} | {support} | {recalls} |")
    return "\n".join(lines)
