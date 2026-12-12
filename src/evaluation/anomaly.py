"""
anomaly.py — Metrics for scoring flows as normal vs. anomalous.

Used for the zero-day test: on a global time cut some attack types never appear
in training, so a classifier cannot name them. Instead each model gives every
test flow a score (higher = more suspicious) and we ask how well that score
separates benign traffic from each unseen attack type.

Thresholds are set on *validation* benign flows, never on the test set, at a
fixed false-alarm budget (e.g. 100 or 10 alarms per 10,000 benign flows).
"""

from __future__ import annotations

from typing import Dict, Iterable, Mapping, Optional

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

DEFAULT_ALARM_BUDGETS = (100.0, 10.0)  # false alarms per 10k benign flows


def thresholds_from_benign(benign_scores: np.ndarray, budgets: Iterable[float]) -> Dict[float, float]:
    """Score threshold that flags at most ``budget`` per 10k of these benign flows."""
    benign_scores = np.asarray(benign_scores, dtype=np.float64)
    out = {}
    for b in budgets:
        q = 1.0 - float(b) / 10_000.0
        out[float(b)] = float(np.quantile(benign_scores, q)) if len(benign_scores) else float("inf")
    return out


def _auc(y_bin: np.ndarray, s: np.ndarray) -> Optional[float]:
    if len(np.unique(y_bin)) < 2:
        return None
    return float(roc_auc_score(y_bin, s))


def _ap(y_bin: np.ndarray, s: np.ndarray) -> Optional[float]:
    if len(np.unique(y_bin)) < 2:
        return None
    return float(average_precision_score(y_bin, s))


def anomaly_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    thresholds: Mapping[float, float],
    class_names: Mapping[int, str],
    benign_id: int = 0,
    unseen_ids: Iterable[int] = (),
) -> Dict:
    """
    Separation of benign vs. attack flows by an anomaly score.

    Returns overall AUC / average precision (all attacks vs benign), the same
    for unseen attack types only, per-class AUC against benign, and, for each
    alarm budget, the realised false-alarm rate on test benign flows and the
    detection rate overall, on unseen types and per class.
    """
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=np.float64)
    unseen_ids = [int(c) for c in unseen_ids]
    is_benign = y_true == benign_id
    is_attack = ~is_benign
    is_unseen = np.isin(y_true, unseen_ids)

    res: Dict = {
        "n_benign": int(is_benign.sum()),
        "n_attack": int(is_attack.sum()),
        "n_unseen": int(is_unseen.sum()),
        "auc_all": _auc(is_attack.astype(int), scores),
        "ap_all": _ap(is_attack.astype(int), scores),
    }
    sel = is_benign | is_unseen
    res["auc_unseen"] = _auc(is_unseen[sel].astype(int), scores[sel]) if is_unseen.any() else None
    res["ap_unseen"] = _ap(is_unseen[sel].astype(int), scores[sel]) if is_unseen.any() else None

    per_class = {}
    for c in np.unique(y_true[is_attack]):
        m = is_benign | (y_true == c)
        per_class[class_names.get(int(c), str(c))] = {
            "n": int((y_true == c).sum()),
            "unseen_in_train": int(c) in unseen_ids,
            "auc_vs_benign": _auc((y_true[m] == c).astype(int), scores[m]),
        }

    budgets = {}
    for budget, thr in thresholds.items():
        flagged = scores > thr
        row = {
            "threshold": float(thr),
            "false_alarms_per_10k_benign": float(flagged[is_benign].mean() * 10_000) if is_benign.any() else None,
            "detection_all": float(flagged[is_attack].mean()) if is_attack.any() else None,
            "detection_unseen": float(flagged[is_unseen].mean()) if is_unseen.any() else None,
            "detection_per_class": {},
        }
        for c in np.unique(y_true[is_attack]):
            row["detection_per_class"][class_names.get(int(c), str(c))] = float(flagged[y_true == c].mean())
        budgets[f"{budget:g}"] = row
    res["per_class"] = per_class
    res["budgets"] = budgets
    return res


def anomaly_table(results: Mapping[str, Dict]) -> str:
    """Markdown summary, one row per model."""
    budgets = None
    for r in results.values():
        if "budgets" in r:
            budgets = list(r["budgets"])
            break
    budgets = budgets or []
    head = ["Model", "AUC (all attacks)", "AUC (unseen types)"]
    for b in budgets:
        head += [f"Unseen caught @{b}/10k", f"Real FA @{b}/10k"]
    lines = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]

    def f(v, pct=False):
        if v is None:
            return "n/a"
        return f"{v * 100:.1f}%" if pct else f"{v:.3f}"

    for name, r in results.items():
        if "error" in r:
            lines.append(f"| {name} | failed: {r['error'][:60]} |" + " |" * (len(head) - 2))
            continue
        row = [name, f(r["auc_all"]), f(r["auc_unseen"])]
        for b in budgets:
            br = r["budgets"][b]
            fa = br["false_alarms_per_10k_benign"]
            row += [f(br["detection_unseen"], pct=True), "n/a" if fa is None else f"{fa:.1f}"]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)
