"""
splits.py — Train/validation/test splits for flow data.

Why not a shuffled split: flows from one attack session are near-duplicates.
A random split puts siblings of every test flow in the training set, which
inflates scores (e.g. RF binary F1 0.997 → 0.596 on CIC-IDS2017 when the split
respects experiments; Campos, arXiv:2611.36399).

Strategies
----------
random    Stratified shuffle. Kept only to reproduce the old numbers.
temporal  Sort by flow start time; earliest flows train, latest test.
          Needs a timestamp column (NetFlow v3 has one, v2 does not).
blocked   For each class, cut its rows into contiguous blocks in file order:
          first part train, then validation, then test. Every class appears in
          every split, and neighbouring flows of one session stay together.
          Assumes the file is roughly in capture order, as the CIC NetFlow
          files are distributed; use `temporal` when timestamps exist.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

STRATEGIES = ("random", "temporal", "blocked")


@dataclass
class Split:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    strategy: str

    def sizes(self) -> Dict[str, int]:
        return {"train": len(self.train), "val": len(self.val), "test": len(self.test)}


def _check_fracs(val_frac: float, test_frac: float) -> None:
    if not (0 <= val_frac < 1 and 0 < test_frac < 1 and val_frac + test_frac < 1):
        raise ValueError("Need 0 <= val_frac, 0 < test_frac and val_frac + test_frac < 1")


def random_split(y: np.ndarray, val_frac: float, test_frac: float, seed: int = 42) -> Split:
    from sklearn.model_selection import train_test_split

    _check_fracs(val_frac, test_frac)
    idx = np.arange(len(y))
    counts = np.bincount(y)
    stratify = y if counts[counts > 0].min() >= 3 else None
    tv, test = train_test_split(idx, test_size=test_frac, stratify=stratify, random_state=seed)
    if val_frac == 0:
        return Split(np.sort(tv), np.array([], dtype=int), np.sort(test), "random")
    strat_tv = y[tv] if stratify is not None else None
    train, val = train_test_split(
        tv, test_size=val_frac / (1 - test_frac), stratify=strat_tv, random_state=seed
    )
    return Split(np.sort(train), np.sort(val), np.sort(test), "random")


def temporal_split(timestamps: np.ndarray, val_frac: float, test_frac: float) -> Split:
    _check_fracs(val_frac, test_frac)
    order = np.argsort(timestamps, kind="stable")
    n = len(order)
    n_test = int(round(n * test_frac))
    n_val = int(round(n * val_frac))
    train = order[: n - n_val - n_test]
    val = order[n - n_val - n_test : n - n_test]
    test = order[n - n_test :]
    return Split(np.sort(train), np.sort(val), np.sort(test), "temporal")


def blocked_split(y: np.ndarray, val_frac: float, test_frac: float) -> Split:
    _check_fracs(val_frac, test_frac)
    train, val, test = [], [], []
    for cls in np.unique(y):
        rows = np.flatnonzero(y == cls)  # already in file order
        n = len(rows)
        n_test = max(1, int(round(n * test_frac))) if n >= 3 else 0
        n_val = max(1, int(round(n * val_frac))) if (n >= 3 and val_frac > 0) else 0
        n_train = n - n_val - n_test
        train.append(rows[:n_train])
        val.append(rows[n_train : n_train + n_val])
        test.append(rows[n_train + n_val :])
    cat = lambda parts: np.sort(np.concatenate(parts)) if parts else np.array([], dtype=int)  # noqa: E731
    return Split(cat(train), cat(val), cat(test), "blocked")


def make_split(
    strategy: str,
    y: np.ndarray,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    timestamps: Optional[np.ndarray] = None,
    seed: int = 42,
) -> Split:
    if strategy == "random":
        return random_split(y, val_frac, test_frac, seed)
    if strategy == "temporal":
        if timestamps is None:
            raise ValueError(
                "temporal split needs a flow timestamp column; NetFlow v2 has none. "
                "Use the NetFlow v3 dataset or --split blocked."
            )
        return temporal_split(np.asarray(timestamps), val_frac, test_frac)
    if strategy == "blocked":
        return blocked_split(y, val_frac, test_frac)
    raise ValueError(f"Unknown split strategy {strategy!r}; choose from {STRATEGIES}")


def describe_split(split: Split, y: np.ndarray, class_names: Optional[Dict[int, str]] = None) -> Dict:
    """Per-class counts per partition, plus classes missing from train or test."""
    out: Dict = {"strategy": split.strategy, "sizes": split.sizes(), "per_class": {}}
    for cls in np.unique(y):
        name = class_names.get(int(cls), str(cls)) if class_names else str(cls)
        out["per_class"][name] = {
            part: int((y[getattr(split, part)] == cls).sum()) for part in ("train", "val", "test")
        }
    out["missing_from_train"] = [k for k, v in out["per_class"].items() if v["train"] == 0]
    out["missing_from_test"] = [k for k, v in out["per_class"].items() if v["test"] == 0]
    return out
