import numpy as np
import pytest

from src.evaluation.splits import describe_split, make_split


def _labels():
    # Benign everywhere, then two attack "sessions" in file order
    return np.array([0] * 600 + [1] * 200 + [0] * 100 + [2] * 100)


def _check_partition(split, n):
    allidx = np.concatenate([split.train, split.val, split.test])
    assert len(allidx) == n
    assert len(np.unique(allidx)) == n  # disjoint and complete


@pytest.mark.parametrize("strategy", ["random", "blocked"])
def test_partition_is_disjoint_and_complete(strategy):
    y = _labels()
    split = make_split(strategy, y, 0.15, 0.15)
    _check_partition(split, len(y))


def test_blocked_keeps_every_class_and_respects_order():
    y = _labels()
    split = make_split("blocked", y, 0.15, 0.15)
    info = describe_split(split, y)
    assert info["missing_from_train"] == [] and info["missing_from_test"] == []
    for cls in np.unique(y):
        tr = split.train[y[split.train] == cls]
        te = split.test[y[split.test] == cls]
        assert tr.max() < te.min(), "test rows of a class must come after its train rows"


def test_temporal_orders_by_time():
    rng = np.random.default_rng(0)
    ts = rng.permutation(1000).astype(float)
    y = np.zeros(1000, dtype=int)
    split = make_split("temporal", y, 0.1, 0.2, timestamps=ts)
    _check_partition(split, 1000)
    assert ts[split.train].max() < ts[split.val].min() <= ts[split.val].max() < ts[split.test].min()


def test_temporal_without_timestamps_explains_itself():
    with pytest.raises(ValueError, match="timestamp"):
        make_split("temporal", np.zeros(10, dtype=int))


def test_unknown_strategy():
    with pytest.raises(ValueError):
        make_split("shuffle-everything", np.zeros(10, dtype=int))
