"""
benchmark_baselines.py — Classical baselines under the same split as CIPHER.

Every model sees the same rows, the same split strategy and the same metric
code (src/evaluation), so its numbers are directly comparable with
`train_cipher.py --split <same> --feature_set <same>`.

Examples
--------
  # Honest default: blocked split, with and without shortcut features
  python scripts/benchmark_baselines.py --data_path data/NF-CSE-CIC-IDS2018-v2.parquet

  # Reproduce the old (inflated) random-split setting for comparison
  python scripts/benchmark_baselines.py --split random --feature_sets full

  # Quick check with synthetic data, no dataset needed
  python scripts/benchmark_baselines.py --synthetic
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

from src.runtime import warm_up_accelerators
from src.config import CICIDS2018_CLASS_LABELS, DEFAULT_DATA_PATH, RESULTS_DIR, SEED
from src.data import (
    FEATURE_SETS,
    find_timestamp_column,
    get_feature_columns,
    load_netflow,
    to_matrix,
)
from src.evaluation.metrics import SUMMARY_HEADER, compute_metrics, per_class_table, summary_row
from src.evaluation.splits import STRATEGIES, describe_split, make_split

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("baselines")


def build_models(names, seed):
    models = {}
    for name in names:
        if name == "majority":
            models[name] = DummyClassifier(strategy="most_frequent")
        elif name == "rf":
            models[name] = RandomForestClassifier(
                n_estimators=100, n_jobs=-1, class_weight="balanced_subsample", random_state=seed
            )
        elif name == "hgb":
            models[name] = HistGradientBoostingClassifier(
                max_iter=300, class_weight="balanced", random_state=seed
            )
        elif name == "xgb":
            try:
                from xgboost import XGBClassifier
            except ImportError:
                logger.warning("xgboost not installed (pip install -e '.[baselines]'); skipping")
                continue
            models[name] = XGBClassifier(
                n_estimators=300, max_depth=8, learning_rate=0.1, tree_method="hist",
                device="cpu", n_jobs=-1, random_state=seed,
            )
        else:
            raise ValueError(f"Unknown model {name!r}")
    return models


def cap_per_class(idx, y, cap, seed):
    """Keep at most `cap` training rows per class (keeps rare classes whole)."""
    if not cap:
        return idx
    rng = np.random.default_rng(seed)
    keep = []
    for c in np.unique(y[idx]):
        rows = idx[y[idx] == c]
        keep.append(rows if len(rows) <= cap else rng.choice(rows, cap, replace=False))
    return np.sort(np.concatenate(keep))


def synthetic_frame(n=6000, seed=SEED):
    import pandas as pd

    rng = np.random.default_rng(seed)
    y = rng.choice([0, 1, 6, 12, 14], size=n, p=[0.8, 0.06, 0.06, 0.04, 0.04])
    cols = FEATURE_SETS["full"]
    X = rng.normal(size=(n, len(cols))) + y[:, None] * 0.3
    df = pd.DataFrame(X, columns=cols)
    df["label_id"] = y
    return df


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_path", default=DEFAULT_DATA_PATH)
    p.add_argument("--synthetic", action="store_true", help="Use generated data (pipeline check only)")
    p.add_argument("--split", choices=STRATEGIES, default="blocked")
    p.add_argument("--feature_sets", nargs="+", default=["full", "no_shortcuts"], choices=list(FEATURE_SETS))
    p.add_argument("--models", nargs="+", default=["majority", "rf", "hgb", "xgb"])
    p.add_argument("--sample_frac", type=float, default=0.3)
    p.add_argument("--val_frac", type=float, default=0.15)
    p.add_argument("--test_frac", type=float, default=0.15)
    p.add_argument("--max_train_per_class", type=int, default=200_000,
                   help="Cap training rows per class for speed (0 = no cap)")
    p.add_argument("--out", default=None, help="Output path stem (default docs/results/baselines_<split>)")
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()
    if not args.synthetic:
        warm_up_accelerators(torch_cuda=False)

    if args.synthetic:
        df = synthetic_frame(seed=args.seed)
    else:
        df = load_netflow(args.data_path, sample_frac=args.sample_frac, seed=args.seed)
    y = df["label_id"].to_numpy()
    ts_col = find_timestamp_column(df)
    split = make_split(
        args.split, y, args.val_frac, args.test_frac,
        timestamps=df[ts_col].to_numpy() if ts_col else None, seed=args.seed,
    )
    class_names = df.attrs.get("class_names", CICIDS2018_CLASS_LABELS)
    split_info = describe_split(split, y, class_names)
    logger.info("Split %s sizes %s", split.strategy, split.sizes())
    if split_info["missing_from_train"]:
        logger.warning("Classes missing from train: %s", split_info["missing_from_train"])

    train_idx = cap_per_class(split.train, y, args.max_train_per_class, args.seed)
    labels = sorted(np.unique(y).tolist())

    results = {}
    for fs in args.feature_sets:
        cols = get_feature_columns(fs)
        X = to_matrix(df, cols)
        for name, model in build_models(args.models, args.seed).items():
            key = f"{name} [{fs}]"
            # XGBoost needs contiguous class ids 0..K-1
            classes = np.unique(y[train_idx])
            enc = {c: i for i, c in enumerate(classes)}
            y_fit = np.vectorize(enc.get)(y[train_idx]) if name == "xgb" else y[train_idx]

            t0 = time.perf_counter()
            try:
                model.fit(X[train_idx], y_fit)
            except Exception as exc:  # keep the other models' results
                logger.error("%s failed: %s", key, exc)
                results[key] = {"error": str(exc)}
                continue
            fit_s = time.perf_counter() - t0

            t0 = time.perf_counter()
            proba = model.predict_proba(X[split.test])
            pred_s = time.perf_counter() - t0
            model_classes = classes if name == "xgb" else model.classes_
            y_pred = np.asarray(model_classes)[proba.argmax(axis=1)]
            full_proba = np.zeros((len(split.test), len(labels)))
            for j, c in enumerate(model_classes):
                full_proba[:, labels.index(c)] = proba[:, j]

            m = compute_metrics(y[split.test], y_pred, full_proba, class_names, labels=labels)
            m["fit_seconds"] = fit_s
            m["flows_per_second"] = len(split.test) / pred_s if pred_s > 0 else None
            m["n_train"] = int(len(train_idx))
            results[key] = m
            logger.info("%-24s macro-F1 %.3f | detection %.3f | FA/10k %.1f",
                        key, m["macro_f1"], m["attack_detection_rate"] or 0, m["false_alarms_per_10k_benign"] or 0)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    stem = args.out or os.path.join(RESULTS_DIR, f"baselines_{args.split}{'_synthetic' if args.synthetic else ''}")
    payload = {
        "data": "synthetic" if args.synthetic else os.path.basename(args.data_path),
        "sample_frac": None if args.synthetic else args.sample_frac,
        "split": split_info,
        "max_train_per_class": args.max_train_per_class,
        "results": results,
    }
    with open(stem + ".json", "w") as f:
        json.dump(payload, f, indent=2)
    with open(stem + ".md", "w") as f:
        f.write(f"# Baselines: {args.split} split\n\n{SUMMARY_HEADER}\n")
        ok = {k: v for k, v in results.items() if "error" not in v}
        f.write("\n".join(summary_row(k, v) for k, v in ok.items()))
        failed = {k: v["error"] for k, v in results.items() if "error" in v}
        if failed:
            f.write("\n\nFailed: " + "; ".join(f"{k}: {e}" for k, e in failed.items()))
        if ok:
            f.write("\n\n## Per-class recall\n\n" + per_class_table(ok) + "\n")
    logger.info("Wrote %s.json and %s.md", stem, stem)


if __name__ == "__main__":
    main()
