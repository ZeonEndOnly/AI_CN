"""
eval_zero_day.py — Can a model flag attack types it never saw in training?

On a global time cut of NF-CSE-CIC-IDS2018-v3 (last 15% of the timeline is the
test set), Bot and Infiltration never appear in training. Supervised
classifiers name only the classes they were trained on, and Random Forest and
XGBoost catch about 4% of those test attacks.

This script gives every test flow an anomaly score from several models and
measures how well each score separates benign traffic from the unseen attack
types. Thresholds come from validation benign flows at fixed false-alarm
budgets (100 and 10 per 10k benign), never from the test set.

Models
------
xgb_attack_prob   Supervised XGBoost on the seen classes; score = 1 - P(benign).
isolation_forest  Unsupervised, fit on training benign flows only.
sst_recon         CIPHER's Flow Transformer pretrained with masked-feature
                  reconstruction on training benign flows only; score = the
                  error when each feature is hidden in turn.
hybrid            Per flow, the larger of the xgb and sst scores after each is
                  turned into a percentile of validation benign scores.

Usage
-----
  python scripts/eval_zero_day.py --data_path data/NF-CSE-CIC-IDS2018-v3.parquet
  python scripts/eval_zero_day.py --synthetic        # pipeline check, CPU, ~1 min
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

from src.runtime import warm_up_accelerators
from src.config import CICIDS2018_CLASS_LABELS, MODELS_DIR, RESULTS_DIR, SEED, SST_CONFIG
from src.data import FEATURE_SETS, find_timestamp_column, get_feature_columns, load_netflow, to_matrix
from src.evaluation.anomaly import (
    DEFAULT_ALARM_BUDGETS, anomaly_metrics, anomaly_table, thresholds_from_benign,
)
from src.evaluation.splits import describe_split, make_split

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("zero_day")


def synthetic_frame(n=12000, seed=SEED):
    """Time-ordered toy data where class 14 appears only at the end."""
    import pandas as pd

    rng = np.random.default_rng(seed)
    cols = FEATURE_SETS["full"]
    t = np.arange(n)
    y = rng.choice([0, 1, 6], size=n, p=[0.85, 0.08, 0.07])
    late = t > int(n * 0.8)
    y[late & (rng.random(n) < 0.15)] = 14
    X = np.abs(rng.normal(size=(n, len(cols))))
    X[y == 1] += 2.0
    X[y == 6, :5] += 3.0
    X[y == 14, 5:12] += 2.5
    df = pd.DataFrame(X, columns=cols)
    df["FLOW_START_MILLISECONDS"] = t
    df["label_id"] = y
    df.attrs["class_names"] = dict(CICIDS2018_CLASS_LABELS)
    return df


def preprocess(X_train, *others):
    """log1p on non-negative columns (flow counters are heavy-tailed), then standardise on train."""
    from sklearn.preprocessing import StandardScaler

    nonneg = (X_train >= 0).all(axis=0)

    def tf(X):
        X = X.astype(np.float32, copy=True)
        X[:, nonneg] = np.log1p(X[:, nonneg])
        return X

    scaler = StandardScaler()
    out = [scaler.fit_transform(tf(X_train)).astype(np.float32)]
    out += [scaler.transform(tf(X)).astype(np.float32) for X in others]
    return out


def benign_percentile(ref_benign, scores):
    ref = np.sort(np.asarray(ref_benign, dtype=np.float64))
    return np.searchsorted(ref, scores, side="right") / max(1, len(ref))


def run_xgb(X_tr, y_tr, X_list, seed):
    from xgboost import XGBClassifier

    classes = np.unique(y_tr)
    remap = {c: i for i, c in enumerate(classes)}
    yy = np.vectorize(remap.get)(y_tr)
    clf = XGBClassifier(
        n_estimators=300, max_depth=8, learning_rate=0.1, tree_method="hist",
        device="cpu", n_jobs=-1, random_state=seed,
    )
    clf.fit(X_tr, yy)
    b = remap[0]
    return [1.0 - clf.predict_proba(X)[:, b] for X in X_list]


def run_iforest(X_benign, X_list, seed):
    from sklearn.ensemble import IsolationForest

    iso = IsolationForest(n_estimators=200, max_samples=256, n_jobs=-1, random_state=seed)
    iso.fit(X_benign)
    return [-iso.score_samples(X) for X in X_list]


def run_sst(X_benign_tr, X_benign_val, X_list, args):
    import torch
    from src.models import SSTTransformer

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    cfg = dict(SST_CONFIG)
    cfg["num_features"] = X_benign_tr.shape[1]
    if args.synthetic:
        cfg.update(d_model=32, nhead=4, num_encoder_layers=2, dim_feedforward=64)
    torch.manual_seed(args.seed)
    model = SSTTransformer(cfg).to(device)
    ckpt = args.sst_ckpt or os.path.join(MODELS_DIR, "sst_zero_day.pth")

    if args.reuse_ckpt and os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=device))
        logger.info("Loaded SST checkpoint %s", ckpt)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        Xt = torch.from_numpy(X_benign_tr)
        Xv = torch.from_numpy(X_benign_val[: 100_000])
        best = float("inf")
        os.makedirs(os.path.dirname(ckpt) or ".", exist_ok=True)
        for ep in range(1, args.epochs + 1):
            model.train()
            perm = torch.randperm(len(Xt))
            losses = []
            for i in range(0, len(Xt), args.batch_size):
                xb = Xt[perm[i : i + args.batch_size]].to(device)
                opt.zero_grad()
                _, _, loss = model.pretrain_forward(xb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                losses.append(loss.item())
            model.eval()
            with torch.no_grad():
                vl = np.mean([
                    model.pretrain_forward(Xv[i : i + args.batch_size].to(device))[2].item()
                    for i in range(0, len(Xv), args.batch_size)
                ])
            logger.info("SST epoch %d/%d | train %.4f | val %.4f", ep, args.epochs, np.mean(losses), vl)
            if vl < best:
                best = vl
                torch.save(model.state_dict(), ckpt)
        model.load_state_dict(torch.load(ckpt, map_location=device))

    def score(X):
        out = []
        bs = args.batch_size * 4
        with torch.no_grad():
            for i in range(0, len(X), bs):
                xb = torch.from_numpy(X[i : i + bs]).to(device)
                out.append(model.masked_reconstruction_error(xb).float().cpu().numpy())
        return np.concatenate(out) if out else np.array([])

    return [score(X) for X in X_list]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_path", default="data/NF-CSE-CIC-IDS2018-v3.parquet")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--feature_set", default="no_shortcuts", choices=list(FEATURE_SETS))
    p.add_argument("--sample_frac", type=float, default=0.3)
    p.add_argument("--val_frac", type=float, default=0.15)
    p.add_argument("--test_frac", type=float, default=0.15)
    p.add_argument("--models", nargs="+", default=["xgb_attack_prob", "isolation_forest", "sst_recon", "hybrid"])
    p.add_argument("--max_train_per_class", type=int, default=200_000, help="cap for the XGBoost training set")
    p.add_argument("--max_benign_train", type=int, default=1_000_000, help="benign rows used to pretrain the SST")
    p.add_argument("--max_val_benign", type=int, default=300_000, help="validation benign rows used for thresholds")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--sst_ckpt", default=None)
    p.add_argument("--reuse_ckpt", action="store_true", help="skip SST training if the checkpoint exists")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--out", default=None)
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()
    if not args.cpu:
        warm_up_accelerators()
    if args.synthetic:
        args.epochs = min(args.epochs, 3)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    df = synthetic_frame(seed=args.seed) if args.synthetic else load_netflow(
        args.data_path, sample_frac=args.sample_frac, seed=args.seed)
    ts_col = find_timestamp_column(df)
    if ts_col is None:
        raise SystemExit("The zero-day test needs flow timestamps (use NetFlow v3).")
    y = df["label_id"].to_numpy()
    split = make_split("temporal", y, args.val_frac, args.test_frac, timestamps=df[ts_col].to_numpy(), seed=args.seed)
    class_names = df.attrs.get("class_names", CICIDS2018_CLASS_LABELS)
    split_info = describe_split(split, y, class_names)
    X = to_matrix(df, get_feature_columns(args.feature_set))
    del df

    y_tr, y_va, y_te = y[split.train], y[split.val], y[split.test]
    seen = set(np.unique(y_tr).tolist())
    unseen_ids = sorted(int(c) for c in np.unique(y_te) if c not in seen and c != 0)
    logger.info("Unseen attack types in test: %s", [class_names.get(c, c) for c in unseen_ids])

    X_tr, X_va, X_te = preprocess(X[split.train], X[split.val], X[split.test])
    del X

    # Training rows for XGBoost: cap per class.
    keep = []
    for c in np.unique(y_tr):
        idx = np.flatnonzero(y_tr == c)
        if args.max_train_per_class and len(idx) > args.max_train_per_class:
            idx = rng.choice(idx, args.max_train_per_class, replace=False)
        keep.append(idx)
    keep = np.sort(np.concatenate(keep))

    ben_tr = np.flatnonzero(y_tr == 0)
    if len(ben_tr) > args.max_benign_train:
        ben_tr = np.sort(rng.choice(ben_tr, args.max_benign_train, replace=False))
    ben_va = np.flatnonzero(y_va == 0)
    if len(ben_va) > args.max_val_benign:
        ben_va = np.sort(rng.choice(ben_va, args.max_val_benign, replace=False))
    X_bva = X_va[ben_va]

    raw = {}
    timings = {}
    for name in [m for m in args.models if m != "hybrid"]:
        t1 = time.time()
        try:
            if name == "xgb_attack_prob":
                s_val, s_te = run_xgb(X_tr[keep], y_tr[keep], [X_bva, X_te], args.seed)
            elif name == "isolation_forest":
                s_val, s_te = run_iforest(X_tr[ben_tr], [X_bva, X_te], args.seed)
            elif name == "sst_recon":
                s_val, s_te = run_sst(X_tr[ben_tr], X_bva, [X_bva, X_te], args)
            else:
                raise ValueError(f"unknown model {name}")
            raw[name] = (s_val, s_te)
        except Exception as exc:  # keep the other models' results
            logger.exception("%s failed", name)
            raw[name] = exc
        timings[name] = round(time.time() - t1, 1)
        logger.info("%s done in %.0fs", name, timings[name])

    if "hybrid" in args.models:
        parts = [raw.get(k) for k in ("xgb_attack_prob", "sst_recon")]
        if all(isinstance(pt, tuple) for pt in parts):
            hv = np.maximum(*[benign_percentile(pt[0], pt[0]) for pt in parts])
            ht = np.maximum(*[benign_percentile(pt[0], pt[1]) for pt in parts])
            raw["hybrid"] = (hv, ht)
        else:
            raw["hybrid"] = RuntimeError("needs xgb_attack_prob and sst_recon")

    results = {}
    for name, val in raw.items():
        if isinstance(val, Exception):
            results[name] = {"error": f"{type(val).__name__}: {val}"}
            continue
        s_val, s_te = val
        thr = thresholds_from_benign(s_val, DEFAULT_ALARM_BUDGETS)
        results[name] = anomaly_metrics(y_te, s_te, thr, class_names, unseen_ids=unseen_ids)
        r = results[name]
        logger.info("%s | AUC all %s | AUC unseen %s | unseen caught @100/10k %s",
                    name, r["auc_all"], r["auc_unseen"], r["budgets"]["100"]["detection_unseen"])

    stem = args.out or os.path.join(RESULTS_DIR, "zero_day_temporal" + ("_synthetic" if args.synthetic else ""))
    os.makedirs(os.path.dirname(stem), exist_ok=True)
    payload = {
        "data": "synthetic" if args.synthetic else os.path.basename(args.data_path),
        "feature_set": args.feature_set,
        "sample_frac": None if args.synthetic else args.sample_frac,
        "seed": args.seed,
        "split": split_info,
        "unseen_classes": [class_names.get(c, str(c)) for c in unseen_ids],
        "sst_epochs": args.epochs,
        "timings_s": timings,
        "results": results,
    }
    with open(stem + ".json", "w") as f:
        json.dump(payload, f, indent=2)
    md = [
        "# Zero-day test (global time cut)",
        "",
        f"Data: {payload['data']} | features: {args.feature_set} | unseen in training: "
        + (", ".join(payload["unseen_classes"]) or "none"),
        "",
        "Thresholds are set on validation benign flows. 'Real FA' is the false-alarm rate that",
        "threshold actually gives on test benign flows.",
        "",
        anomaly_table(results),
        "",
    ]
    with open(stem + ".md", "w") as f:
        f.write("\n".join(md))
    logger.info("Wrote %s.{json,md} in %.0fs", stem, time.time() - t0)


if __name__ == "__main__":
    main()
