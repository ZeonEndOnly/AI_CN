"""
data.py — Loading NetFlow datasets and choosing feature sets.

Fixes over the original loader in graph_builder.load_nf_parquet:
  * Row order is preserved when sampling, so order-based splits stay meaningful.
  * Unknown attack labels raise an error instead of silently becoming Benign.
  * Feature sets are explicit, so "shortcut" columns can be dropped and the
    effect reported.
"""

from __future__ import annotations

import glob
import logging
import os
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.config import CICIDS2018_FEATURES, CICIDS2018_LABEL_MAP_RAW

logger = logging.getLogger(__name__)

# Host identifiers: never model inputs.
IDENTIFIER_COLUMNS = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR"]

# Columns that can let a model recognise the testbed instead of the attack
# behaviour: ephemeral ports and the DNS transaction id are near-unique per
# session, and TTLs mostly encode which machine's OS sent the packet. Dropping
# them is a hypothesis to test, so scripts report results for both sets.
SHORTCUT_FEATURES = [
    "L4_SRC_PORT",
    "L4_DST_PORT",
    "DNS_QUERY_ID",
    "MIN_TTL",
    "MAX_TTL",
]

FEATURE_SETS: Dict[str, List[str]] = {
    "full": list(CICIDS2018_FEATURES),
    "no_shortcuts": [c for c in CICIDS2018_FEATURES if c not in SHORTCUT_FEATURES],
}

# Column names that carry a flow start time, in order of preference.
# NetFlow v2 has none; the v3 release adds flow start/end timestamps.
TIMESTAMP_CANDIDATES = [
    "FLOW_START_MILLISECONDS",
    "FLOW_START_MS",
    "FLOW_START",
    "Timestamp",
    "timestamp",
]


def resolve_data_path(path: str) -> str:
    """Return `path`, or a case-insensitive match next to it (V2 vs v2)."""
    if os.path.exists(path):
        return path
    folder, name = os.path.split(path)
    for candidate in glob.glob(os.path.join(folder or ".", "*")):
        if os.path.basename(candidate).lower() == name.lower():
            return candidate
    raise FileNotFoundError(
        f"Dataset not found at {path}. Download NF-CSE-CIC-IDS2018-v2 (or v3) from "
        "https://staff.itee.uq.edu.au/marius/NIDS_datasets/ and pass --data_path."
    )


def get_feature_columns(feature_set: str) -> List[str]:
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set {feature_set!r}; choose from {list(FEATURE_SETS)}")
    return list(FEATURE_SETS[feature_set])


def find_timestamp_column(df: pd.DataFrame) -> Optional[str]:
    for col in TIMESTAMP_CANDIDATES:
        if col in df.columns:
            return col
    return None


def encode_labels(
    attack: pd.Series,
    label_map_raw: Optional[Dict[str, tuple]] = None,
) -> np.ndarray:
    """
    Map raw `Attack` strings to integer ids.

    With `label_map_raw` (default: the 15-class CIC-IDS2018 map) unknown labels
    raise a ValueError listing them. Pass `label_map_raw={}` to build ids from
    the data instead (Benign first, then the rest alphabetically).
    """
    # v3 writes "DDOS_attack-HOIC" where v2 writes "DDOS attack-HOIC"
    norm = attack.astype(str).str.replace("_", " ", regex=False).str.strip().str.lower()
    if label_map_raw is None:
        label_map_raw = CICIDS2018_LABEL_MAP_RAW
    if not label_map_raw:
        names = sorted(n for n in norm.unique() if n != "benign")
        mapping = {"benign": 0, **{n: i + 1 for i, n in enumerate(names)}}
    else:
        mapping = {k: v[1] for k, v in label_map_raw.items()}
    ids = norm.map(mapping)
    unknown = sorted(norm[ids.isna()].unique())
    if unknown:
        raise ValueError(
            f"Unknown attack labels {unknown}. Add them to CICIDS2018_LABEL_MAP_RAW "
            "or call encode_labels(..., label_map_raw={}) for data-driven ids."
        )
    return ids.to_numpy(dtype=np.int64)


def encode_labels_auto(attack: pd.Series):
    """
    Use the 15-class CIC-IDS2018 v2 ids when every label is known to it,
    otherwise data-driven ids (NetFlow v3 groups attacks into broader classes).

    Returns (ids, class_names) where class_names maps id → label as written.
    """
    norm = attack.astype(str).str.replace("_", " ", regex=False).str.strip()
    lower = norm.str.lower()
    if set(lower.unique()) <= set(CICIDS2018_LABEL_MAP_RAW):
        ids = encode_labels(norm)
        names = {v[1]: v[0] for v in CICIDS2018_LABEL_MAP_RAW.values()}
        return ids, names
    ids = encode_labels(norm, label_map_raw={})
    first_spelling = dict(zip(lower, norm))
    names = {0: first_spelling.get("benign", "Benign")}
    others = sorted(n for n in lower.unique() if n != "benign")
    names.update({i + 1: first_spelling[n] for i, n in enumerate(others)})
    return ids, names


def load_netflow(
    path: str,
    sample_frac: float = 1.0,
    seed: int = 42,
    columns: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """
    Load a NetFlow parquet file. Sampling keeps the original row order.

    Adds `label_id` (15-class CIC-IDS2018 ids) when an `Attack` column exists.
    """
    path = resolve_data_path(path)
    df = pd.read_parquet(path, columns=list(columns) if columns else None)
    df.columns = [c.strip() for c in df.columns]

    if 0 < sample_frac < 1.0:
        df = df.sample(frac=sample_frac, random_state=seed).sort_index()
    df = df.reset_index(drop=True)

    if "Attack" in df.columns:
        df["label_id"], df.attrs["class_names"] = encode_labels_auto(df["Attack"])
    elif "label_id" in df.columns:
        df.attrs["class_names"] = {int(i): str(i) for i in sorted(df["label_id"].unique())}
    else:
        raise ValueError("No `Attack` or `label_id` column found in the dataset.")

    logger.info("Loaded %d flows, %d columns from %s", len(df), df.shape[1], path)
    return df


def to_matrix(df: pd.DataFrame, feature_cols: Sequence[str]) -> np.ndarray:
    """Feature matrix as float32 with NaN/inf replaced and float32-safe values."""
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Dataset is missing feature columns: {missing}")
    X = df[list(feature_cols)].to_numpy(dtype=np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    f32 = np.finfo(np.float32).max
    np.clip(X, -f32, f32, out=X)
    return X.astype(np.float32)
