import numpy as np
import pandas as pd
import pytest

from src.data import (
    FEATURE_SETS,
    SHORTCUT_FEATURES,
    encode_labels,
    load_netflow,
    resolve_data_path,
    to_matrix,
)


def test_feature_sets():
    assert len(FEATURE_SETS["full"]) == 41
    assert not set(SHORTCUT_FEATURES) & set(FEATURE_SETS["no_shortcuts"])
    assert "IPV4_SRC_ADDR" not in FEATURE_SETS["full"]


def test_unknown_labels_are_an_error_not_benign():
    with pytest.raises(ValueError, match="portscan"):
        encode_labels(pd.Series(["Benign", "PortScan"]))


def test_known_and_data_driven_labels():
    ids = encode_labels(pd.Series(["Benign", "Bot", "DDOS attack-HOIC"]))
    assert ids.tolist() == [0, 14, 6]
    ids = encode_labels(pd.Series(["Benign", "zeta", "alpha"]), label_map_raw={})
    assert ids.tolist() == [0, 2, 1]


def test_load_keeps_row_order_and_finds_case_variant(tmp_path):
    n = 200
    df = pd.DataFrame({c: np.arange(n, dtype=float) for c in FEATURE_SETS["full"]})
    df["Attack"] = ["Benign"] * 150 + ["Bot"] * 50
    path = tmp_path / "NF-CSE-CIC-IDS2018-V2.parquet"
    df.to_parquet(path)
    import os

    # On case-insensitive filesystems (Windows, macOS) the given path already exists
    assert os.path.samefile(resolve_data_path(str(tmp_path / "NF-CSE-CIC-IDS2018-v2.parquet")), path)
    out = load_netflow(str(path), sample_frac=0.5)
    assert len(out) == 100
    assert np.all(np.diff(out["IN_BYTES"].to_numpy()) > 0), "sampling must preserve file order"
    assert set(out["label_id"]) <= {0, 14}


def test_to_matrix_cleans_values():
    df = pd.DataFrame({"a": [1.0, np.inf, np.nan], "b": [-np.inf, 2.0, 1e300]})
    X = to_matrix(df, ["a", "b"])
    assert X.dtype == np.float32 and np.isfinite(X).all()
    with pytest.raises(KeyError):
        to_matrix(df, ["missing"])


def test_v3_style_labels_become_data_driven():
    from src.data import encode_labels_auto

    ids, names = encode_labels_auto(pd.Series(["Benign", "BruteForce", "Bot", "Benign"]))
    assert names == {0: "Benign", 1: "Bot", 2: "BruteForce"}
    assert ids.tolist() == [0, 2, 1, 0]
    ids, names = encode_labels_auto(pd.Series(["Benign", "Bot"]))
    assert len(names) == 15 and ids.tolist() == [0, 14]


def test_v3_underscore_names_map_to_v2_classes():
    from src.data import encode_labels_auto

    ids, names = encode_labels_auto(pd.Series(["Benign", "DDOS_attack-HOIC", "Brute_Force_-Web", "SQL_Injection"]))
    assert ids.tolist() == [0, 6, 8, 10] and len(names) == 15
