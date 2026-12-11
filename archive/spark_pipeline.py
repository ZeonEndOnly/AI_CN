"""
spark_pipeline.py — PySpark-based CIC-IDS-2018 preprocessing.

What this script does:
  1. Reads raw CIC-IDS-2018 CSV files from CICIDS2018_CSV_DIR via PySpark
  2. Enforces schema on 77 feature columns
  3. Drops data-leakage columns (Src IP, Dst IP, Timestamp, Flow ID)
  4. Cleans Inf/NaN values and clips outliers
  5. Applies class-balancing (random undersampling of Benign class)
  6. Writes cleaned data to Parquet at CICIDS2018_PARQUET_DIR

PySpark is used because the raw dataset is ~21 GB and will OOM pandas.
All downstream scripts (train_sst.py, evaluate.py) read the Parquet output.

Requirements:
  pip install pyspark findspark

Usage:
    python src/spark_pipeline.py
    python src/spark_pipeline.py --no_balance       # skip undersampling
    python src/spark_pipeline.py --benign_ratio 3   # 3:1 benign:attack
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse

from src.config import (
    CICIDS2018_CSV_DIR, CICIDS2018_PARQUET_DIR,
    CICIDS2018_FEATURES, CICIDS2018_LABEL_MAP,
)

# ─── Feature schema (all doubles) ────────────────────────────────────────────
LEAKAGE_COLS = {
    'src_ip', 'dst_ip', 'src_port', 'timestamp', 'flow_id',
    'src ip', 'dst ip', 'src port', 'timestamp', 'flow id',
}
LABEL_COL    = 'label'


def clean_col(name: str) -> str:
    return name.strip().lower().replace(' ', '_').replace('-', '_')


def run_pipeline(args):
    try:
        from pyspark.sql import SparkSession
        from pyspark.sql import functions as F
        from pyspark.sql.types import DoubleType
    except ImportError:
        print("[spark_pipeline] ERROR: PySpark not installed.")
        print("  Install with: pip install pyspark")
        sys.exit(1)

    spark = (SparkSession.builder
             .appName("CIC-IDS-2018-Pipeline")
             .config("spark.driver.memory", "8g")
             .config("spark.executor.memory", "8g")
             .config("spark.sql.shuffle.partitions", "200")
             .config("spark.driver.maxResultSize", "4g")
             .getOrCreate())

    spark.sparkContext.setLogLevel("WARN")
    print("[spark_pipeline] Spark session started.")
    print(f"[spark_pipeline] Reading CSVs from: {CICIDS2018_CSV_DIR}")

    # ── 1. Read all CSVs ─────────────────────────────────────────────────────
    raw = spark.read.csv(
        CICIDS2018_CSV_DIR,
        header=True,
        inferSchema=True,
        encoding='latin1',
    )
    print(f"[spark_pipeline] Raw rows: {raw.count():,}  Columns: {len(raw.columns)}")

    # ── 2. Normalise column names ─────────────────────────────────────────────
    renamed = raw
    for col in raw.columns:
        renamed = renamed.withColumnRenamed(col, clean_col(col))
    print("[spark_pipeline] Columns normalised.")

    # ── 3. Drop leakage columns ───────────────────────────────────────────────
    existing_leakage = [c for c in renamed.columns
                        if clean_col(c) in LEAKAGE_COLS or c in LEAKAGE_COLS]
    renamed = renamed.drop(*existing_leakage)
    print(f"[spark_pipeline] Dropped {len(existing_leakage)} leakage columns: {existing_leakage}")

    # ── 4. Select only required feature + label columns ───────────────────────
    available_feats = [f for f in CICIDS2018_FEATURES if f in renamed.columns]
    missing_feats   = [f for f in CICIDS2018_FEATURES if f not in renamed.columns]
    if missing_feats:
        print(f"[spark_pipeline] WARNING: {len(missing_feats)} features missing in CSV: {missing_feats[:5]} …")
        for mf in missing_feats:
            renamed = renamed.withColumn(mf, F.lit(0.0))
        available_feats = CICIDS2018_FEATURES

    select_cols = available_feats + [LABEL_COL]
    df = renamed.select(*select_cols)

    # ── 5. Cast features to Double, clean Inf/NaN ────────────────────────────
    for feat in available_feats:
        df = (df
              .withColumn(feat, F.col(feat).cast(DoubleType()))
              .withColumn(feat, F.when(F.col(feat).isNull(), 0.0)
                                 .when(F.isnan(F.col(feat)), 0.0)
                                 .when(F.col(feat) == float('inf'), 1e9)
                                 .when(F.col(feat) == float('-inf'), -1e9)
                                 .otherwise(F.col(feat))))

    print("[spark_pipeline] Inf/NaN cleaning complete.")

    # ── 6. Map labels to canonical names ─────────────────────────────────────
    # The raw CSVs use slightly different label strings per day;
    # map to the canonical CICIDS2018_LABEL_MAP keys.
    label_mapping = {
        # Common variants found in the raw CSVs
        'benign':                       'Benign',
        'ddos attacks-loic-http':       'DDoS attacks-LOIC-HTTP',
        'ddos attack-hoic':             'DDOS attack-HOIC',
        'ddos attack-loic-udp':         'DDOS attack-LOIC-UDP',
        'dos attacks-hulk':             'DoS attacks-Hulk',
        'dos attacks-slowhttptest':     'DoS attacks-SlowHTTPTest',
        'dos attacks-slowloris':        'DoS attacks-Slowloris',
        'dos attacks-goldeneye':        'DoS attacks-GoldenEye',
        'brute force -web':             'Brute Force -Web',
        'brute force -xss':             'Brute Force -XSS',
        'sql injection':                'SQL Injection',
        'ftp-bruteforce':               'FTP-BruteForce',
        'ssh-bruteforce':               'SSH-Bruteforce',
        'infilteration':                'Infilteration',
        'bot':                          'Bot',
    }
    mapping_expr = F.when(F.lit(False), F.lit(None))  # start expr chain
    for raw_lbl, canonical in label_mapping.items():
        mapping_expr = mapping_expr.when(
            F.lower(F.trim(F.col(LABEL_COL))) == raw_lbl.lower(),
            F.lit(canonical)
        )
    mapping_expr = mapping_expr.otherwise(F.col(LABEL_COL))
    df = df.withColumn(LABEL_COL, mapping_expr)

    # ── 7. Class balancing (optional undersampling of Benign) ─────────────────
    if not args.no_balance:
        print("[spark_pipeline] Applying class balancing …")
        benign_df  = df.filter(F.col(LABEL_COL) == 'Benign')
        attack_df  = df.filter(F.col(LABEL_COL) != 'Benign')
        n_attack   = attack_df.count()
        n_benign   = benign_df.count()
        target     = min(n_benign, n_attack * args.benign_ratio)
        fraction   = target / n_benign
        print(f"[spark_pipeline] Attack rows: {n_attack:,}  Benign rows: {n_benign:,}")
        print(f"[spark_pipeline] Downsampling Benign → {int(target):,} "
              f"(ratio 1:{args.benign_ratio})")
        benign_sampled = benign_df.sample(fraction=fraction, seed=42)
        df = benign_sampled.union(attack_df)
    else:
        print("[spark_pipeline] Skipping class balancing (--no_balance set).")

    df.cache()
    total = df.count()
    print(f"[spark_pipeline] Final dataset: {total:,} rows")
    print("[spark_pipeline] Label distribution:")
    df.groupBy(LABEL_COL).count().orderBy("count", ascending=False).show(25, truncate=False)

    # ── 8. Write Parquet ──────────────────────────────────────────────────────
    os.makedirs(CICIDS2018_PARQUET_DIR, exist_ok=True)
    out_path = CICIDS2018_PARQUET_DIR.replace("\\", "/")
    print(f"[spark_pipeline] Writing Parquet to: {out_path}")
    (df.repartition(args.partitions)
       .write
       .mode("overwrite")
       .parquet(out_path))
    print("[spark_pipeline] ✅ Parquet written successfully.")
    spark.stop()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="PySpark CIC-IDS-2018 preprocessing pipeline")
    p.add_argument("--no_balance",    action="store_true",
                   help="Skip class balancing (use full imbalanced data)")
    p.add_argument("--benign_ratio",  type=int, default=3,
                   help="Benign : Attack ratio after balancing (default 3)")
    p.add_argument("--partitions",    type=int, default=50,
                   help="Number of output Parquet partitions")
    args = p.parse_args()
    run_pipeline(args)
