"""
03_spark_etl.py  —  Stage 3: PySpark ETL on CIC-IDS-2018 (reads HDFS → writes HDFS Parquet)

This is the CORE Big Data processing stage. It runs entirely inside Spark
so the computation is distributed across the YARN cluster.

Pipeline steps inside Spark:
  1.  Read raw CSVs from HDFS  (via SparkSession, all files in one go)
  2.  Normalise column names   (strip, lowercase, replace spaces with _)
  3.  Drop data-leakage cols   (Src IP, Dst IP, Timestamp, Flow ID)
  4.  Enforce schema           (cast all 77 feature cols to DoubleType)
  5.  Replace Infinity / NaN   (a well-known problem in this dataset)
  6.  Clip extreme outliers    (clip at 99.99th percentile per feature)
  7.  Normalise labels         (map raw string variants → canonical names)
  8.  Map label → integer ID   (0 = Benign, 1–14 = attack types)
  9.  Class balancing          (random undersample Benign to benign_ratio:1)
  10. Compute per-feature statistics (mean/std for later StandardScaler)
  11. Write cleaned Parquet    → HDFS /ids2018/parquet/
  12. Write stats JSON         → HDFS /ids2018/stats/feature_stats.json
  13. Write ORC → Hive         → /ids2018/processed/ (feeds Hive table)

Run with:
  spark-submit \\
      --master yarn \\
      --deploy-mode client \\
      --driver-memory 8g \\
      --executor-memory 6g \\
      --executor-cores 4 \\
      --num-executors 4 \\
      pipeline/03_spark_etl.py

  # Or local mode (single machine, pseudo-distributed):
  python pipeline/03_spark_etl.py --master local[*]
"""

import os
import sys
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ─── Argument parsing ─────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="CIC-IDS-2018 PySpark ETL Pipeline")
parser.add_argument("--master",        default="yarn",      help="Spark master URL")
parser.add_argument("--hdfs_host",     default="hdfs://localhost:9000",
                    help="HDFS NameNode URI")
parser.add_argument("--raw_dir",       default="/ids2018/raw",
                    help="HDFS path to raw CSV files")
parser.add_argument("--parquet_dir",   default="/ids2018/parquet",
                    help="HDFS output path for Parquet files")
parser.add_argument("--orc_dir",       default="/ids2018/processed",
                    help="HDFS output path for ORC (Hive table)")
parser.add_argument("--stats_dir",     default="/ids2018/stats",
                    help="HDFS output path for feature statistics JSON")
parser.add_argument("--benign_ratio",  type=int, default=3,
                    help="Benign:Attack ratio after undersampling (default 3)")
parser.add_argument("--no_balance",    action="store_true",
                    help="Skip class balancing")
parser.add_argument("--partitions",    type=int, default=100,
                    help="Number of output partitions")
args, _ = parser.parse_known_args()

HDFS = args.hdfs_host
RAW_PATH     = HDFS + args.raw_dir + "/*.csv"
PARQUET_PATH = HDFS + args.parquet_dir
ORC_PATH     = HDFS + args.orc_dir
STATS_PATH   = HDFS + args.stats_dir

# ─── Imports (after argparse so --help works before Spark starts) ─────────────
try:
    from pyspark.sql import SparkSession, Window
    from pyspark.sql import functions as F
    from pyspark.sql.types import DoubleType, IntegerType, StringType, StructType, StructField
    from pyspark.ml.stat import Summarizer
    from pyspark.ml.feature import VectorAssembler
except ImportError:
    print("ERROR: PySpark not installed. Run: pip install pyspark")
    sys.exit(1)

# ─── Feature + label definitions (mirrors src/config.py) ─────────────────────
FEATURE_COLS = [
    'dst_port', 'protocol', 'flow_duration', 'tot_fwd_pkts', 'tot_bwd_pkts',
    'totlen_fwd_pkts', 'totlen_bwd_pkts', 'fwd_pkt_len_max', 'fwd_pkt_len_min',
    'fwd_pkt_len_mean', 'fwd_pkt_len_std', 'bwd_pkt_len_max', 'bwd_pkt_len_min',
    'bwd_pkt_len_mean', 'bwd_pkt_len_std', 'flow_byts_s', 'flow_pkts_s',
    'flow_iat_mean', 'flow_iat_std', 'flow_iat_max', 'flow_iat_min',
    'fwd_iat_tot', 'fwd_iat_mean', 'fwd_iat_std', 'fwd_iat_max', 'fwd_iat_min',
    'bwd_iat_tot', 'bwd_iat_mean', 'bwd_iat_std', 'bwd_iat_max', 'bwd_iat_min',
    'fwd_psh_flags', 'bwd_psh_flags', 'fwd_urg_flags', 'bwd_urg_flags',
    'fwd_header_len', 'bwd_header_len', 'fwd_pkts_s', 'bwd_pkts_s',
    'pkt_len_min', 'pkt_len_max', 'pkt_len_mean', 'pkt_len_std', 'pkt_len_var',
    'fin_flag_cnt', 'syn_flag_cnt', 'rst_flag_cnt', 'psh_flag_cnt', 'ack_flag_cnt',
    'urg_flag_cnt', 'cwe_flag_count', 'ece_flag_cnt', 'down_up_ratio',
    'pkt_size_avg', 'fwd_seg_size_avg', 'bwd_seg_size_avg', 'fwd_byts_b_avg',
    'fwd_pkts_b_avg', 'fwd_blk_rate_avg', 'bwd_byts_b_avg', 'bwd_pkts_b_avg',
    'bwd_blk_rate_avg', 'subflow_fwd_pkts', 'subflow_fwd_byts', 'subflow_bwd_pkts',
    'subflow_bwd_byts', 'init_fwd_win_byts', 'init_bwd_win_byts', 'fwd_act_data_pkts',
    'fwd_seg_size_min', 'active_mean', 'active_std', 'active_max', 'active_min',
    'idle_mean', 'idle_std', 'idle_max', 'idle_min',
]

LEAKAGE_COLS = {'src_ip', 'dst_ip', 'src_port', 'timestamp', 'flow_id',
                'src ip', 'dst ip', 'src port', 'flow id'}

LABEL_MAP = {
    'benign':                    ('Benign',                    0),
    'dos attacks-hulk':          ('DoS attacks-Hulk',          1),
    'dos attacks-slowhttptest':  ('DoS attacks-SlowHTTPTest',  2),
    'dos attacks-slowloris':     ('DoS attacks-Slowloris',     3),
    'dos attacks-goldeneye':     ('DoS attacks-GoldenEye',     4),
    'ddos attacks-loic-http':    ('DDoS attacks-LOIC-HTTP',    5),
    'ddos attack-hoic':          ('DDOS attack-HOIC',          6),
    'ddos attack-loic-udp':      ('DDOS attack-LOIC-UDP',      7),
    'brute force -web':          ('Brute Force -Web',          8),
    'brute force -xss':          ('Brute Force -XSS',          9),
    'sql injection':             ('SQL Injection',             10),
    'ftp-bruteforce':            ('FTP-BruteForce',           11),
    'ssh-bruteforce':            ('SSH-Bruteforce',           12),
    'infilteration':             ('Infilteration',            13),
    'bot':                       ('Bot',                      14),
}


def clean_colname(name: str) -> str:
    return name.strip().lower().replace(' ', '_').replace('-', '_').replace('/', '_')


def log(msg: str):
    print(f"[ETL] {msg}", flush=True)


# ─── Main ETL Logic ───────────────────────────────────────────────────────────

def main():
    # ── 0. Spark Session ──────────────────────────────────────────────────────
    spark = (SparkSession.builder
             .appName("CIC-IDS-2018-ETL")
             .master(args.master)
             .config("spark.driver.memory",            "8g")
             .config("spark.executor.memory",           "6g")
             .config("spark.sql.shuffle.partitions",   str(args.partitions))
             .config("spark.driver.maxResultSize",      "4g")
             .config("spark.sql.adaptive.enabled",      "true")   # Spark 3.x AQE
             .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
             .config("hive.exec.dynamic.partition",     "true")
             .config("hive.exec.dynamic.partition.mode","nonstrict")
             .enableHiveSupport()
             .getOrCreate())

    spark.sparkContext.setLogLevel("WARN")
    log(f"Spark version: {spark.version}")
    log(f"Reading raw CSVs from: {RAW_PATH}")

    # ── 1. Read raw CSVs from HDFS ────────────────────────────────────────────
    raw = (spark.read
           .option("header", "true")
           .option("inferSchema", "false")   # everything string first
           .option("encoding", "latin1")
           .option("mode", "PERMISSIVE")     # don't fail on malformed rows
           .csv(RAW_PATH))

    log(f"Raw columns: {len(raw.columns)}  |  Partitions: {raw.rdd.getNumPartitions()}")
    raw_count = raw.count()
    log(f"Raw row count: {raw_count:,}")

    # ── 2. Normalise column names ──────────────────────────────────────────────
    df = raw
    for col in raw.columns:
        cleaned = clean_colname(col)
        if cleaned != col:
            df = df.withColumnRenamed(col, cleaned)
    log("Column names normalised.")

    # ── 3. Drop data-leakage columns ──────────────────────────────────────────
    cols_to_drop = [c for c in df.columns
                    if c in LEAKAGE_COLS or clean_colname(c) in LEAKAGE_COLS]
    df = df.drop(*cols_to_drop)
    log(f"Dropped {len(cols_to_drop)} leakage columns: {cols_to_drop}")

    # ── 4. Enforce Double type on feature columns ──────────────────────────────
    missing_feats = []
    for feat in FEATURE_COLS:
        if feat not in df.columns:
            missing_feats.append(feat)
            df = df.withColumn(feat, F.lit(0.0).cast(DoubleType()))
        else:
            df = df.withColumn(feat, F.col(feat).cast(DoubleType()))

    if missing_feats:
        log(f"WARNING: {len(missing_feats)} feature cols missing in CSV (filled with 0): "
            f"{missing_feats[:5]} …")
    log("Schema enforced (all features → DoubleType).")

    # ── 5. Replace Infinity / NaN / NULL → 0.0 ────────────────────────────────
    for feat in FEATURE_COLS:
        df = (df
              .withColumn(feat,
                F.when(F.col(feat).isNull(),   F.lit(0.0))
                 .when(F.isnan(F.col(feat)),   F.lit(0.0))
                 .when(F.col(feat) >= 1e15,    F.lit(1e15))   # cap +Inf
                 .when(F.col(feat) <= -1e15,   F.lit(-1e15))  # cap -Inf
                 .otherwise(F.col(feat))))
    log("Inf/NaN/NULL replaced.")

    # ── 6. Clip extreme outliers at the 99.99th percentile ────────────────────
    # We use approximate quantiles for scalability (no full sort needed)
    log("Computing 99.99th percentile clips …")
    CLIP_FEATURES = [
        'flow_byts_s', 'flow_pkts_s', 'fwd_pkts_s', 'bwd_pkts_s',
        'flow_duration', 'tot_fwd_pkts', 'tot_bwd_pkts',
        'totlen_fwd_pkts', 'totlen_bwd_pkts',
    ]
    sample = df.sample(fraction=min(1.0, 500_000 / raw_count), seed=42)
    for feat in CLIP_FEATURES:
        if feat in df.columns:
            quantile = sample.approxQuantile(feat, [0.9999], 0.01)[0]
            df = df.withColumn(feat,
                               F.least(F.col(feat), F.lit(float(quantile))))
    log("Outlier clipping complete.")

    # ── 7. Normalise labels ───────────────────────────────────────────────────
    label_col = 'label'
    if label_col not in df.columns:
        # Try to find it
        label_col = next((c for c in df.columns if 'label' in c), None)
        if label_col is None:
            raise ValueError("No label column found in data.")
        df = df.withColumnRenamed(label_col, 'label')
        label_col = 'label'

    # Build a CASE WHEN expression for label mapping
    canonical_expr = F.when(F.lit(False), F.lit(None).cast(StringType()))
    label_id_expr  = F.when(F.lit(False), F.lit(-1).cast(IntegerType()))

    for raw_lbl, (canonical, label_id) in LABEL_MAP.items():
        condition = F.lower(F.trim(F.col('label'))) == raw_lbl.lower()
        canonical_expr = canonical_expr.when(condition, F.lit(canonical))
        label_id_expr  = label_id_expr.when(condition, F.lit(label_id))

    canonical_expr = canonical_expr.otherwise(F.col('label'))
    label_id_expr  = label_id_expr.otherwise(F.lit(-1))

    df = (df
          .withColumn('label',    canonical_expr)
          .withColumn('label_id', label_id_expr))

    # Drop rows with unknown labels
    before_filter = df.count()
    df = df.filter(F.col('label_id') >= 0)
    dropped = before_filter - df.count()
    log(f"Label mapping done. Dropped {dropped:,} rows with unmapped labels.")

    # ── 8. Class distribution before balancing ────────────────────────────────
    log("Class distribution (before balancing):")
    df.groupBy('label', 'label_id').count().orderBy('label_id').show(20, truncate=False)

    # ── 9. Class balancing (random undersample Benign) ────────────────────────
    if not args.no_balance:
        log(f"Balancing classes (Benign : Attack = {args.benign_ratio} : 1) …")
        attack_df  = df.filter(F.col('label_id') > 0)
        benign_df  = df.filter(F.col('label_id') == 0)
        n_attack   = attack_df.count()
        n_benign   = benign_df.count()
        target     = min(n_benign, n_attack * args.benign_ratio)
        fraction   = float(target) / float(n_benign)
        log(f"  Attacks: {n_attack:,}  Benign: {n_benign:,}  "
            f"→ Sampling {int(target):,} benign ({fraction:.4f})")
        benign_sampled = benign_df.sample(withReplacement=False,
                                          fraction=fraction, seed=42)
        df = benign_sampled.union(attack_df)
        log(f"Balanced dataset size: {df.count():,}")
    else:
        log("Class balancing skipped (--no_balance).")

    # ── 10. Compute feature statistics (for downstream StandardScaler) ─────────
    log("Computing feature statistics (mean, std, min, max) …")
    agg_exprs = []
    for feat in FEATURE_COLS:
        agg_exprs += [
            F.mean(feat).alias(f"{feat}_mean"),
            F.stddev(feat).alias(f"{feat}_std"),
            F.min(feat).alias(f"{feat}_min"),
            F.max(feat).alias(f"{feat}_max"),
        ]
    stats_row = df.agg(*agg_exprs).first()
    feature_stats = {}
    for feat in FEATURE_COLS:
        feature_stats[feat] = {
            "mean": stats_row[f"{feat}_mean"],
            "std":  stats_row[f"{feat}_std"]  or 1.0,
            "min":  stats_row[f"{feat}_min"],
            "max":  stats_row[f"{feat}_max"],
        }
    log("Feature statistics computed.")

    # Save stats JSON to HDFS via PySpark (write a single-partition df)
    stats_json_str = json.dumps(feature_stats, indent=2, default=float)
    stats_df = spark.createDataFrame([(stats_json_str,)], ["stats_json"])
    (stats_df.coalesce(1)
             .write.mode("overwrite")
             .text(STATS_PATH))
    log(f"Feature statistics written to HDFS: {STATS_PATH}")

    # ── 11. Cache before multi-write ─────────────────────────────────────────
    df.cache()
    total_final = df.count()
    log(f"Final cleaned dataset: {total_final:,} rows")

    # Final class distribution
    log("Class distribution (after balancing):")
    df.groupBy('label', 'label_id').count().orderBy('label_id').show(20, truncate=False)

    # ── 12. Write Parquet to HDFS ─────────────────────────────────────────────
    log(f"Writing Parquet to HDFS: {PARQUET_PATH}")
    (df.select(FEATURE_COLS + ['label', 'label_id'])
       .repartition(args.partitions)
       .write
       .mode("overwrite")
       .partitionBy("label_id")          # partition by class for efficient reads
       .parquet(PARQUET_PATH))
    log("✓ Parquet written to HDFS.")

    # ── 13. Write ORC → Hive table ────────────────────────────────────────────
    log(f"Writing ORC to Hive table location: {ORC_PATH}")
    (df.select(FEATURE_COLS + ['label', 'label_id'])
       .repartition(args.partitions)
       .write
       .mode("overwrite")
       .format("orc")
       .option("compression", "snappy")
       .save(ORC_PATH))
    log("✓ ORC written — Hive table ids2018.processed_flows_orc is ready.")

    # ── 14. Print final pipeline summary ──────────────────────────────────────
    log("")
    log("╔══════════════════════════════════════════════════════════╗")
    log("║  Stage 3 Complete: PySpark ETL pipeline done             ║")
    log(f"║  Raw rows:      {raw_count:>12,}                         ║")
    log(f"║  Cleaned rows:  {total_final:>12,}                         ║")
    log(f"║  Parquet path:  {PARQUET_PATH}")
    log(f"║  Hive ORC path: {ORC_PATH}")
    log("║  Next step: python pipeline/04_train_model.py            ║")
    log("╚══════════════════════════════════════════════════════════╝")

    spark.stop()


if __name__ == "__main__":
    main()
