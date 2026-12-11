#!/usr/bin/env bash
# =============================================================================
# 01_ingest_hdfs.sh  —  Stage 1: Ingest raw CIC-IDS-2018 CSVs into HDFS
#
# What this does:
#   1. Creates the HDFS directory structure for the project
#   2. Uploads the raw CSV files to HDFS /ids2018/raw/
#   3. Verifies the upload and prints a summary
#
# Prerequisites:
#   - Hadoop is running (start-dfs.sh && start-yarn.sh)
#   - CIC-IDS-2018 CSVs are in LOCAL_CSV_DIR (download from AWS S3 or Kaggle)
#
# Download the dataset first:
#   aws s3 cp --no-sign-request \
#       s3://cse-cic-ids2018/Processed\ Traffic\ Data\ for\ ML\ Algorithms/ \
#       /path/to/local/raw_csv/ --recursive
#
# Usage:
#   chmod +x pipeline/01_ingest_hdfs.sh
#   ./pipeline/01_ingest_hdfs.sh
# =============================================================================

set -euo pipefail

# ── Config ────────────────────────────────────────────────────────────────────
LOCAL_CSV_DIR="${1:-/data/cic_ids_2018/raw_csv}"   # override with first arg if needed
HDFS_RAW_DIR="/ids2018/raw"
HDFS_BASE_DIR="/ids2018"
HDFS_PROCESSED_DIR="/ids2018/processed"
HDFS_PARQUET_DIR="/ids2018/parquet"

# ── Helper ────────────────────────────────────────────────────────────────────
log() { echo "[INGEST $(date '+%H:%M:%S')] $*"; }

# ── 1. Check Hadoop is alive ─────────────────────────────────────────────────
log "Checking HDFS connectivity …"
if ! hdfs dfs -ls / >/dev/null 2>&1; then
    echo "ERROR: HDFS is not reachable. Start Hadoop first:"
    echo "  start-dfs.sh && start-yarn.sh"
    exit 1
fi
log "HDFS OK."

# ── 2. Create HDFS directory tree ────────────────────────────────────────────
log "Creating HDFS directory structure …"
for dir in "$HDFS_BASE_DIR" "$HDFS_RAW_DIR" "$HDFS_PROCESSED_DIR" "$HDFS_PARQUET_DIR"; do
    hdfs dfs -mkdir -p "$dir"
    log "  Created: $dir"
done

# ── 3. Check local CSV files ─────────────────────────────────────────────────
if [ ! -d "$LOCAL_CSV_DIR" ]; then
    echo "ERROR: Local CSV directory not found: $LOCAL_CSV_DIR"
    echo "  Download the dataset and set LOCAL_CSV_DIR."
    exit 1
fi

CSV_COUNT=$(find "$LOCAL_CSV_DIR" -maxdepth 2 -name "*.csv" | wc -l)
if [ "$CSV_COUNT" -eq 0 ]; then
    echo "ERROR: No CSV files found in $LOCAL_CSV_DIR"
    exit 1
fi
log "Found $CSV_COUNT CSV file(s) in $LOCAL_CSV_DIR"

# ── 4. Upload CSV files to HDFS ───────────────────────────────────────────────
log "Uploading CSV files to HDFS $HDFS_RAW_DIR …"
log "(This may take 5–20 minutes for 21 GB. HDFS replicates across nodes.)"

find "$LOCAL_CSV_DIR" -maxdepth 2 -name "*.csv" | while read -r csv_file; do
    fname=$(basename "$csv_file")
    hdfs_target="$HDFS_RAW_DIR/$fname"

    # Skip if already uploaded (idempotent re-runs)
    if hdfs dfs -test -f "$hdfs_target" 2>/dev/null; then
        log "  SKIP (already exists): $fname"
        continue
    fi

    log "  Uploading: $fname …"
    hdfs dfs -put "$csv_file" "$hdfs_target"
    log "  ✓ Done: $fname"
done

# ── 5. Verify upload ─────────────────────────────────────────────────────────
log "Verifying HDFS upload …"
hdfs dfs -ls -h "$HDFS_RAW_DIR"

HDFS_SIZE=$(hdfs dfs -du -s -h "$HDFS_RAW_DIR" | awk '{print $1, $2}')
log "Total HDFS size of raw data: $HDFS_SIZE"

# ── 6. Set HDFS replication (optional — useful on single-node pseudo-cluster) ─
log "Setting replication factor to 1 (pseudo-distributed) …"
hdfs dfs -setrep -w 1 "$HDFS_RAW_DIR" >/dev/null 2>&1 || true

log ""
log "╔═══════════════════════════════════════════════════════╗"
log "║  Stage 1 Complete: CIC-IDS-2018 data is in HDFS      ║"
log "║  HDFS raw path: $HDFS_RAW_DIR"
log "║  Next step: ./pipeline/02_hive_setup.sh               ║"
log "╚═══════════════════════════════════════════════════════╝"
