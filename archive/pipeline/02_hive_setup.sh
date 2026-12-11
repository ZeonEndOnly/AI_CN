#!/usr/bin/env bash
# =============================================================================
# 02_hive_setup.sh  —  Stage 2: Create Hive tables and run EDA
#
# What this does:
#   1. Runs hive_schema.hql to create the external + ORC tables
#   2. Prints the EDA output (class distribution, null counts, etc.)
#
# Usage:
#   ./pipeline/02_hive_setup.sh
# =============================================================================

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

log() { echo "[HIVE $(date '+%H:%M:%S')] $*"; }

log "Running Hive schema setup …"
hive -f "$SCRIPT_DIR/hive_schema.hql" 2>&1 | tee /tmp/hive_setup.log

log ""
log "╔══════════════════════════════════════════════════════╗"
log "║  Stage 2 Complete: Hive tables created               ║"
log "║  Database: ids2018                                    ║"
log "║  Tables: raw_flows (external), processed_flows_orc   ║"
log "║  Next step: python pipeline/03_spark_etl.py          ║"
log "╚══════════════════════════════════════════════════════╝"
