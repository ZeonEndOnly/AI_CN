-- =============================================================================
-- hive_schema.hql  —  Stage 2: Create Hive External Table over HDFS raw data
--
-- What this does:
--   1. Creates a database for the project
--   2. Creates an EXTERNAL table pointing at the HDFS raw CSV location
--      (External = Hive manages metadata only; raw files stay in HDFS)
--   3. Creates an optimised ORC internal table for fast querying
--   4. Runs basic EDA queries to understand the data
--
-- Run with:
--   hive -f pipeline/hive_schema.hql
--   OR
--   beeline -u "jdbc:hive2://localhost:10000" -f pipeline/hive_schema.hql
-- =============================================================================


-- ─── 1. Database ─────────────────────────────────────────────────────────────
CREATE DATABASE IF NOT EXISTS ids2018
COMMENT 'CIC-IDS-2018 Network Intrusion Detection Dataset'
LOCATION '/ids2018/hive_db';

USE ids2018;


-- ─── 2. External Table (raw CSV files on HDFS) ───────────────────────────────
-- Hive reads directly from HDFS /ids2018/raw/*.csv
-- Column names match the CIC-IDS-2018 header (after cleaning)
-- ALL columns are STRING here — PySpark will cast + clean in Stage 3

DROP TABLE IF EXISTS raw_flows;

CREATE EXTERNAL TABLE raw_flows (
    dst_port              STRING,
    protocol              STRING,
    flow_duration         STRING,
    tot_fwd_pkts          STRING,
    tot_bwd_pkts          STRING,
    totlen_fwd_pkts       STRING,
    totlen_bwd_pkts       STRING,
    fwd_pkt_len_max       STRING,
    fwd_pkt_len_min       STRING,
    fwd_pkt_len_mean      STRING,
    fwd_pkt_len_std       STRING,
    bwd_pkt_len_max       STRING,
    bwd_pkt_len_min       STRING,
    bwd_pkt_len_mean      STRING,
    bwd_pkt_len_std       STRING,
    flow_byts_s           STRING,
    flow_pkts_s           STRING,
    flow_iat_mean         STRING,
    flow_iat_std          STRING,
    flow_iat_max          STRING,
    flow_iat_min          STRING,
    fwd_iat_tot           STRING,
    fwd_iat_mean          STRING,
    fwd_iat_std           STRING,
    fwd_iat_max           STRING,
    fwd_iat_min           STRING,
    bwd_iat_tot           STRING,
    bwd_iat_mean          STRING,
    bwd_iat_std           STRING,
    bwd_iat_max           STRING,
    bwd_iat_min           STRING,
    fwd_psh_flags         STRING,
    bwd_psh_flags         STRING,
    fwd_urg_flags         STRING,
    bwd_urg_flags         STRING,
    fwd_header_len        STRING,
    bwd_header_len        STRING,
    fwd_pkts_s            STRING,
    bwd_pkts_s            STRING,
    pkt_len_min           STRING,
    pkt_len_max           STRING,
    pkt_len_mean          STRING,
    pkt_len_std           STRING,
    pkt_len_var           STRING,
    fin_flag_cnt          STRING,
    syn_flag_cnt          STRING,
    rst_flag_cnt          STRING,
    psh_flag_cnt          STRING,
    ack_flag_cnt          STRING,
    urg_flag_cnt          STRING,
    cwe_flag_count        STRING,
    ece_flag_cnt          STRING,
    down_up_ratio         STRING,
    pkt_size_avg          STRING,
    fwd_seg_size_avg      STRING,
    bwd_seg_size_avg      STRING,
    fwd_byts_b_avg        STRING,
    fwd_pkts_b_avg        STRING,
    fwd_blk_rate_avg      STRING,
    bwd_byts_b_avg        STRING,
    bwd_pkts_b_avg        STRING,
    bwd_blk_rate_avg      STRING,
    subflow_fwd_pkts      STRING,
    subflow_fwd_byts      STRING,
    subflow_bwd_pkts      STRING,
    subflow_bwd_byts      STRING,
    init_fwd_win_byts     STRING,
    init_bwd_win_byts     STRING,
    fwd_act_data_pkts     STRING,
    fwd_seg_size_min      STRING,
    active_mean           STRING,
    active_std            STRING,
    active_max            STRING,
    active_min            STRING,
    idle_mean             STRING,
    idle_std              STRING,
    idle_max              STRING,
    idle_min              STRING,
    label                 STRING
)
COMMENT 'CIC-IDS-2018 raw network flows — external table over HDFS CSV files'
ROW FORMAT DELIMITED
    FIELDS TERMINATED BY ','
    LINES  TERMINATED BY '\n'
STORED AS TEXTFILE
LOCATION '/ids2018/raw'
TBLPROPERTIES (
    'skip.header.line.count' = '1',   -- skip CSV header row
    'serialization.null.format' = ''
);


-- ─── 3. EDA Queries (run to understand the data before processing) ────────────

-- 3a. Total row count
SELECT COUNT(*) AS total_flows FROM raw_flows;

-- 3b. Class distribution (the 5V of Veracity — highly imbalanced!)
SELECT
    label,
    COUNT(*)                              AS flow_count,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 4) AS pct
FROM raw_flows
GROUP BY label
ORDER BY flow_count DESC;

-- 3c. Check for NULLs in critical columns
SELECT
    SUM(CASE WHEN flow_duration IS NULL OR flow_duration = '' THEN 1 ELSE 0 END) AS null_flow_duration,
    SUM(CASE WHEN flow_byts_s   IS NULL OR flow_byts_s   = '' THEN 1 ELSE 0 END) AS null_flow_byts_s,
    SUM(CASE WHEN label         IS NULL OR label         = '' THEN 1 ELSE 0 END) AS null_label
FROM raw_flows;

-- 3d. Check for infinity values (a known issue in this dataset)
SELECT
    SUM(CASE WHEN flow_byts_s = 'Infinity' OR flow_byts_s = '-Infinity' THEN 1 ELSE 0 END)
        AS inf_flow_byts_s,
    SUM(CASE WHEN flow_pkts_s = 'Infinity' OR flow_pkts_s = '-Infinity' THEN 1 ELSE 0 END)
        AS inf_flow_pkts_s
FROM raw_flows;

-- 3e. Protocol distribution
SELECT
    protocol,
    COUNT(*) AS cnt
FROM raw_flows
GROUP BY protocol
ORDER BY cnt DESC;

-- 3f. Attack vs Benign ratio (The 5V of Veracity)
SELECT
    CASE WHEN LOWER(TRIM(label)) = 'benign' THEN 'Benign' ELSE 'Attack' END AS traffic_type,
    COUNT(*) AS cnt,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS percentage
FROM raw_flows
GROUP BY CASE WHEN LOWER(TRIM(label)) = 'benign' THEN 'Benign' ELSE 'Attack' END;


-- ─── 4. ORC Optimised Table (internal — for fast analytical queries) ─────────
-- PySpark will populate this after cleaning in Stage 3

DROP TABLE IF EXISTS processed_flows_orc;

CREATE TABLE processed_flows_orc (
    dst_port              DOUBLE,
    protocol              DOUBLE,
    flow_duration         DOUBLE,
    tot_fwd_pkts          DOUBLE,
    tot_bwd_pkts          DOUBLE,
    totlen_fwd_pkts       DOUBLE,
    totlen_bwd_pkts       DOUBLE,
    fwd_pkt_len_max       DOUBLE,
    fwd_pkt_len_min       DOUBLE,
    fwd_pkt_len_mean      DOUBLE,
    fwd_pkt_len_std       DOUBLE,
    bwd_pkt_len_max       DOUBLE,
    bwd_pkt_len_min       DOUBLE,
    bwd_pkt_len_mean      DOUBLE,
    bwd_pkt_len_std       DOUBLE,
    flow_byts_s           DOUBLE,
    flow_pkts_s           DOUBLE,
    flow_iat_mean         DOUBLE,
    flow_iat_std          DOUBLE,
    flow_iat_max          DOUBLE,
    flow_iat_min          DOUBLE,
    fwd_iat_tot           DOUBLE,
    fwd_iat_mean          DOUBLE,
    fwd_iat_std           DOUBLE,
    fwd_iat_max           DOUBLE,
    fwd_iat_min           DOUBLE,
    bwd_iat_tot           DOUBLE,
    bwd_iat_mean          DOUBLE,
    bwd_iat_std           DOUBLE,
    bwd_iat_max           DOUBLE,
    bwd_iat_min           DOUBLE,
    fwd_psh_flags         DOUBLE,
    bwd_psh_flags         DOUBLE,
    fwd_urg_flags         DOUBLE,
    bwd_urg_flags         DOUBLE,
    fwd_header_len        DOUBLE,
    bwd_header_len        DOUBLE,
    fwd_pkts_s            DOUBLE,
    bwd_pkts_s            DOUBLE,
    pkt_len_min           DOUBLE,
    pkt_len_max           DOUBLE,
    pkt_len_mean          DOUBLE,
    pkt_len_std           DOUBLE,
    pkt_len_var           DOUBLE,
    fin_flag_cnt          DOUBLE,
    syn_flag_cnt          DOUBLE,
    rst_flag_cnt          DOUBLE,
    psh_flag_cnt          DOUBLE,
    ack_flag_cnt          DOUBLE,
    urg_flag_cnt          DOUBLE,
    cwe_flag_count        DOUBLE,
    ece_flag_cnt          DOUBLE,
    down_up_ratio         DOUBLE,
    pkt_size_avg          DOUBLE,
    fwd_seg_size_avg      DOUBLE,
    bwd_seg_size_avg      DOUBLE,
    fwd_byts_b_avg        DOUBLE,
    fwd_pkts_b_avg        DOUBLE,
    fwd_blk_rate_avg      DOUBLE,
    bwd_byts_b_avg        DOUBLE,
    bwd_pkts_b_avg        DOUBLE,
    bwd_blk_rate_avg      DOUBLE,
    subflow_fwd_pkts      DOUBLE,
    subflow_fwd_byts      DOUBLE,
    subflow_bwd_pkts      DOUBLE,
    subflow_bwd_byts      DOUBLE,
    init_fwd_win_byts     DOUBLE,
    init_bwd_win_byts     DOUBLE,
    fwd_act_data_pkts     DOUBLE,
    fwd_seg_size_min      DOUBLE,
    active_mean           DOUBLE,
    active_std            DOUBLE,
    active_max            DOUBLE,
    active_min            DOUBLE,
    idle_mean             DOUBLE,
    idle_std              DOUBLE,
    idle_max              DOUBLE,
    idle_min              DOUBLE,
    label                 STRING,
    label_id              INT
)
COMMENT 'Cleaned, type-cast CIC-IDS-2018 flows in ORC columnar format'
STORED AS ORC
LOCATION '/ids2018/processed'
TBLPROPERTIES ('orc.compress' = 'SNAPPY');


-- ─── 5. Post-processing analytics (run after Stage 3 populates the ORC table) ─

-- 5a. Confirm row counts after cleaning
-- SELECT COUNT(*) AS cleaned_rows FROM processed_flows_orc;

-- 5b. Final class distribution after balancing
-- SELECT label, label_id, COUNT(*) AS cnt
-- FROM processed_flows_orc
-- GROUP BY label, label_id
-- ORDER BY label_id;

-- 5c. Feature statistics (mean, stddev, min, max per feature)
-- SELECT
--     AVG(flow_duration)  AS avg_flow_dur,
--     STDDEV(flow_duration) AS std_flow_dur,
--     AVG(flow_byts_s)    AS avg_bytes_s,
--     STDDEV(flow_byts_s) AS std_bytes_s
-- FROM processed_flows_orc;
