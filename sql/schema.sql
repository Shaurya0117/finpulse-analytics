-- FinPulse Analytics Star Schema DDL (SQLite)
PRAGMA foreign_keys = ON;

DROP VIEW IF EXISTS vw_transactions_enriched;
DROP TABLE IF EXISTS fact_chargebacks;
DROP TABLE IF EXISTS fact_transactions;
DROP TABLE IF EXISTS dim_date;
DROP TABLE IF EXISTS dim_devices;
DROP TABLE IF EXISTS dim_merchants;
DROP TABLE IF EXISTS dim_users;
DROP TABLE IF EXISTS dim_fx_rates;
DROP TABLE IF EXISTS dim_take_rates;
DROP TABLE IF EXISTS quarantine_records;
DROP TABLE IF EXISTS etl_audit_log;

CREATE TABLE dim_users (
    user_id TEXT PRIMARY KEY,
    signup_date TEXT NOT NULL,
    signup_cohort_month TEXT NOT NULL,
    acquisition_channel TEXT NOT NULL,
    kyc_tier TEXT NOT NULL,
    city_tier TEXT NOT NULL,
    income_bracket TEXT NOT NULL,
    age INTEGER NOT NULL CHECK (age BETWEEN 18 AND 100),
    credit_score INTEGER NOT NULL CHECK (credit_score BETWEEN 300 AND 900),
    is_valid_email INTEGER NOT NULL CHECK (is_valid_email IN (0, 1))
);

CREATE TABLE dim_merchants (
    merchant_id TEXT PRIMARY KEY,
    merchant_name TEXT NOT NULL,
    mcc_category TEXT NOT NULL,
    country_code TEXT NOT NULL,
    settlement_sla_days INTEGER NOT NULL CHECK (settlement_sla_days >= 1),
    baseline_risk_index REAL NOT NULL,
    onboard_date TEXT NOT NULL
);

CREATE TABLE dim_devices (
    device_id TEXT PRIMARY KEY,
    os_name TEXT NOT NULL,
    app_version TEXT NOT NULL,
    ip_subnet TEXT NOT NULL,
    is_vpn INTEGER NOT NULL CHECK (is_vpn IN (0, 1)),
    is_emulator INTEGER NOT NULL CHECK (is_emulator IN (0, 1)),
    asn_risk_score REAL NOT NULL CHECK (asn_risk_score BETWEEN 0.0 AND 1.0)
);

CREATE TABLE dim_fx_rates (
    currency TEXT PRIMARY KEY,
    fx_to_inr REAL NOT NULL CHECK (fx_to_inr > 0)
);

CREATE TABLE dim_take_rates (
    payment_method TEXT PRIMARY KEY,
    take_rate REAL NOT NULL CHECK (take_rate >= 0)
);

CREATE TABLE dim_date (
    date_key TEXT PRIMARY KEY,
    year INTEGER NOT NULL,
    month INTEGER NOT NULL,
    year_month TEXT NOT NULL,
    day_of_week INTEGER NOT NULL,
    day_name TEXT NOT NULL,
    is_weekend INTEGER NOT NULL CHECK (is_weekend IN (0, 1)),
    quarter TEXT NOT NULL
);

CREATE TABLE fact_transactions (
    txn_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    merchant_id TEXT NOT NULL,
    device_id TEXT NOT NULL,
    txn_date TEXT NOT NULL,
    txn_timestamp TEXT NOT NULL,
    txn_hour INTEGER NOT NULL CHECK (txn_hour BETWEEN 0 AND 23),
    payment_method TEXT NOT NULL,
    gateway TEXT NOT NULL,
    auth_method TEXT NOT NULL,
    currency TEXT NOT NULL,
    amount_original REAL NOT NULL CHECK (amount_original > 0),
    amount_inr REAL NOT NULL CHECK (amount_inr > 0),
    gross_revenue_inr REAL NOT NULL CHECK (gross_revenue_inr >= 0),
    status TEXT NOT NULL,
    is_success INTEGER NOT NULL CHECK (is_success IN (0, 1)),
    latency_ms INTEGER NOT NULL CHECK (latency_ms >= 0),
    FOREIGN KEY (user_id) REFERENCES dim_users(user_id),
    FOREIGN KEY (merchant_id) REFERENCES dim_merchants(merchant_id),
    FOREIGN KEY (device_id) REFERENCES dim_devices(device_id),
    FOREIGN KEY (txn_date) REFERENCES dim_date(date_key),
    FOREIGN KEY (currency) REFERENCES dim_fx_rates(currency),
    FOREIGN KEY (payment_method) REFERENCES dim_take_rates(payment_method)
);

CREATE TABLE fact_chargebacks (
    dispute_id TEXT PRIMARY KEY,
    txn_id TEXT NOT NULL UNIQUE,
    filed_date TEXT NOT NULL,
    dispute_type TEXT NOT NULL,
    reason_code TEXT NOT NULL,
    dispute_status TEXT NOT NULL,
    is_confirmed_fraud INTEGER NOT NULL CHECK (is_confirmed_fraud IN (0, 1)),
    recovery_amount_inr REAL NOT NULL CHECK (recovery_amount_inr >= 0),
    admin_fee_inr REAL NOT NULL CHECK (admin_fee_inr >= 0),
    FOREIGN KEY (txn_id) REFERENCES fact_transactions(txn_id)
);

CREATE TABLE quarantine_records (
    quarantine_id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_table TEXT NOT NULL,
    raw_record_id TEXT,
    quarantine_reason TEXT NOT NULL,
    raw_payload TEXT NOT NULL
);

CREATE TABLE etl_audit_log (
    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
    stage TEXT NOT NULL,
    table_name TEXT NOT NULL,
    raw_rows INTEGER NOT NULL,
    clean_rows INTEGER NOT NULL,
    duplicates_removed INTEGER NOT NULL,
    nulls_imputed INTEGER NOT NULL,
    quarantined_rows INTEGER NOT NULL,
    executed_at TEXT NOT NULL
);

-- Analytical Indexes for Sub-Second Aggregations & Window Queries
CREATE INDEX idx_txn_user_ts ON fact_transactions(user_id, txn_timestamp);
CREATE INDEX idx_txn_device ON fact_transactions(device_id);
CREATE INDEX idx_txn_merchant ON fact_transactions(merchant_id);
CREATE INDEX idx_txn_date_status ON fact_transactions(txn_date, status);
CREATE INDEX idx_txn_gateway_method ON fact_transactions(gateway, payment_method, status);
CREATE INDEX idx_cb_txn ON fact_chargebacks(txn_id, is_confirmed_fraud);

-- Denormalized Analytical View for BI & Python Consumers
CREATE VIEW vw_transactions_enriched AS
SELECT
    t.txn_id,
    t.user_id,
    t.merchant_id,
    t.device_id,
    t.txn_date,
    t.txn_timestamp,
    t.txn_hour,
    d.year_month,
    d.day_name,
    d.is_weekend,
    t.payment_method,
    t.gateway,
    t.auth_method,
    t.currency,
    t.amount_original,
    t.amount_inr,
    t.gross_revenue_inr,
    t.status,
    t.is_success,
    t.latency_ms,
    u.signup_date,
    u.signup_cohort_month,
    u.acquisition_channel,
    u.kyc_tier,
    u.city_tier,
    u.income_bracket,
    u.credit_score,
    CAST(julianday(t.txn_date) - julianday(u.signup_date) AS INTEGER) AS account_age_days,
    m.merchant_name,
    m.mcc_category,
    m.country_code AS merchant_country,
    m.settlement_sla_days,
    m.baseline_risk_index,
    dev.os_name,
    dev.is_vpn,
    dev.is_emulator,
    dev.asn_risk_score,
    CASE WHEN cb.dispute_id IS NOT NULL THEN 1 ELSE 0 END AS has_dispute,
    COALESCE(cb.is_confirmed_fraud, 0) AS is_confirmed_fraud,
    cb.dispute_type,
    cb.reason_code AS dispute_reason,
    cb.dispute_status,
    COALESCE(cb.recovery_amount_inr, 0.0) AS recovery_amount_inr,
    COALESCE(cb.admin_fee_inr, 0.0) AS admin_fee_inr,
    CASE
        WHEN COALESCE(cb.is_confirmed_fraud, 0) = 1
        THEN MAX(0.0, t.amount_inr - COALESCE(cb.recovery_amount_inr, 0.0)) + COALESCE(cb.admin_fee_inr, 0.0)
        ELSE 0.0
    END AS net_fraud_loss_inr
FROM fact_transactions t
INNER JOIN dim_users u ON t.user_id = u.user_id
INNER JOIN dim_merchants m ON t.merchant_id = m.merchant_id
INNER JOIN dim_devices dev ON t.device_id = dev.device_id
INNER JOIN dim_date d ON t.txn_date = d.date_key
LEFT JOIN fact_chargebacks cb ON t.txn_id = cb.txn_id;
