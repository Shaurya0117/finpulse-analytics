-- FinPulse Advanced SQL Analytics Suite (SQLite)
-- Each query block is tagged with `-- @query: <query_name>` for modular Python execution.

-- @query: monthly_executive_kpis
WITH monthly_base AS (
    SELECT
        year_month,
        COUNT(*) AS total_attempts,
        SUM(is_success) AS settled_txns,
        ROUND(100.0 * SUM(is_success) / COUNT(*), 2) AS auth_conversion_pct,
        ROUND(SUM(CASE WHEN is_success = 1 THEN amount_inr ELSE 0.0 END), 2) AS gmv_inr,
        ROUND(SUM(gross_revenue_inr), 2) AS gross_revenue_inr,
        SUM(is_confirmed_fraud) AS confirmed_fraud_txns,
        ROUND(SUM(CASE WHEN is_confirmed_fraud = 1 THEN amount_inr ELSE 0.0 END), 2) AS gross_fraud_gmv_inr,
        ROUND(SUM(net_fraud_loss_inr), 2) AS net_fraud_loss_inr
    FROM vw_transactions_enriched
    GROUP BY year_month
)
SELECT
    year_month,
    total_attempts,
    settled_txns,
    auth_conversion_pct,
    gmv_inr,
    gross_revenue_inr,
    confirmed_fraud_txns,
    gross_fraud_gmv_inr,
    net_fraud_loss_inr,
    ROUND(10000.0 * gross_fraud_gmv_inr / NULLIF(gmv_inr, 0), 2) AS fraud_rate_bps,
    ROUND(
        100.0 * (gmv_inr - LAG(gmv_inr) OVER (ORDER BY year_month))
        / NULLIF(LAG(gmv_inr) OVER (ORDER BY year_month), 0),
        2
    ) AS mom_gmv_growth_pct,
    ROUND(SUM(gmv_inr) OVER (ORDER BY year_month ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), 2) AS cumulative_gmv_inr
FROM monthly_base
ORDER BY year_month;

-- @query: cohort_retention_matrix
WITH user_cohort_sizes AS (
    SELECT
        signup_cohort_month,
        COUNT(DISTINCT user_id) AS cohort_users
    FROM dim_users
    GROUP BY signup_cohort_month
),
user_monthly_activity AS (
    SELECT DISTINCT
        u.user_id,
        u.signup_cohort_month,
        t.year_month AS activity_month,
        ((CAST(substr(t.year_month, 1, 4) AS INTEGER) - CAST(substr(u.signup_cohort_month, 1, 4) AS INTEGER)) * 12)
        + (CAST(substr(t.year_month, 6, 2) AS INTEGER) - CAST(substr(u.signup_cohort_month, 6, 2) AS INTEGER)) AS month_offset,
        t.amount_inr
    FROM vw_transactions_enriched t
    INNER JOIN dim_users u ON t.user_id = u.user_id
    WHERE t.is_success = 1
),
cohort_agg AS (
    SELECT
        signup_cohort_month,
        month_offset,
        COUNT(DISTINCT user_id) AS retained_users,
        ROUND(SUM(amount_inr), 2) AS cohort_gmv_inr
    FROM user_monthly_activity
    WHERE month_offset >= 0
    GROUP BY signup_cohort_month, month_offset
)
SELECT
    c.signup_cohort_month,
    s.cohort_users,
    c.month_offset,
    c.retained_users,
    ROUND(100.0 * c.retained_users / NULLIF(s.cohort_users, 0), 2) AS retention_pct,
    c.cohort_gmv_inr
FROM cohort_agg c
INNER JOIN user_cohort_sizes s
    ON c.signup_cohort_month = s.signup_cohort_month
ORDER BY c.signup_cohort_month, c.month_offset;

-- @query: velocity_fraud_bursts
WITH txn_gaps AS (
    SELECT
        txn_id,
        user_id,
        txn_timestamp,
        amount_inr,
        is_success,
        is_confirmed_fraud,
        CAST(
            (julianday(txn_timestamp) - julianday(LAG(txn_timestamp) OVER (PARTITION BY user_id ORDER BY txn_timestamp))) * 86400
            AS INTEGER
        ) AS seconds_since_prev_txn
    FROM vw_transactions_enriched
)
SELECT
    CASE
        WHEN seconds_since_prev_txn IS NULL THEN 'First Transaction'
        WHEN seconds_since_prev_txn <= 120 THEN 'Burst (<=2 min)'
        WHEN seconds_since_prev_txn <= 900 THEN 'Rapid (2-15 min)'
        WHEN seconds_since_prev_txn <= 86400 THEN 'Same Day (15m-24h)'
        ELSE 'Normal (>24h)'
    END AS velocity_bucket,
    COUNT(*) AS total_txns,
    SUM(is_success) AS settled_txns,
    SUM(is_confirmed_fraud) AS confirmed_fraud_txns,
    ROUND(100.0 * SUM(is_confirmed_fraud) / NULLIF(SUM(is_success), 0), 2) AS settled_fraud_rate_pct,
    ROUND(AVG(amount_inr), 2) AS avg_ticket_inr
FROM txn_gaps
GROUP BY velocity_bucket
ORDER BY settled_fraud_rate_pct DESC;

-- @query: device_ring_clusters
WITH device_stats AS (
    SELECT
        t.device_id,
        d.os_name,
        d.is_vpn,
        d.is_emulator,
        d.asn_risk_score,
        COUNT(DISTINCT t.user_id) AS linked_users,
        COUNT(*) AS total_txns,
        SUM(t.is_success) AS settled_txns,
        SUM(t.is_confirmed_fraud) AS confirmed_fraud_txns,
        ROUND(SUM(CASE WHEN t.is_success = 1 THEN t.amount_inr ELSE 0.0 END), 2) AS settled_gmv_inr,
        ROUND(SUM(t.net_fraud_loss_inr), 2) AS net_fraud_loss_inr
    FROM vw_transactions_enriched t
    INNER JOIN dim_devices d ON t.device_id = d.device_id
    GROUP BY t.device_id, d.os_name, d.is_vpn, d.is_emulator, d.asn_risk_score
)
SELECT
    device_id,
    os_name,
    is_vpn,
    is_emulator,
    ROUND(asn_risk_score, 3) AS asn_risk_score,
    linked_users,
    total_txns,
    settled_txns,
    confirmed_fraud_txns,
    ROUND(100.0 * confirmed_fraud_txns / NULLIF(settled_txns, 0), 2) AS fraud_rate_pct,
    settled_gmv_inr,
    net_fraud_loss_inr,
    DENSE_RANK() OVER (ORDER BY net_fraud_loss_inr DESC, linked_users DESC) AS ring_severity_rank
FROM device_stats
WHERE linked_users >= 3
ORDER BY ring_severity_rank
LIMIT 35;

-- @query: rfm_user_segmentation
WITH max_dt AS (
    SELECT MAX(txn_date) AS ref_date FROM fact_transactions
),
user_rfm_raw AS (
    SELECT
        u.user_id,
        u.acquisition_channel,
        u.kyc_tier,
        CAST(julianday((SELECT ref_date FROM max_dt)) - julianday(MAX(t.txn_date)) AS INTEGER) AS recency_days,
        COUNT(*) AS frequency,
        ROUND(SUM(t.amount_inr), 2) AS monetary_inr,
        ROUND(SUM(t.gross_revenue_inr), 2) AS gross_revenue_inr,
        SUM(t.is_confirmed_fraud) AS fraud_incidents
    FROM vw_transactions_enriched t
    INNER JOIN dim_users u ON t.user_id = u.user_id
    WHERE t.is_success = 1
    GROUP BY u.user_id, u.acquisition_channel, u.kyc_tier
),
rfm_scored AS (
    SELECT
        *,
        NTILE(5) OVER (ORDER BY recency_days DESC) AS r_score,
        NTILE(5) OVER (ORDER BY frequency ASC) AS f_score,
        NTILE(5) OVER (ORDER BY monetary_inr ASC) AS m_score
    FROM user_rfm_raw
),
rfm_segmented AS (
    SELECT
        *,
        (r_score + f_score + m_score) AS rfm_total_score,
        CASE
            WHEN r_score >= 4 AND f_score >= 4 AND m_score >= 4 THEN 'Champions'
            WHEN r_score >= 3 AND f_score >= 3 THEN 'Loyal Customers'
            WHEN r_score <= 2 AND (f_score >= 3 OR m_score >= 4) THEN 'At-Risk High Value'
            WHEN r_score >= 4 AND f_score <= 2 THEN 'Recent / Promising'
            ELSE 'Hibernating / Low Engagement'
        END AS rfm_segment
    FROM rfm_scored
)
SELECT
    rfm_segment,
    COUNT(*) AS user_count,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS user_share_pct,
    ROUND(AVG(recency_days), 1) AS avg_recency_days,
    ROUND(AVG(frequency), 2) AS avg_frequency,
    ROUND(AVG(monetary_inr), 2) AS avg_monetary_inr,
    ROUND(SUM(monetary_inr), 2) AS total_segment_gmv_inr,
    ROUND(100.0 * SUM(monetary_inr) / SUM(SUM(monetary_inr)) OVER (), 2) AS gmv_share_pct,
    ROUND(SUM(gross_revenue_inr), 2) AS total_revenue_inr
FROM rfm_segmented
GROUP BY rfm_segment
ORDER BY total_segment_gmv_inr DESC;

-- @query: gateway_sla_and_funnel
WITH ranked_lat AS (
    SELECT
        gateway,
        payment_method,
        status,
        latency_ms,
        ROW_NUMBER() OVER (PARTITION BY gateway, payment_method ORDER BY latency_ms) AS rn,
        COUNT(*) OVER (PARTITION BY gateway, payment_method) AS total_cnt
    FROM fact_transactions
)
SELECT
    gateway,
    payment_method,
    COUNT(*) AS total_attempts,
    SUM(CASE WHEN status = 'SUCCESS' THEN 1 ELSE 0 END) AS success_cnt,
    ROUND(100.0 * SUM(CASE WHEN status = 'SUCCESS' THEN 1 ELSE 0 END) / COUNT(*), 2) AS success_rate_pct,
    ROUND(100.0 * SUM(CASE WHEN status = 'TIMEOUT' THEN 1 ELSE 0 END) / COUNT(*), 2) AS timeout_rate_pct,
    ROUND(100.0 * SUM(CASE WHEN status = 'FAILED_AUTH' THEN 1 ELSE 0 END) / COUNT(*), 2) AS auth_fail_rate_pct,
    ROUND(100.0 * SUM(CASE WHEN status = 'DECLINED_RISK' THEN 1 ELSE 0 END) / COUNT(*), 2) AS risk_decline_pct,
    ROUND(AVG(latency_ms), 1) AS avg_latency_ms,
    MAX(CASE WHEN rn <= CAST(0.95 * total_cnt AS INTEGER) THEN latency_ms END) AS p95_latency_ms
FROM ranked_lat
GROUP BY gateway, payment_method
ORDER BY total_attempts DESC;

-- @query: merchant_risk_scorecard
SELECT
    mcc_category,
    COUNT(DISTINCT merchant_id) AS active_merchants,
    SUM(is_success) AS settled_txns,
    ROUND(SUM(CASE WHEN is_success = 1 THEN amount_inr ELSE 0.0 END), 2) AS settled_gmv_inr,
    SUM(has_dispute) AS total_disputes,
    SUM(is_confirmed_fraud) AS confirmed_fraud_txns,
    ROUND(10000.0 * SUM(CASE WHEN is_confirmed_fraud = 1 THEN amount_inr ELSE 0.0 END)
        / NULLIF(SUM(CASE WHEN is_success = 1 THEN amount_inr ELSE 0.0 END), 0), 2) AS fraud_rate_bps,
    ROUND(SUM(recovery_amount_inr), 2) AS total_recovered_inr,
    ROUND(SUM(net_fraud_loss_inr), 2) AS net_fraud_loss_inr,
    RANK() OVER (ORDER BY SUM(net_fraud_loss_inr) DESC) AS loss_rank
FROM vw_transactions_enriched
GROUP BY mcc_category
ORDER BY net_fraud_loss_inr DESC;

-- @query: channel_unit_economics
WITH user_metrics AS (
    SELECT
        u.user_id,
        u.acquisition_channel,
        u.kyc_tier,
        SUM(COALESCE(t.is_success, 0)) AS settled_txns,
        SUM(CASE WHEN t.is_success = 1 THEN t.amount_inr ELSE 0.0 END) AS user_gmv_inr,
        SUM(COALESCE(t.gross_revenue_inr, 0.0)) AS user_revenue_inr,
        SUM(COALESCE(t.net_fraud_loss_inr, 0.0)) AS user_fraud_loss_inr
    FROM dim_users u
    LEFT JOIN vw_transactions_enriched t ON u.user_id = t.user_id
    GROUP BY u.user_id, u.acquisition_channel, u.kyc_tier
)
SELECT
    acquisition_channel,
    kyc_tier,
    COUNT(*) AS total_users,
    SUM(CASE WHEN settled_txns > 0 THEN 1 ELSE 0 END) AS transacting_users,
    ROUND(AVG(settled_txns), 2) AS avg_txns_per_user,
    ROUND(AVG(user_gmv_inr), 2) AS avg_gmv_per_user_inr,
    ROUND(AVG(user_revenue_inr), 2) AS arpu_gross_inr,
    ROUND(AVG(user_fraud_loss_inr), 2) AS fraud_loss_per_user_inr,
    ROUND(AVG(user_revenue_inr - user_fraud_loss_inr), 2) AS net_contribution_per_user_inr
FROM user_metrics
GROUP BY acquisition_channel, kyc_tier
ORDER BY net_contribution_per_user_inr DESC;
