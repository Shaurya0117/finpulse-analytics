# FinPulse Digital Payments Executive Analytics Report

## 1. Platform Scale & Financial Overview
- **Total Payment Attempts Analyzed:** 120,116 (112,238 settled; **93.44%** auth conversion)
- **Settled Gross Merchandise Volume (GMV):** INR 440,543,326.78
- **Gross MDR Revenue:** INR 4,715,167.73
- **Confirmed Settled Fraud Cases:** 540 (**0.481%** of settled txns, **131.42 bps** of GMV)
- **Net Fraud Loss (Post-Recovery + Dispute Fees):** INR 4,515,560.35 (**38.37%** recovery rate)
- **Net Margin After Fraud Loss:** INR 199,607.38
- **Data Quality Quarantine Enforcement:** 480 malformed/orphan records isolated from warehouse tables.

## 2. Key Analytical Findings & Hypothesis Tests
- **H1_AUTH_FRAUD (Pearson Chi-Square Test of Independence):** `stat=363.184`, `p=2.083e-78` -> OTP: 1.26%, PIN: 0.54%, 3DS2: 0.21%, Biometric: 0.14%
- **H2_DEVICE_RISK_NET (Pearson Chi-Square Test of Independence):** `stat=6698.25`, `p=0.000e+00` -> VPN/Emulator fraud rate 7.41% vs Clean device 0.07% (109.1x relative risk)
- **H3_TICKET_SIZE (One-Sided Mann-Whitney U Test):** `stat=46285917.5`, `p=1.434e-102` -> Median fraud ticket INR 6,630 vs Legit INR 1,841 (3.60x)
- **H4_CHECKOUT_FRICTION_CHURN (Pearson Chi-Square Contingency Test):** `stat=68.691`, `p=1.152e-16` -> D30+ retention: 65.2% (>=2 W1 failures) vs 97.1% (0-1 W1 failures)
- **H5_CHANNEL_LTV (Kruskal-Wallis H-Test):** `stat=1646.538`, `p=0.000e+00` -> Partner-Bank: INR 1,309, Referral: INR 974, Organic: INR 737, Paid-Search: INR 628, UPI-Promo: INR 376
- **Velocity Burst Detection (SQL Window `LAG`):** Transactions occurring within `<= 2 min` of a user's previous payment carry a **76.45%** confirmed fraud rate vs. **0.32%** for normal cadence (`>24h`).
- **Multi-Account Device Rings:** Identified **9** high-severity shared device clusters linking 3+ distinct accounts.
- **Operational SLA Incident Detection:** Rolling 21-day Z-score flagged **5** gateway latency/timeout anomaly days and **16** festival GMV surge days.

## 3. Out-of-Time Fraud Risk Modeling & Financial ROI
- **Temporal Split:** Train `84,178` settled txns | Out-of-Time Test `28,060` txns (`2026-08-29` to `2026-10-31`)
- **Rule-Based Heuristic:** ROC-AUC `0.968`, PR-AUC `0.5271`, Precision@Top5% `8.38%`, Recall@Top5% `90.58%`
- **Logistic Regression:** ROC-AUC `0.9672`, PR-AUC `0.4745`, Precision@Top5% `8.84%`, Recall@Top5% `89.86%`
- **HistGradientBoosting:** ROC-AUC `0.9629`, PR-AUC `0.4655`, Precision@Top5% `8.84%`, Recall@Top5% `89.86%`
- **Optimal Alert Cutoff (`t=0.25`):** Captures **88.41%** of settled fraud at **46.74%** precision (alerting **0.93%** of traffic), generating **INR 1,365,002.16** net savings in the test window after manual review and false-decline friction costs.

## 4. Data Quality Audit Summary
| Table | Raw Rows | Clean Rows | Duplicates Removed | Imputed | Quarantined |
|---|---:|---:|---:|---:|---:|
| `dim_users` | 6,578 | 6,500 | 78 | 420 | 0 |
| `dim_merchants` | 450 | 450 | 0 | 9 | 0 |
| `dim_devices` | 9,200 | 9,200 | 0 | 0 | 0 |
| `fact_transactions` | 122,037 | 120,116 | 1,441 | 0 | 480 |
| `fact_chargebacks` | 819 | 819 | 0 | 0 | 0 |
