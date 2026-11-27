# FinPulse Analytics: FinTech Digital Payments Risk, Fraud & Cohort Retention Engine

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Engineering%20%26%20EDA-150458)
![SQLite](https://img.shields.io/badge/SQL-Star%20Schema%20%26%20Window%20Functions-003B57)
![SciPy](https://img.shields.io/badge/SciPy-Hypothesis%20Testing-8CAAE6)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Out--of--Time%20Risk%20Scoring-F7931E)
![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20Command%20Center-FF4B4B)

An end-to-end **FinTech Digital Payments Analytics & Risk Intelligence Platform** modeling **120,000+ payment events** across **6,500 users**, **450 merchants**, **9,200 devices**, and post-settlement **chargeback/fraud investigations**.

Designed to mirror real-world payment processor analytics workflows: ingesting messy multi-source feeds (mixed date formats, idempotency retries, nested JSON telemetry, corrupt records), isolating anomalies into a **SQLite quarantine table**, loading a **normalized Star Schema warehouse**, running **advanced SQL window & CTE analytics**, validating business hypotheses with **SciPy statistical tests**, and optimizing **out-of-time ML fraud alert thresholds** for net INR savings.

---

## Architecture Overview

```mermaid
flowchart LR
    A["Messy Multi-Source Feeds<br/>(Users CSV, Merchants CSV, Devices JSON,<br/>122K Txns CSV, Chargebacks CSV)"] --> B["Python ETL & Quality Gate<br/>(Dedup, FX Normalize, JSON Flatten,<br/>Mixed Date Parser)"]
    B -->|Valid Records| C["SQLite Star Schema<br/>(dim_users, dim_merchants, dim_devices,<br/>dim_date, fact_transactions, fact_chargebacks)"]
    B -->|Corrupt / Orphan Rows| Q["quarantine_records<br/>+ etl_audit_log"]
    C --> D["Advanced SQL Suite<br/>(CTEs, LAG, NTILE, P95 SLA, Rings)"]
    C --> E["Pandas + SciPy EDA<br/>(Z-Score Anomalies & 5 Hypothesis Tests)"]
    C --> F["Temporal ML Risk Scoring<br/>(Zero-Leakage Features + ROI Cutoff)"]
    D & E & F --> G["Outputs<br/>(6x 300-DPI Charts, Styled Excel Workbook,<br/>Executive Markdown & Streamlit App)"]
```

---

## Headline Verified Metrics (12-Month Window: `2025-11` to `2026-10`)

| Metric | Verified Value |
|---|---:|
| **Raw -> Clean Transactions** | `122,037` raw -> `120,116` clean (`1,441` duplicates removed, `480` quarantined) |
| **Settled Transactions & Auth Conversion** | `112,238` settled (**93.44%** auth conversion) |
| **Settled Gross Merchandise Volume (GMV)** | **INR 440,543,326.78** (~INR 44.05 Cr) |
| **Gross MDR Revenue** | **INR 4,715,167.73** |
| **Confirmed Settled Fraud Cases** | `540` (`0.481%` of settled txns, **131.42 bps** of GMV) |
| **Chargeback Recovery & Net Fraud Loss** | **38.37%** recovery rate -> **INR 4,515,560.35** net loss (incl. dispute fees) |
| **Platform Net Margin After Fraud Loss** | **INR 199,607.38** |
| **Out-of-Time Fraud Model Performance** | ROC-AUC **0.963–0.968** \| Optimal Cutoff `t = 0.25` saves **INR 1,365,002.16** net in 2 months |

---

## Key Analytical Insights & Visualizations

### 1. GMV Scale & Fraud Rate Dynamics
Monthly settled GMV scales from **INR 3.9M** (`2025-11`) to **INR 57.1M** (`2026-10`) with a festive surge in October 2026, while gross fraud stays bounded between **68–190 bps** across cohorts.

![Monthly GMV and Fraud Rate Trend](outputs/figures/01_gmv_and_fraud_trend.png)

### 2. Cohort Retention Decay & Acquisition Channel Quality
SQL cohort matrix (`M0–M11`) and channel decay curves reveal stark divergence in user quality:
- **Partner-Bank** (`+INR 1,210` net contribution/user) and **Referral** cohorts sustain **85%–95%+** retention across 11 months.
- **UPI-Promo** exhibits steep post-promo attrition, decaying from **86%** at `M0` down to **<5%** by `M11` with negative unit contribution (`-INR 549/user`).
- **Kruskal-Wallis H-Test (`H5_CHANNEL_LTV`):** `H = 1,646.54, p < 1e-300` confirms statistically significant LTV disparity across acquisition channels.

![Cohort Retention Heatmap and Channel Decay](outputs/figures/02_cohort_retention_heatmap.png)

### 3. Fraud Risk Drivers, Shared Device Rings & Velocity Attacks
- **High-Risk Merchant Verticals:** `Gaming & Digital Goods` (**324 bps**), `Crypto & Remittance` (**298 bps**), and `Travel & Ticketing` (**281 bps**) account for outsized fraud exposure compared to `Food & Delivery` (**12 bps**).
- **Authentication Gap (`H1_AUTH_FRAUD`):** `OTP` carries **1.26%** settled fraud vs. **0.14%** for `Biometric` (`chi2 = 363.18, p = 2.08e-78`).
- **Network & Device Rings (`H2_DEVICE_RISK_NET`):** VPN/Emulator devices exhibit **7.41%** fraud vs. **0.07%** on clean devices (**109.1x relative risk**). SQL graph clustering flags **9 high-severity shared device rings** (`3–4` distinct accounts per device).
- **SQL Velocity Window (`LAG`):** Payments made within `<= 2 minutes` of a user's prior transaction show a **76.45%** fraud rate vs. **0.32%** for normal cadence (`>24h`).

![Fraud Risk Drivers by MCC, Auth Method, and Hour](outputs/figures/03_fraud_risk_drivers.png)

### 4. Gateway SLA Monitoring & Checkout Friction Churn
- **Rolling Z-Score Anomaly Detection:** Detected **5 SLA latency/timeout incident days** (notably the October `PayU-Sim` degradation pushing daily timeouts above **6%** and P95 latency to **1,545 ms** vs. `NPCI-UPI`'s **642 ms**).
- **Product Retention Impact (`H4_CHECKOUT_FRICTION_CHURN`):** Users suffering `>= 2` checkout failures during Week 1 drop to **65.2%** D30+ retention vs. **97.1%** for users with `0–1` failures (`chi2 = 68.69, p = 1.15e-16`).

![Gateway SLA Funnel and Timeout Incident Detection](outputs/figures/04_gateway_latency_funnel.png)

### 5. RFM Segmentation & Channel Unit Economics
`NTILE(5)` SQL RFM scoring shows **Champions** (`19.3%` of users) drive **37.73% of GMV** (`INR 166.22M`), while **At-Risk High Value** (`16.3%` of users, `INR 81.83M` GMV, `64.9` avg recency days) represent the highest-ROI win-back target.

![RFM Segments and Channel Unit Economics](outputs/figures/05_rfm_and_unit_economics.png)

### 6. Out-of-Time Fraud Scoring & Threshold Optimization
Trained on the first **84,178** settled transactions and evaluated strictly out-of-time on the final **28,060** transactions (`2026-08-29` to `2026-10-31`) using zero-leakage chronological features (`device_cum_distinct_users`, `seconds_since_prev_txn`, `amount_vs_user_avg_ratio`):
- **Rule-Based Heuristic:** `ROC-AUC = 0.9680`, `PR-AUC = 0.5271`
- **Logistic Regression:** `ROC-AUC = 0.9672`, `PR-AUC = 0.4745`
- **HistGradientBoosting:** `ROC-AUC = 0.9629`, `PR-AUC = 0.4655`
- **Financial Cutoff Optimization:** Operating at threshold `t = 0.25` alerts only **0.93%** of volume, catches **88.41%** of fraud at **46.74%** precision, and yields **INR 1,365,002.16** in net fraud savings after manual review (`INR 180/alert`) and false-decline margin costs.

![Precision-Recall Benchmark and Threshold Financial Optimization](outputs/figures/06_model_pr_and_savings_curve.png)

---

## Project Structure

```text
finpulse-analytics/
├── dashboard/
│   └── app.py                      # 4-tab Interactive Streamlit Command Center
├── outputs/
│   ├── figures/                    # 6 publication-grade 300 DPI analytical PNGs
│   └── reports/
│       ├── data_quality_audit.md   # ETL quarantine & cleaning audit summary
│       ├── executive_summary.md    # Auto-generated KPI & hypothesis report
│       ├── finpulse_kpi_workbook.xlsx # Multi-sheet styled Excel KPI workbook
│       ├── risk_model_metrics.json # Out-of-time model & ROI metrics
│       ├── sql_*.csv               # Exported tables from all 8 SQL modules
│       └── top_flagged_alerts.csv  # Top 25 Fraud Ops review queue
├── sql/
│   ├── schema.sql                  # Normalized SQLite Star Schema + Views + Indexes
│   └── analytics_queries.sql       # 8 modular SQL analytics queries (CTEs, Window, NTILE)
├── src/finpulse/
│   ├── config.py                   # Pipeline configuration & domain constants
│   ├── utils.py                    # Shared deterministic date/timestamp parsers
│   ├── data_generator.py           # Multi-table messy FinTech dataset synthesizer
│   ├── etl.py                      # Cleaning, JSON flattening, quarantine & warehouse load
│   ├── sql_analytics.py            # SQL block parser & query runner
│   ├── eda_engine.py               # Pandas EDA, Z-score anomalies & 5 SciPy tests
│   ├── risk_scoring.py             # Leakage-free temporal features, ML & threshold ROI
│   ├── reporting.py                # Matplotlib charts, XlsxWriter & Markdown reports
│   └── cli.py                      # CLI orchestration (`run-all` / stage commands)
├── tests/
│   └── test_pipeline.py            # End-to-end unittest integration suite (6 test cases)
├── pyproject.toml
├── requirements.txt
└── run_pipeline.py                 # One-command pipeline entrypoint
```

---

## Quickstart & Reproduction

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the complete end-to-end pipeline (data gen -> ETL -> SQL -> EDA -> ML -> reports)
python run_pipeline.py

# 3. Run automated unit & integration tests
python -m unittest discover -s tests -v

# 4. Launch the interactive Streamlit Analytics Command Center
streamlit run dashboard/app.py
```
