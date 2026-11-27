# FinPulse ETL Data Quality Audit Report

| Table | Raw Rows | Clean Rows | Duplicates Removed | Nulls / Outliers Imputed | Quarantined Rows | Notes |
|---|---:|---:|---:|---:|---:|---|
| `dim_users` | 6,578 | 6,500 | 78 | 420 | 0 | Imputed 65 out-of-range ages with median=31; standardized channel/KYC casing. |
| `dim_merchants` | 450 | 450 | 0 | 9 | 0 | Normalized MCC whitespace/casing and imputed missing settlement SLA days. |
| `dim_devices` | 9,200 | 9,200 | 0 | 0 | 0 | Flattened nested JSON specs/network objects via json_normalize. |
| `fact_transactions` | 122,037 | 120,116 | 1,441 | 0 | 480 | Normalized FX to INR, enforced FK/amount/currency checks, isolated corrupt logs to quarantine. |
| `fact_chargebacks` | 819 | 819 | 0 | 0 | 0 | Validated 1-to-1 linkage against settled fact_transactions. |

## Quarantine Breakdown

| Quarantine Reason | Count |
|---|---:|
| Invalid timestamp format | 120 |
| Unsupported currency code | 120 |
| Non-positive or missing amount | 120 |
| Missing or orphan user_id | 120 |
