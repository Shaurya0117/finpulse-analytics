"""ETL pipeline: cleans messy multi-source FinTech data, quarantines anomalies,
normalizes currencies/timestamps, and builds the SQLite Star Schema warehouse.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from finpulse.config import (
    DB_PATH,
    DEFAULT_CONFIG,
    PROCESSED_DATA_DIR,
    PipelineConfig,
    RAW_DATA_DIR,
    REPORTS_DIR,
    SQL_DIR,
    ensure_directories,
)
from finpulse.utils import parse_mixed_dates, parse_mixed_timestamps

EMAIL_REGEX = r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$"

CHANNEL_CANONICAL = {
    "organic": "Organic",
    "referral": "Referral",
    "upi-promo": "UPI-Promo",
    "paid-search": "Paid-Search",
    "partner-bank": "Partner-Bank",
}

KYC_CANONICAL = {
    "tier-1 basic": "Tier-1 Basic",
    "tier-2 verified": "Tier-2 Verified",
    "tier-3 enhanced": "Tier-3 Enhanced",
}

MCC_CANONICAL = {
    "e-commerce": "E-Commerce",
    "food & delivery": "Food & Delivery",
    "utilities & bills": "Utilities & Bills",
    "travel & ticketing": "Travel & Ticketing",
    "healthcare": "Healthcare",
    "luxury retail": "Luxury Retail",
    "gaming & digital goods": "Gaming & Digital Goods",
    "crypto & remittance": "Crypto & Remittance",
}


@dataclass
class TableAudit:
    """Data quality audit metrics for a single ingested table."""

    table_name: str
    raw_rows: int
    clean_rows: int
    duplicates_removed: int
    nulls_imputed: int
    quarantined_rows: int
    notes: str = ""


def clean_users(raw_dir: Path) -> tuple[pd.DataFrame, TableAudit, pd.DataFrame]:
    """Clean and standardize raw_users.csv."""
    df = pd.read_csv(raw_dir / "raw_users.csv")
    raw_rows = len(df)

    # Deduplicate by user_id
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["user_id"], keep="first").copy()
    duplicates_removed = before_dedup - len(df)

    # Standardize strings
    df["acquisition_channel"] = (
        df["acquisition_channel"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(CHANNEL_CANONICAL)
        .fillna("Organic")
    )

    null_kyc = int(df["kyc_tier"].isna().sum())
    df["kyc_tier"] = (
        df["kyc_tier"]
        .fillna("Tier-1 Basic")
        .astype(str)
        .str.strip()
        .str.lower()
        .map(KYC_CANONICAL)
        .fillna("Tier-1 Basic")
    )

    null_city = int(df["city_tier"].isna().sum())
    df["city_tier"] = df["city_tier"].fillna("Tier-2 Urban").astype(str).str.strip()

    # Fix out-of-bounds ages using median imputation
    valid_ages = df.loc[(df["age"] >= 18) & (df["age"] <= 100), "age"]
    median_age = int(valid_ages.median())
    bad_age_mask = (df["age"] < 18) | (df["age"] > 100) | df["age"].isna()
    bad_ages_count = int(bad_age_mask.sum())
    df.loc[bad_age_mask, "age"] = median_age
    df["age"] = df["age"].astype(int)

    # Parse dates
    parsed_signup = parse_mixed_dates(df["signup_date"])
    bad_date_mask = parsed_signup.isna()
    quarantine_df = pd.DataFrame()
    if bad_date_mask.any():
        q_rows = df.loc[bad_date_mask].copy()
        quarantine_df = pd.DataFrame(
            {
                "source_table": "raw_users",
                "raw_record_id": q_rows["user_id"].astype(str),
                "quarantine_reason": "Unparseable signup_date",
                "raw_payload": q_rows.to_dict(orient="records"),
            }
        )
        quarantine_df["raw_payload"] = quarantine_df["raw_payload"].apply(json.dumps)
        df = df.loc[~bad_date_mask].copy()
        parsed_signup = parsed_signup.loc[~bad_date_mask]

    df["signup_date"] = parsed_signup.dt.strftime("%Y-%m-%d")
    df["signup_cohort_month"] = parsed_signup.dt.strftime("%Y-%m")
    df["is_valid_email"] = df["email"].astype(str).str.match(EMAIL_REGEX).astype(int)
    df = df.drop(columns=["email"])

    audit = TableAudit(
        table_name="dim_users",
        raw_rows=raw_rows,
        clean_rows=len(df),
        duplicates_removed=duplicates_removed,
        nulls_imputed=null_kyc + null_city + bad_ages_count,
        quarantined_rows=len(quarantine_df),
        notes=f"Imputed {bad_ages_count} out-of-range ages with median={median_age}; standardized channel/KYC casing.",
    )
    return df, audit, quarantine_df


def clean_merchants(raw_dir: Path) -> tuple[pd.DataFrame, TableAudit]:
    """Clean and standardize raw_merchants.csv."""
    df = pd.read_csv(raw_dir / "raw_merchants.csv")
    raw_rows = len(df)

    before_dedup = len(df)
    df = df.drop_duplicates(subset=["merchant_id"], keep="first").copy()
    duplicates_removed = before_dedup - len(df)

    df["mcc_category"] = (
        df["mcc_category"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(MCC_CANONICAL)
        .fillna("E-Commerce")
    )

    null_sla = int(df["settlement_sla_days"].isna().sum())
    df["settlement_sla_days"] = df["settlement_sla_days"].fillna(df["settlement_sla_days"].median()).astype(int)

    audit = TableAudit(
        table_name="dim_merchants",
        raw_rows=raw_rows,
        clean_rows=len(df),
        duplicates_removed=duplicates_removed,
        nulls_imputed=null_sla,
        quarantined_rows=0,
        notes="Normalized MCC whitespace/casing and imputed missing settlement SLA days.",
    )
    return df, audit


def clean_devices(raw_dir: Path) -> tuple[pd.DataFrame, TableAudit]:
    """Flatten semi-structured raw_devices.json into dim_devices."""
    with open(raw_dir / "raw_devices.json", encoding="utf-8") as f:
        raw_json = json.load(f)

    raw_rows = len(raw_json)
    df = pd.json_normalize(raw_json)
    df = df.rename(
        columns={
            "specs.os": "os_name",
            "specs.app_version": "app_version",
            "network.ip_subnet": "ip_subnet",
            "network.is_vpn": "is_vpn",
            "network.is_emulator": "is_emulator",
            "network.asn_risk_score": "asn_risk_score",
        }
    )

    before_dedup = len(df)
    df = df.drop_duplicates(subset=["device_id"], keep="first").copy()
    duplicates_removed = before_dedup - len(df)

    df["is_vpn"] = df["is_vpn"].astype(int)
    df["is_emulator"] = df["is_emulator"].astype(int)
    df["asn_risk_score"] = df["asn_risk_score"].astype(float).clip(0.0, 1.0)

    audit = TableAudit(
        table_name="dim_devices",
        raw_rows=raw_rows,
        clean_rows=len(df),
        duplicates_removed=duplicates_removed,
        nulls_imputed=0,
        quarantined_rows=0,
        notes="Flattened nested JSON specs/network objects via json_normalize.",
    )
    return df, audit


def clean_transactions(
    raw_dir: Path,
    valid_users: set[str],
    valid_merchants: set[str],
    valid_devices: set[str],
    cfg: PipelineConfig,
) -> tuple[pd.DataFrame, TableAudit, pd.DataFrame]:
    """Clean, deduplicate, quarantine invalid rows, and normalize FX for transactions."""
    df = pd.read_csv(raw_dir / "raw_transactions.csv")
    raw_rows = len(df)

    # 1. Remove idempotency duplicates
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["txn_id"], keep="first").copy()
    duplicates_removed = before_dedup - len(df)

    # 2. Parse timestamps
    parsed_ts = parse_mixed_timestamps(df["txn_timestamp"])

    # 3. Validate domain constraints & foreign keys
    reason = pd.Series("", index=df.index, dtype=object)
    reason = np.where(df["user_id"].isna() | ~df["user_id"].isin(valid_users), "Missing or orphan user_id", reason)
    reason = np.where((reason == "") & (df["merchant_id"].isna() | ~df["merchant_id"].isin(valid_merchants)), "Missing or orphan merchant_id", reason)
    reason = np.where((reason == "") & (df["device_id"].isna() | ~df["device_id"].isin(valid_devices)), "Missing or orphan device_id", reason)
    reason = np.where((reason == "") & (df["amount"].isna() | (df["amount"] <= 0)), "Non-positive or missing amount", reason)
    reason = np.where((reason == "") & (~df["currency"].isin(cfg.fx_to_inr.keys())), "Unsupported currency code", reason)
    reason = np.where((reason == "") & parsed_ts.isna(), "Invalid timestamp format", reason)

    reason_s = pd.Series(reason, index=df.index)
    bad_mask = reason_s != ""

    q_df = df.loc[bad_mask].copy()
    quarantine_df = pd.DataFrame(
        {
            "source_table": "raw_transactions",
            "raw_record_id": q_df["txn_id"].astype(str),
            "quarantine_reason": reason_s.loc[bad_mask].to_numpy(),
            "raw_payload": [json.dumps(rec, default=str) for rec in q_df.to_dict(orient="records")],
        }
    )

    clean_df = df.loc[~bad_mask].copy()
    clean_ts = parsed_ts.loc[~bad_mask]

    clean_df["txn_timestamp"] = clean_ts.dt.strftime("%Y-%m-%d %H:%M:%S")
    clean_df["txn_date"] = clean_ts.dt.strftime("%Y-%m-%d")
    clean_df["txn_hour"] = clean_ts.dt.hour.astype(int)
    clean_df["amount_original"] = clean_df["amount"].astype(float).round(2)
    clean_df["amount_inr"] = (
        clean_df["amount_original"] * clean_df["currency"].map(cfg.fx_to_inr)
    ).round(2)

    clean_df["is_success"] = (clean_df["status"] == "SUCCESS").astype(int)
    take_rate_series = clean_df["payment_method"].map(cfg.take_rates).fillna(0.01)
    clean_df["gross_revenue_inr"] = np.where(
        clean_df["is_success"] == 1,
        (clean_df["amount_inr"] * take_rate_series).round(2),
        0.0,
    )
    clean_df["latency_ms"] = clean_df["latency_ms"].fillna(0).astype(int).clip(lower=0)

    clean_df = clean_df[
        [
            "txn_id",
            "user_id",
            "merchant_id",
            "device_id",
            "txn_date",
            "txn_timestamp",
            "txn_hour",
            "payment_method",
            "gateway",
            "auth_method",
            "currency",
            "amount_original",
            "amount_inr",
            "gross_revenue_inr",
            "status",
            "is_success",
            "latency_ms",
        ]
    ].sort_values("txn_timestamp").reset_index(drop=True)

    audit = TableAudit(
        table_name="fact_transactions",
        raw_rows=raw_rows,
        clean_rows=len(clean_df),
        duplicates_removed=duplicates_removed,
        nulls_imputed=0,
        quarantined_rows=len(quarantine_df),
        notes="Normalized FX to INR, enforced FK/amount/currency checks, isolated corrupt logs to quarantine.",
    )
    return clean_df, audit, quarantine_df


def clean_chargebacks(
    raw_dir: Path,
    valid_txns: set[str],
) -> tuple[pd.DataFrame, TableAudit, pd.DataFrame]:
    """Clean and validate chargebacks & fraud-ops investigation records."""
    df = pd.read_csv(raw_dir / "raw_chargebacks.csv")
    raw_rows = len(df)

    before_dedup = len(df)
    df = df.drop_duplicates(subset=["txn_id"], keep="first").copy()
    duplicates_removed = before_dedup - len(df)

    orphan_mask = ~df["txn_id"].isin(valid_txns)
    quarantine_df = pd.DataFrame()
    if orphan_mask.any():
        q_rows = df.loc[orphan_mask].copy()
        quarantine_df = pd.DataFrame(
            {
                "source_table": "raw_chargebacks",
                "raw_record_id": q_rows["dispute_id"].astype(str),
                "quarantine_reason": "Orphan txn_id",
                "raw_payload": [json.dumps(rec, default=str) for rec in q_rows.to_dict(orient="records")],
            }
        )
        df = df.loc[~orphan_mask].copy()

    df["is_confirmed_fraud"] = df["is_confirmed_fraud"].astype(int)
    df["recovery_amount_inr"] = df["recovery_amount_inr"].fillna(0.0).astype(float).clip(lower=0.0)
    df["admin_fee_inr"] = df["admin_fee_inr"].fillna(0.0).astype(float).clip(lower=0.0)

    audit = TableAudit(
        table_name="fact_chargebacks",
        raw_rows=raw_rows,
        clean_rows=len(df),
        duplicates_removed=duplicates_removed,
        nulls_imputed=0,
        quarantined_rows=len(quarantine_df),
        notes="Validated 1-to-1 linkage against settled fact_transactions.",
    )
    return df, audit, quarantine_df


def build_dim_date(txn_dates: pd.Series) -> pd.DataFrame:
    """Build complete calendar dimension spanning the transaction range."""
    min_d = pd.to_datetime(txn_dates.min())
    max_d = pd.to_datetime(txn_dates.max())
    dates = pd.date_range(min_d, max_d, freq="D")
    return pd.DataFrame(
        {
            "date_key": dates.strftime("%Y-%m-%d"),
            "year": dates.year.astype(int),
            "month": dates.month.astype(int),
            "year_month": dates.strftime("%Y-%m"),
            "day_of_week": dates.day_of_week.astype(int),
            "day_name": dates.day_name(),
            "is_weekend": dates.day_of_week.isin([5, 6]).astype(int),
            "quarter": dates.to_period("Q").astype(str),
        }
    )


def run_etl(
    cfg: PipelineConfig = DEFAULT_CONFIG,
    raw_dir: Path = RAW_DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
    db_path: Path = DB_PATH,
    reports_dir: Path = REPORTS_DIR,
) -> list[TableAudit]:
    """Execute end-to-end ETL from raw sources to SQLite star schema."""
    ensure_directories()
    processed_dir.mkdir(parents=True, exist_ok=True)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    dim_users, audit_users, q_users = clean_users(raw_dir)
    dim_merchants, audit_merchants = clean_merchants(raw_dir)
    dim_devices, audit_devices = clean_devices(raw_dir)

    fact_txns, audit_txns, q_txns = clean_transactions(
        raw_dir=raw_dir,
        valid_users=set(dim_users["user_id"]),
        valid_merchants=set(dim_merchants["merchant_id"]),
        valid_devices=set(dim_devices["device_id"]),
        cfg=cfg,
    )
    fact_cb, audit_cb, q_cb = clean_chargebacks(raw_dir, set(fact_txns["txn_id"]))

    dim_date = build_dim_date(fact_txns["txn_date"])
    dim_fx = pd.DataFrame(
        [{"currency": k, "fx_to_inr": float(v)} for k, v in cfg.fx_to_inr.items()]
    )
    dim_take_rates = pd.DataFrame(
        [{"payment_method": k, "take_rate": float(v)} for k, v in cfg.take_rates.items()]
    )

    quarantine_all = pd.concat([q_users, q_txns, q_cb], ignore_index=True)
    audits = [audit_users, audit_merchants, audit_devices, audit_txns, audit_cb]

    # Save cleaned Parquet snapshots
    dim_users.to_parquet(processed_dir / "dim_users.parquet", index=False)
    dim_merchants.to_parquet(processed_dir / "dim_merchants.parquet", index=False)
    dim_devices.to_parquet(processed_dir / "dim_devices.parquet", index=False)
    fact_txns.to_parquet(processed_dir / "fact_transactions.parquet", index=False)
    fact_cb.to_parquet(processed_dir / "fact_chargebacks.parquet", index=False)

    # Load into SQLite Star Schema
    schema_sql = (SQL_DIR / "schema.sql").read_text(encoding="utf-8")
    if db_path.exists():
        db_path.unlink()

    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            conn.executescript(schema_sql)
            dim_users.to_sql("dim_users", conn, if_exists="append", index=False)
            dim_merchants.to_sql("dim_merchants", conn, if_exists="append", index=False)
            dim_devices.to_sql("dim_devices", conn, if_exists="append", index=False)
            dim_fx.to_sql("dim_fx_rates", conn, if_exists="append", index=False)
            dim_take_rates.to_sql("dim_take_rates", conn, if_exists="append", index=False)
            dim_date.to_sql("dim_date", conn, if_exists="append", index=False)
            fact_txns.to_sql("fact_transactions", conn, if_exists="append", index=False, chunksize=5000)
            fact_cb.to_sql("fact_chargebacks", conn, if_exists="append", index=False)

            if not quarantine_all.empty:
                quarantine_all.to_sql("quarantine_records", conn, if_exists="append", index=False)

            now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            audit_df = pd.DataFrame(
                [
                    {
                        "stage": "ETL_LOAD",
                        "table_name": a.table_name,
                        "raw_rows": a.raw_rows,
                        "clean_rows": a.clean_rows,
                        "duplicates_removed": a.duplicates_removed,
                        "nulls_imputed": a.nulls_imputed,
                        "quarantined_rows": a.quarantined_rows,
                        "executed_at": now_iso,
                    }
                    for a in audits
                ]
            )
            audit_df.to_sql("etl_audit_log", conn, if_exists="append", index=False)

    # Export data quality audit artifacts
    audit_payload = [asdict(a) for a in audits]
    with open(reports_dir / "data_quality_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit_payload, f, indent=2)

    md_lines = [
        "# FinPulse ETL Data Quality Audit Report",
        "",
        "| Table | Raw Rows | Clean Rows | Duplicates Removed | Nulls / Outliers Imputed | Quarantined Rows | Notes |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for a in audits:
        md_lines.append(
            f"| `{a.table_name}` | {a.raw_rows:,} | {a.clean_rows:,} | {a.duplicates_removed:,} | "
            f"{a.nulls_imputed:,} | {a.quarantined_rows:,} | {a.notes} |"
        )

    if not quarantine_all.empty:
        q_summary = quarantine_all["quarantine_reason"].value_counts().reset_index()
        q_summary.columns = ["Quarantine Reason", "Count"]
        md_lines.extend(["", "## Quarantine Breakdown", "", "| Quarantine Reason | Count |", "|---|---:|"])
        for row in q_summary.itertuples(index=False):
            md_lines.append(f"| {row[0]} | {row[1]:,} |")

    (reports_dir / "data_quality_audit.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return audits
