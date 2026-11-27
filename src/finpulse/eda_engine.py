"""Python, Pandas & SciPy Exploratory Data Analysis (EDA) & Statistical Testing Engine."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from finpulse.config import DB_PATH, REPORTS_DIR, ensure_directories


@dataclass
class HypothesisTestResult:
    """Structured result for a statistical hypothesis test."""

    test_id: str
    question: str
    method: str
    statistic: float
    p_value: float
    effect_summary: str
    significant_at_05: bool


def load_enriched_dataframe(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Load the enriched star-schema view into a typed Pandas DataFrame."""
    with closing(sqlite3.connect(db_path)) as conn:
        df = pd.read_sql_query("SELECT * FROM vw_transactions_enriched", conn)

    df["txn_timestamp"] = pd.to_datetime(df["txn_timestamp"])
    df["txn_date"] = pd.to_datetime(df["txn_date"])
    df["signup_date"] = pd.to_datetime(df["signup_date"])
    return df


def compute_executive_kpis(df: pd.DataFrame, db_path: Path = DB_PATH) -> dict[str, Any]:
    """Compute top-line business, fraud, and operational KPIs."""
    settled = df[df["is_success"] == 1]
    fraud_settled = settled[settled["is_confirmed_fraud"] == 1]

    with closing(sqlite3.connect(db_path)) as conn:
        total_users = int(pd.read_sql_query("SELECT COUNT(*) AS c FROM dim_users", conn).iloc[0]["c"])
        total_merchants = int(pd.read_sql_query("SELECT COUNT(*) AS c FROM dim_merchants", conn).iloc[0]["c"])
        total_devices = int(pd.read_sql_query("SELECT COUNT(*) AS c FROM dim_devices", conn).iloc[0]["c"])
        quarantined_rows = int(pd.read_sql_query("SELECT COUNT(*) AS c FROM quarantine_records", conn).iloc[0]["c"])

    total_gmv_inr = float(settled["amount_inr"].sum())
    gross_revenue_inr = float(settled["gross_revenue_inr"].sum())
    gross_fraud_gmv_inr = float(fraud_settled["amount_inr"].sum())
    total_recovered_inr = float(settled["recovery_amount_inr"].sum())
    net_fraud_loss_inr = float(settled["net_fraud_loss_inr"].sum())

    fraud_bps = (gross_fraud_gmv_inr / total_gmv_inr * 10000.0) if total_gmv_inr > 0 else 0.0
    recovery_pct = (total_recovered_inr / gross_fraud_gmv_inr * 100.0) if gross_fraud_gmv_inr > 0 else 0.0

    # Active users & 90-day active
    max_date = settled["txn_date"].max()
    active_users = int(settled["user_id"].nunique())
    active_90d = int(settled.loc[settled["txn_date"] >= (max_date - pd.Timedelta(days=90)), "user_id"].nunique())

    return {
        "total_users": total_users,
        "transacting_users": active_users,
        "active_users_last_90d": active_90d,
        "total_merchants": total_merchants,
        "total_devices": total_devices,
        "quarantined_rows": quarantined_rows,
        "total_attempts": int(len(df)),
        "settled_transactions": int(len(settled)),
        "auth_conversion_pct": round(100.0 * len(settled) / len(df), 2),
        "settled_gmv_inr": round(total_gmv_inr, 2),
        "gross_revenue_inr": round(gross_revenue_inr, 2),
        "confirmed_fraud_txns": int(len(fraud_settled)),
        "settled_fraud_rate_pct": round(100.0 * len(fraud_settled) / len(settled), 3),
        "gross_fraud_gmv_inr": round(gross_fraud_gmv_inr, 2),
        "fraud_rate_bps": round(fraud_bps, 2),
        "recovered_amount_inr": round(total_recovered_inr, 2),
        "chargeback_recovery_rate_pct": round(recovery_pct, 2),
        "net_fraud_loss_inr": round(net_fraud_loss_inr, 2),
        "net_margin_after_fraud_inr": round(gross_revenue_inr - net_fraud_loss_inr, 2),
        "p95_latency_ms": float(np.percentile(df["latency_ms"], 95)),
    }


def detect_daily_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """Detect daily GMV & timeout spikes via rolling Z-score analysis."""
    work = df[["txn_date", "txn_id", "amount_inr", "is_success", "status", "latency_ms", "is_confirmed_fraud"]].copy()
    work["settled_gmv_val"] = np.where(work["is_success"] == 1, work["amount_inr"], 0.0)
    work["is_timeout_val"] = (work["status"] == "TIMEOUT").astype(float) * 100.0

    daily = (
        work.groupby("txn_date", as_index=False)
        .agg(
            attempts=("txn_id", "count"),
            settled_gmv_inr=("settled_gmv_val", "sum"),
            timeout_rate_pct=("is_timeout_val", "mean"),
            avg_latency_ms=("latency_ms", "mean"),
            fraud_txns=("is_confirmed_fraud", "sum"),
        )
        .sort_values("txn_date")
    )
    rolling_mean = daily["settled_gmv_inr"].rolling(window=21, min_periods=7).mean()
    rolling_std = daily["settled_gmv_inr"].rolling(window=21, min_periods=7).std().replace(0, np.nan)
    daily["gmv_zscore"] = ((daily["settled_gmv_inr"] - rolling_mean) / rolling_std).fillna(0.0).round(2)

    lat_mean = daily["timeout_rate_pct"].rolling(window=21, min_periods=7).mean()
    lat_std = daily["timeout_rate_pct"].rolling(window=21, min_periods=7).std().replace(0, np.nan)
    daily["timeout_zscore"] = ((daily["timeout_rate_pct"] - lat_mean) / lat_std).fillna(0.0).round(2)
    daily["is_gmv_surge_day"] = daily["gmv_zscore"] >= 2.2
    daily["is_sla_incident_day"] = daily["timeout_zscore"] >= 2.5
    return daily


def compute_channel_retention_curves(df: pd.DataFrame, db_path: Path = DB_PATH) -> pd.DataFrame:
    """Compute M0..M11 cohort retention curves segmented by acquisition channel."""
    with closing(sqlite3.connect(db_path)) as conn:
        users = pd.read_sql_query("SELECT user_id, signup_date, acquisition_channel FROM dim_users", conn)

    users["signup_date"] = pd.to_datetime(users["signup_date"])
    users["signup_period"] = users["signup_date"].dt.to_period("M")

    settled = df[df["is_success"] == 1][["user_id", "txn_date"]].copy()
    settled["txn_period"] = settled["txn_date"].dt.to_period("M")

    merged = settled.merge(users, on="user_id", how="inner")
    merged["month_offset"] = (merged["txn_period"] - merged["signup_period"]).apply(lambda p: p.n)
    merged = merged[merged["month_offset"] >= 0]

    max_period = settled["txn_period"].max()
    users["max_observable_offset"] = (max_period - users["signup_period"]).apply(lambda p: p.n)

    records = []
    for channel, ch_users in users.groupby("acquisition_channel"):
        ch_merged = merged[merged["acquisition_channel"] == channel]
        for offset in range(0, 12):
            eligible = ch_users[ch_users["max_observable_offset"] >= offset]
            denom = len(eligible)
            if denom < 20:
                continue
            eligible_ids = set(eligible["user_id"])
            active_cnt = int(
                ch_merged.loc[
                    (ch_merged["month_offset"] == offset) & (ch_merged["user_id"].isin(eligible_ids)),
                    "user_id",
                ].nunique()
            )
            records.append(
                {
                    "acquisition_channel": channel,
                    "month_offset": offset,
                    "eligible_users": denom,
                    "retained_users": active_cnt,
                    "retention_pct": round(100.0 * active_cnt / denom, 2),
                }
            )
    return pd.DataFrame(records)


def run_hypothesis_tests(df: pd.DataFrame, db_path: Path = DB_PATH) -> list[HypothesisTestResult]:
    """Run 5 rigorous statistical tests linking risk, auth, latency friction, and LTV."""
    settled = df[df["is_success"] == 1].copy()
    results: list[HypothesisTestResult] = []

    # 1. Chi-Square: Auth Method vs Confirmed Fraud
    ct_auth = pd.crosstab(settled["auth_method"], settled["is_confirmed_fraud"])
    chi2_auth, p_auth, _, _ = stats.chi2_contingency(ct_auth)
    auth_rates = settled.groupby("auth_method")["is_confirmed_fraud"].mean().mul(100).round(2).to_dict()
    results.append(
        HypothesisTestResult(
            test_id="H1_AUTH_FRAUD",
            question="Does authentication method (Biometric/3DS2 vs OTP/PIN) significantly alter settled fraud rates?",
            method="Pearson Chi-Square Test of Independence",
            statistic=round(float(chi2_auth), 3),
            p_value=float(p_auth),
            effect_summary=", ".join(f"{k}: {v:.2f}%" for k, v in sorted(auth_rates.items(), key=lambda x: -x[1])),
            significant_at_05=bool(p_auth < 0.05),
        )
    )

    # 2. Chi-Square: High-Risk Network (VPN or Emulator) vs Confirmed Fraud
    settled["vpn_or_emu"] = ((settled["is_vpn"] == 1) | (settled["is_emulator"] == 1)).astype(int)
    ct_net = pd.crosstab(settled["vpn_or_emu"], settled["is_confirmed_fraud"])
    chi2_net, p_net, _, _ = stats.chi2_contingency(ct_net)
    rate_clean = float(settled.loc[settled["vpn_or_emu"] == 0, "is_confirmed_fraud"].mean() * 100)
    rate_risky = float(settled.loc[settled["vpn_or_emu"] == 1, "is_confirmed_fraud"].mean() * 100)
    rr = rate_risky / max(rate_clean, 1e-6)
    results.append(
        HypothesisTestResult(
            test_id="H2_DEVICE_RISK_NET",
            question="Do VPN/Emulator devices carry significantly higher settled fraud incidence?",
            method="Pearson Chi-Square Test of Independence",
            statistic=round(float(chi2_net), 3),
            p_value=float(p_net),
            effect_summary=f"VPN/Emulator fraud rate {rate_risky:.2f}% vs Clean device {rate_clean:.2f}% ({rr:.1f}x relative risk)",
            significant_at_05=bool(p_net < 0.05),
        )
    )

    # 3. Mann-Whitney U: Transaction Amount (INR) in Fraud vs Legitimate
    amt_fraud = settled.loc[settled["is_confirmed_fraud"] == 1, "amount_inr"].to_numpy()
    amt_legit = settled.loc[settled["is_confirmed_fraud"] == 0, "amount_inr"].to_numpy()
    u_stat, p_amt = stats.mannwhitneyu(amt_fraud, amt_legit, alternative="greater")
    med_fraud = float(np.median(amt_fraud))
    med_legit = float(np.median(amt_legit))
    results.append(
        HypothesisTestResult(
            test_id="H3_TICKET_SIZE",
            question="Are fraudulent settled transactions significantly larger in ticket size than legitimate orders?",
            method="One-Sided Mann-Whitney U Test",
            statistic=round(float(u_stat), 1),
            p_value=float(p_amt),
            effect_summary=f"Median fraud ticket INR {med_fraud:,.0f} vs Legit INR {med_legit:,.0f} ({med_fraud / max(med_legit, 1):.2f}x)",
            significant_at_05=bool(p_amt < 0.05),
        )
    )

    # 4. Early Payment Friction vs D30+ Retention (2x2 Chi-Square)
    with closing(sqlite3.connect(db_path)) as conn:
        users_df = pd.read_sql_query("SELECT user_id, signup_date FROM dim_users", conn)
    users_df["signup_date"] = pd.to_datetime(users_df["signup_date"])
    max_obs = df["txn_date"].max()
    # Users observable for >= 45 days
    obs_users = users_df[users_df["signup_date"] <= (max_obs - pd.Timedelta(days=45))].copy()
    u_txns = df[df["user_id"].isin(set(obs_users["user_id"]))].copy()
    u_txns["days_since_signup"] = (u_txns["txn_date"] - u_txns["signup_date"]).dt.days
    w1_fails = (
        u_txns[(u_txns["days_since_signup"] <= 7) & (u_txns["is_success"] == 0)]
        .groupby("user_id")
        .size()
        .rename("w1_fail_count")
    )
    retained_30plus = (
        u_txns[(u_txns["days_since_signup"] >= 30) & (u_txns["is_success"] == 1)]
        .groupby("user_id")
        .size()
        .gt(0)
        .astype(int)
        .rename("retained_30d_plus")
    )
    friction_df = obs_users.merge(w1_fails, on="user_id", how="left").merge(retained_30plus, on="user_id", how="left")
    friction_df["w1_fail_count"] = friction_df["w1_fail_count"].fillna(0)
    friction_df["retained_30d_plus"] = friction_df["retained_30d_plus"].fillna(0).astype(int)
    friction_df["high_w1_friction"] = (friction_df["w1_fail_count"] >= 2).astype(int)

    ct_fric = pd.crosstab(friction_df["high_w1_friction"], friction_df["retained_30d_plus"])
    if ct_fric.shape == (2, 2):
        chi2_fric, p_fric, _, _ = stats.chi2_contingency(ct_fric)
        ret_low = float(friction_df.loc[friction_df["high_w1_friction"] == 0, "retained_30d_plus"].mean() * 100)
        ret_high = float(friction_df.loc[friction_df["high_w1_friction"] == 1, "retained_30d_plus"].mean() * 100)
    else:
        chi2_fric, p_fric, ret_low, ret_high = 0.0, 1.0, 0.0, 0.0
    results.append(
        HypothesisTestResult(
            test_id="H4_CHECKOUT_FRICTION_CHURN",
            question="Does experiencing >=2 Week-1 checkout failures reduce D30+ user retention?",
            method="Pearson Chi-Square Contingency Test",
            statistic=round(float(chi2_fric), 3),
            p_value=float(p_fric),
            effect_summary=f"D30+ retention: {ret_high:.1f}% (>=2 W1 failures) vs {ret_low:.1f}% (0-1 W1 failures)",
            significant_at_05=bool(p_fric < 0.05),
        )
    )

    # 5. Kruskal-Wallis H-Test: Per-user Gross Revenue across Acquisition Channels
    user_rev = settled.groupby(["user_id", "acquisition_channel"], as_index=False)["gross_revenue_inr"].sum()
    groups = [grp["gross_revenue_inr"].to_numpy() for _, grp in user_rev.groupby("acquisition_channel")]
    h_stat, p_kw = stats.kruskal(*groups)
    ch_medians = user_rev.groupby("acquisition_channel")["gross_revenue_inr"].mean().round(1).to_dict()
    results.append(
        HypothesisTestResult(
            test_id="H5_CHANNEL_LTV",
            question="Does customer gross revenue contribution differ significantly across acquisition channels?",
            method="Kruskal-Wallis H-Test",
            statistic=round(float(h_stat), 3),
            p_value=float(p_kw),
            effect_summary=", ".join(f"{k}: INR {v:,.0f}" for k, v in sorted(ch_medians.items(), key=lambda x: -x[1])),
            significant_at_05=bool(p_kw < 0.05),
        )
    )

    return results


def run_eda_suite(
    db_path: Path = DB_PATH,
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, Any]:
    """Run full Pandas + SciPy EDA pipeline and persist JSON/CSV summaries."""
    ensure_directories()
    df = load_enriched_dataframe(db_path)

    kpis = compute_executive_kpis(df, db_path)
    daily_anomalies = detect_daily_anomalies(df)
    channel_retention = compute_channel_retention_curves(df, db_path)
    hypothesis_tests = run_hypothesis_tests(df, db_path)

    # Latency SLA buckets vs TIMEOUT rate
    df["latency_bucket"] = pd.cut(
        df["latency_ms"],
        bins=[0, 300, 800, 1500, 2500, 100000],
        labels=["<300ms", "300-800ms", "800-1500ms", "1500-2500ms", ">2500ms"],
    )
    latency_impact = (
        df.groupby("latency_bucket", observed=False)
        .agg(
            attempts=("txn_id", "count"),
            success_rate_pct=("is_success", lambda s: round(float(s.mean() * 100), 2)),
            timeout_rate_pct=("status", lambda s: round(float((s == "TIMEOUT").mean() * 100), 2)),
        )
        .reset_index()
    )

    # Hourly fraud & volume distribution
    settled = df[df["is_success"] == 1]
    hourly_fraud = (
        settled.groupby("txn_hour", as_index=False)
        .agg(
            settled_txns=("txn_id", "count"),
            confirmed_fraud=("is_confirmed_fraud", "sum"),
            fraud_rate_pct=("is_confirmed_fraud", lambda s: round(float(s.mean() * 100), 2)),
        )
    )

    # Export EDA tables
    daily_anomalies.to_csv(reports_dir / "eda_daily_anomalies.csv", index=False)
    channel_retention.to_csv(reports_dir / "eda_channel_retention.csv", index=False)
    latency_impact.to_csv(reports_dir / "eda_latency_impact.csv", index=False)
    hourly_fraud.to_csv(reports_dir / "eda_hourly_fraud.csv", index=False)

    test_dicts = [asdict(t) for t in hypothesis_tests]
    summary = {
        "executive_kpis": kpis,
        "hypothesis_tests": test_dicts,
        "n_gmv_surge_days": int(daily_anomalies["is_gmv_surge_day"].sum()),
        "n_sla_incident_days": int(daily_anomalies["is_sla_incident_day"].sum()),
    }
    with open(reports_dir / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return {
        "df": df,
        "kpis": kpis,
        "daily_anomalies": daily_anomalies,
        "channel_retention": channel_retention,
        "latency_impact": latency_impact,
        "hourly_fraud": hourly_fraud,
        "hypothesis_tests": hypothesis_tests,
        "n_gmv_surge_days": int(daily_anomalies["is_gmv_surge_day"].sum()),
        "n_sla_incident_days": int(daily_anomalies["is_sla_incident_day"].sum()),
    }
