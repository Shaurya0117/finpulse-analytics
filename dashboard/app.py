"""Interactive Streamlit FinTech Risk, Fraud & Retention Analytics Command Center."""

from __future__ import annotations

import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from finpulse.config import DB_PATH, REPORTS_DIR  # noqa: E402
from finpulse.sql_analytics import parse_named_queries  # noqa: E402

st.set_page_config(
    page_title="FinPulse | FinTech Payments & Risk Analytics",
    page_icon=":bar_chart:",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_warehouse_data() -> pd.DataFrame:
    with closing(sqlite3.connect(DB_PATH)) as conn:
        df = pd.read_sql_query("SELECT * FROM vw_transactions_enriched", conn)
    df["txn_date"] = pd.to_datetime(df["txn_date"])
    return df


@st.cache_data(show_spinner=False)
def load_sql_tables() -> dict[str, pd.DataFrame]:
    queries = parse_named_queries()
    out: dict[str, pd.DataFrame] = {}
    with closing(sqlite3.connect(DB_PATH)) as conn:
        for name, sql in queries.items():
            out[name] = pd.read_sql_query(sql, conn)
    return out


def main() -> None:
    st.title("FinPulse: Digital Payments Risk, Fraud & Retention Command Center")
    st.caption(
        "Interactive analytics backed by the FinPulse SQLite Star Schema (`finpulse.db`), "
        "SQL Window Analytics, SciPy Hypothesis Tests, and Out-of-Time ML Fraud Scoring."
    )

    if not DB_PATH.exists():
        st.error("Warehouse database not found. Run `python run_pipeline.py` first to build `data/warehouse/finpulse.db`.")
        return

    df = load_warehouse_data()
    sql_tables = load_sql_tables()

    # Sidebar Filters
    st.sidebar.header("Analytical Slice Filters")
    channels = sorted(df["acquisition_channel"].unique().tolist())
    selected_channels = st.sidebar.multiselect("Acquisition Channel", channels, default=channels)

    methods = sorted(df["payment_method"].unique().tolist())
    selected_methods = st.sidebar.multiselect("Payment Method", methods, default=methods)

    mccs = sorted(df["mcc_category"].unique().tolist())
    selected_mccs = st.sidebar.multiselect("Merchant Category (MCC)", mccs, default=mccs)

    min_d, max_d = df["txn_date"].min().date(), df["txn_date"].max().date()
    date_range = st.sidebar.date_input("Date Range", value=(min_d, max_d), min_value=min_d, max_value=max_d)

    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_d, end_d = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    else:
        start_d, end_d = pd.Timestamp(min_d), pd.Timestamp(max_d)

    filtered = df[
        df["acquisition_channel"].isin(selected_channels)
        & df["payment_method"].isin(selected_methods)
        & df["mcc_category"].isin(selected_mccs)
        & (df["txn_date"] >= start_d)
        & (df["txn_date"] <= end_d)
    ]

    settled = filtered[filtered["is_success"] == 1]
    total_attempts = len(filtered)
    settled_cnt = len(settled)
    conv_pct = (100.0 * settled_cnt / total_attempts) if total_attempts else 0.0
    gmv_inr = float(settled["amount_inr"].sum())
    rev_inr = float(settled["gross_revenue_inr"].sum())
    fraud_gmv = float(settled.loc[settled["is_confirmed_fraud"] == 1, "amount_inr"].sum())
    fraud_bps = (10000.0 * fraud_gmv / gmv_inr) if gmv_inr else 0.0
    net_loss = float(settled["net_fraud_loss_inr"].sum())

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Payment Attempts", f"{total_attempts:,}", f"{conv_pct:.2f}% Auth Conv")
    c2.metric("Settled GMV", f"INR {gmv_inr / 1e6:,.2f}M")
    c3.metric("Gross MDR Revenue", f"INR {rev_inr / 1e5:,.2f}L")
    c4.metric("Fraud Rate", f"{fraud_bps:.1f} bps", f"INR {fraud_gmv / 1e5:,.2f}L Gross")
    c5.metric("Net Fraud Loss", f"INR {net_loss / 1e5:,.2f}L")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Executive & Volume Trends", "Cohort & RFM Retention", "Fraud Rings & Risk Scoring", "Gateway SLA & Hypothesis Tests"]
    )

    with tab1:
        monthly_slice = (
            filtered.groupby("year_month", as_index=False)
            .agg(
                attempts=("txn_id", "count"),
                settled_txns=("is_success", "sum"),
                gmv_inr=("amount_inr", lambda s: float(s[filtered.loc[s.index, "is_success"] == 1].sum())),
                net_fraud_loss_inr=("net_fraud_loss_inr", "sum"),
            )
            .sort_values("year_month")
        )
        monthly_slice["gmv_millions"] = (monthly_slice["gmv_inr"] / 1e6).round(2)

        chart_gmv = (
            alt.Chart(monthly_slice)
            .mark_bar(color="#3B5BDB")
            .encode(
                x=alt.X("year_month:N", title="Month"),
                y=alt.Y("gmv_millions:Q", title="Settled GMV (INR Millions)"),
                tooltip=["year_month", "attempts", "settled_txns", "gmv_millions", "net_fraud_loss_inr"],
            )
            .properties(height=340, title="Monthly Settled GMV (Filtered Slice)")
        )
        st.altair_chart(chart_gmv, use_container_width=True)

        mcc_agg = (
            settled.groupby("mcc_category", as_index=False)
            .agg(
                settled_txns=("txn_id", "count"),
                gmv_inr=("amount_inr", "sum"),
                confirmed_fraud=("is_confirmed_fraud", "sum"),
                net_loss_inr=("net_fraud_loss_inr", "sum"),
            )
            .sort_values("gmv_inr", ascending=False)
        )
        mcc_agg["fraud_bps"] = (10000.0 * mcc_agg["net_loss_inr"] / mcc_agg["gmv_inr"].replace(0, np.nan)).round(1)
        st.subheader("Merchant Category Performance & Risk Exposure")
        st.dataframe(mcc_agg, use_container_width=True, hide_index=True)

    with tab2:
        col_a, col_b = st.columns([1.2, 1.0])
        with col_a:
            st.subheader("SQL Cohort Retention Matrix (%)")
            coh = sql_tables["cohort_retention_matrix"]
            piv = coh.pivot(index="signup_cohort_month", columns="month_offset", values="retention_pct")
            piv.columns = [f"M{int(c)}" for c in piv.columns]
            st.dataframe(piv.style.background_gradient(cmap="YlGnBu", axis=None, vmin=0, vmax=100), use_container_width=True)
        with col_b:
            st.subheader("RFM Customer Segments")
            rfm = sql_tables["rfm_user_segmentation"]
            st.dataframe(rfm, use_container_width=True, hide_index=True)

        st.subheader("Unit Economics: Acquisition Channel x KYC Tier")
        st.dataframe(sql_tables["channel_unit_economics"], use_container_width=True, hide_index=True)

    with tab3:
        col_r1, col_r2 = st.columns([1.1, 1.0])
        with col_r1:
            st.subheader("Shared Device Fraud Ring Clusters (3+ Accounts)")
            st.dataframe(sql_tables["device_ring_clusters"], use_container_width=True, hide_index=True)
        with col_r2:
            st.subheader("SQL Velocity Burst Fraud Rate")
            st.dataframe(sql_tables["velocity_fraud_bursts"], use_container_width=True, hide_index=True)

        alerts_path = REPORTS_DIR / "top_flagged_alerts.csv"
        metrics_path = REPORTS_DIR / "risk_model_metrics.json"
        if metrics_path.exists() and alerts_path.exists():
            metrics_data = json.loads(metrics_path.read_text(encoding="utf-8"))
            st.subheader("Out-of-Time Fraud Model Benchmarks")
            st.dataframe(pd.DataFrame(metrics_data["benchmarks"]), use_container_width=True, hide_index=True)
            st.subheader("Top 25 High-Risk Transactions Flagged for Fraud Ops Review")
            st.dataframe(pd.read_csv(alerts_path), use_container_width=True, hide_index=True)

        st.subheader("Interactive Transaction Rule-Risk Simulator")
        sim_c1, sim_c2, sim_c3, sim_c4 = st.columns(4)
        sim_users = sim_c1.slider("Shared Users on Device", 1, 12, 4)
        sim_burst = sim_c2.checkbox("Velocity Burst (<=2 min)", value=True)
        sim_emu = sim_c3.checkbox("Emulator / VPN Detected", value=True)
        sim_night = sim_c4.checkbox("Night Window (00-04h) + Cross-Border", value=False)
        sim_score = min(
            100,
            22 * int(sim_users >= 3) + 16 * int(sim_burst) + 27 * int(sim_emu) + 15 * int(sim_night) + 10,
        )
        tier = "HIGH RISK - BLOCK / STEP-UP 3DS2" if sim_score >= 60 else ("MEDIUM RISK - OTP CHALLENGE" if sim_score >= 35 else "LOW RISK - AUTO APPROVE")
        st.info(f"Simulated Composite Risk Score: **{sim_score} / 100** -> Action: **{tier}**")

    with tab4:
        st.subheader("Payment Gateway Conversion & P95 Latency SLA")
        st.dataframe(sql_tables["gateway_sla_and_funnel"], use_container_width=True, hide_index=True)

        eda_path = REPORTS_DIR / "eda_summary.json"
        if eda_path.exists():
            eda_json = json.loads(eda_path.read_text(encoding="utf-8"))
            st.subheader("SciPy Statistical Hypothesis Tests (p < 0.05)")
            st.dataframe(pd.DataFrame(eda_json["hypothesis_tests"]), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
