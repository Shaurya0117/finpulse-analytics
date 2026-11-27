"""Publication-grade Matplotlib visualizations, formatted Excel KPI workbook,
and automated Markdown executive summary generator.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from finpulse.config import FIGURES_DIR, REPORTS_DIR, ensure_directories

# Consistent executive color palette
PALETTE = {
    "navy": "#1B2A4A",
    "indigo": "#3B5BDB",
    "teal": "#0CA678",
    "amber": "#F59F00",
    "coral": "#E03131",
    "slate": "#64748B",
    "bg_grid": "#E2E8F0",
}


def _configure_matplotlib() -> None:
    """Apply clean publication styling defaults."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": PALETTE["bg_grid"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.family": "DejaVu Sans",
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )


def generate_figures(
    sql_results: dict[str, pd.DataFrame],
    eda_results: dict[str, Any],
    risk_results: dict[str, Any],
    figures_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Generate 6 high-resolution analytical charts at 300 DPI."""
    ensure_directories()
    _configure_matplotlib()
    saved_paths: list[Path] = []
    df = eda_results["df"]
    settled = df[df["is_success"] == 1]

    # 1. Monthly GMV, Net Fraud Loss & Fraud Rate (bps)
    monthly = sql_results["monthly_executive_kpis"].copy()
    fig, ax1 = plt.subplots(figsize=(11, 5.2))
    x = np.arange(len(monthly))
    bars = ax1.bar(x, monthly["gmv_inr"] / 1e6, width=0.58, color=PALETTE["indigo"], alpha=0.88, label="Settled GMV (INR Millions)")
    ax1.set_ylabel("Settled GMV (INR Millions)", color=PALETTE["navy"], fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(monthly["year_month"], rotation=35, ha="right")
    ax1.set_title("Monthly Settled Payment Volume (GMV) vs. Fraud Loss Rate (bps)", pad=14)

    for bar in bars:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.4, f"{h:.1f}M", ha="center", va="bottom", fontsize=7.8, color=PALETTE["navy"])

    ax1.set_ylim(0, float((monthly["gmv_inr"] / 1e6).max()) * 1.18)
    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x, monthly["fraud_rate_bps"], color=PALETTE["coral"], marker="o", linewidth=2.4, label="Fraud Rate (bps)")
    ax2.set_ylim(0, max(float(monthly["fraud_rate_bps"].max()) * 1.28, 120.0))
    ax2.set_ylabel("Confirmed Fraud Rate (bps)", color=PALETTE["coral"], fontweight="bold")
    ax2.grid(False)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True, facecolor="white")
    plt.tight_layout()
    p1 = figures_dir / "01_gmv_and_fraud_trend.png"
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    saved_paths.append(p1)

    # 2. Cohort Retention Matrix Heatmap + Channel Retention Curves
    cohort_df = sql_results["cohort_retention_matrix"]
    piv = cohort_df.pivot(index="signup_cohort_month", columns="month_offset", values="retention_pct")
    ch_ret = eda_results["channel_retention"]

    fig, (ax_hm, ax_ch) = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1.35, 1.0]})
    masked_vals = np.ma.masked_invalid(piv.to_numpy())
    cmap = plt.cm.YlGnBu.with_extremes(bad="#F8FAFC")
    im = ax_hm.imshow(masked_vals, aspect="auto", cmap=cmap, vmin=0, vmax=100)
    ax_hm.set_xticks(np.arange(len(piv.columns)))
    ax_hm.set_xticklabels([f"M{int(c)}" for c in piv.columns])
    ax_hm.set_yticks(np.arange(len(piv.index)))
    ax_hm.set_yticklabels(piv.index)
    ax_hm.set_title("Monthly Cohort Retention Matrix (% Active)", pad=10)
    ax_hm.set_xlabel("Months Since Signup")
    ax_hm.set_ylabel("Signup Cohort")

    for r in range(piv.shape[0]):
        for c in range(piv.shape[1]):
            val = piv.iloc[r, c]
            if pd.notna(val):
                txt_color = "white" if val >= 55 else PALETTE["navy"]
                ax_hm.text(c, r, f"{val:.0f}%", ha="center", va="center", fontsize=7.2, color=txt_color, fontweight="bold")
    fig.colorbar(im, ax=ax_hm, fraction=0.035, pad=0.02, label="Retention %")

    ch_colors = {
        "Partner-Bank": PALETTE["teal"],
        "Referral": PALETTE["indigo"],
        "Organic": PALETTE["navy"],
        "Paid-Search": PALETTE["amber"],
        "UPI-Promo": PALETTE["coral"],
    }
    for ch, grp in ch_ret.groupby("acquisition_channel"):
        grp_s = grp.sort_values("month_offset")
        ax_ch.plot(
            grp_s["month_offset"],
            grp_s["retention_pct"],
            marker="o",
            linewidth=2.2,
            markersize=4.5,
            label=ch,
            color=ch_colors.get(ch, PALETTE["slate"]),
        )
    ax_ch.set_title("Retention Decay by Acquisition Channel", pad=10)
    ax_ch.set_xlabel("Months Since Signup (M0 - M11)")
    ax_ch.set_ylabel("Active User Retention (%)")
    ax_ch.set_ylim(0, 105)
    ax_ch.legend(frameon=True, facecolor="white", fontsize=8.5)
    plt.tight_layout()
    p2 = figures_dir / "02_cohort_retention_heatmap.png"
    fig.savefig(p2, dpi=300)
    plt.close(fig)
    saved_paths.append(p2)

    # 3. Fraud Risk Drivers: MCC Fraud Rate (bps), Auth Method, and Hourly Pattern
    mcc_df = sql_results["merchant_risk_scorecard"].sort_values("fraud_rate_bps", ascending=True)
    hourly_df = eda_results["hourly_fraud"]
    auth_df = (
        settled.groupby("auth_method", as_index=False)["is_confirmed_fraud"]
        .agg(fraud_pct=lambda s: float(s.mean() * 100.0))
        .sort_values("fraud_pct", ascending=True)
    )

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))
    axes[0].barh(mcc_df["mcc_category"], mcc_df["fraud_rate_bps"], color=PALETTE["coral"], alpha=0.88)
    axes[0].set_title("Fraud Rate by Merchant MCC (bps)")
    axes[0].set_xlabel("Fraud Rate (bps)")
    max_mcc = float(mcc_df["fraud_rate_bps"].max())
    axes[0].set_xlim(0, max_mcc * 1.18)
    for i, val in enumerate(mcc_df["fraud_rate_bps"]):
        axes[0].text(val + max_mcc * 0.02, i, f"{val:.0f}", va="center", fontsize=8)

    axes[1].barh(auth_df["auth_method"], auth_df["fraud_pct"], color=PALETTE["indigo"], alpha=0.88)
    axes[1].set_title("Settled Fraud Rate by Auth Method")
    axes[1].set_xlabel("Confirmed Fraud Rate (%)")
    max_auth = float(auth_df["fraud_pct"].max())
    axes[1].set_xlim(0, max_auth * 1.22)
    for i, val in enumerate(auth_df["fraud_pct"]):
        axes[1].text(val + max_auth * 0.02, i, f"{val:.2f}%", va="center", fontsize=8.5)

    axes[2].plot(hourly_df["txn_hour"], hourly_df["fraud_rate_pct"], color=PALETTE["coral"], marker="s", linewidth=2.2)
    axes[2].axvspan(0, 4, color=PALETTE["coral"], alpha=0.12, label="High-Risk Night Window (00-04h)")
    axes[2].set_title("Fraud Rate by Transaction Hour (IST)")
    axes[2].set_xlabel("Hour of Day (0-23)")
    axes[2].set_ylabel("Confirmed Fraud Rate (%)")
    axes[2].set_xticks(range(0, 24, 3))
    axes[2].legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    p3 = figures_dir / "03_fraud_risk_drivers.png"
    fig.savefig(p3, dpi=300)
    plt.close(fig)
    saved_paths.append(p3)

    # 4. Gateway SLA Degradation & Latency Impact on Timeout Rate
    daily_df = eda_results["daily_anomalies"]
    gw_df = (
        df.groupby("gateway", as_index=False)
        .agg(
            success_pct=("is_success", lambda s: float(s.mean() * 100.0)),
            timeout_pct=("status", lambda s: float((s == "TIMEOUT").mean() * 100.0)),
            p95_lat=("latency_ms", lambda s: float(np.percentile(s, 95))),
        )
        .sort_values("success_pct", ascending=False)
    )

    fig, (ax_ts, ax_gw) = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1.35, 1.0]})
    ax_ts.plot(daily_df["txn_date"], daily_df["timeout_rate_pct"], color=PALETTE["amber"], linewidth=1.6, label="Daily Timeout Rate (%)")
    inc_days = daily_df[daily_df["is_sla_incident_day"]]
    ax_ts.scatter(inc_days["txn_date"], inc_days["timeout_rate_pct"], color=PALETTE["coral"], s=38, zorder=5, label="SLA Anomaly Day (Z >= 2.5)")
    ax_ts.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax_ts.set_title("Daily Checkout Timeout Rate & Oct SLA Incident Detection")
    ax_ts.set_ylabel("Timeout Rate (%)")
    ax_ts.legend(loc="upper left", fontsize=8.5)

    gx = np.arange(len(gw_df))
    w = 0.36
    ax_gw.bar(gx - w / 2, gw_df["success_pct"], width=w, color=PALETTE["teal"], label="Auth Success %")
    ax_gw_r = ax_gw.twinx()
    ax_gw_r.spines["top"].set_visible(False)
    ax_gw_r.grid(False)
    ax_gw_r.bar(gx + w / 2, gw_df["p95_lat"], width=w, color=PALETTE["navy"], alpha=0.8, label="P95 Latency (ms)")
    ax_gw.set_xticks(gx)
    ax_gw.set_xticklabels(gw_df["gateway"], rotation=15)
    ax_gw.set_ylim(75, 100)
    ax_gw.set_ylabel("Auth Success Rate (%)", color=PALETTE["teal"], fontweight="bold")
    ax_gw_r.set_ylabel("P95 Latency (ms)", color=PALETTE["navy"], fontweight="bold")
    ax_gw.set_title("Gateway Conversion vs. P95 Latency SLA")
    l1, lb1 = ax_gw.get_legend_handles_labels()
    l2, lb2 = ax_gw_r.get_legend_handles_labels()
    ax_gw.legend(l1 + l2, lb1 + lb2, loc="lower left", fontsize=8)

    plt.tight_layout()
    p4 = figures_dir / "04_gateway_latency_funnel.png"
    fig.savefig(p4, dpi=300)
    plt.close(fig)
    saved_paths.append(p4)

    # 5. RFM Customer Segments & Channel Unit Economics
    rfm_df = sql_results["rfm_user_segmentation"]
    econ_raw = sql_results["channel_unit_economics"].copy()
    econ_raw["weighted_net"] = econ_raw["net_contribution_per_user_inr"] * econ_raw["total_users"]
    econ_df = (
        econ_raw.groupby("acquisition_channel", as_index=False)
        .agg(
            total_users=("total_users", "sum"),
            weighted_net=("weighted_net", "sum"),
        )
    )
    econ_df["net_contribution_per_user_inr"] = econ_df["weighted_net"] / econ_df["total_users"]
    econ_df = econ_df.sort_values("net_contribution_per_user_inr", ascending=True)

    fig, (ax_rfm, ax_econ) = plt.subplots(1, 2, figsize=(14.5, 5.0))
    rx = np.arange(len(rfm_df))
    ax_rfm.bar(rx - 0.18, rfm_df["user_share_pct"], width=0.35, color=PALETTE["slate"], label="User Share (%)")
    ax_rfm.bar(rx + 0.18, rfm_df["gmv_share_pct"], width=0.35, color=PALETTE["indigo"], label="GMV Share (%)")
    ax_rfm.set_xticks(rx)
    ax_rfm.set_xticklabels(rfm_df["rfm_segment"], rotation=20, ha="right")
    ax_rfm.set_ylabel("Percentage Share (%)")
    ax_rfm.set_title("RFM Customer Segments: Population vs. GMV Concentration")
    ax_rfm.legend(fontsize=8.5)

    bar_colors = [PALETTE["teal"] if v >= 0 else PALETTE["coral"] for v in econ_df["net_contribution_per_user_inr"]]
    ax_econ.barh(econ_df["acquisition_channel"], econ_df["net_contribution_per_user_inr"], color=bar_colors)
    ax_econ.axvline(0, color=PALETTE["slate"], linewidth=0.9)
    ax_econ.set_xlabel("User-Weighted Avg Net Contribution per User (INR)")
    ax_econ.set_title("Unit Economics: Net Contribution by Acquisition Channel")
    min_v = float(econ_df["net_contribution_per_user_inr"].min())
    max_v = float(econ_df["net_contribution_per_user_inr"].max())
    span = max(abs(max_v - min_v), 100.0)
    ax_econ.set_xlim(min(0.0, min_v - span * 0.25), max(0.0, max_v + span * 0.25))
    for i, v in enumerate(econ_df["net_contribution_per_user_inr"]):
        offset = span * 0.025 if v >= 0 else -span * 0.025
        ha = "left" if v >= 0 else "right"
        ax_econ.text(v + offset, i, f"INR {v:,.0f}", va="center", ha=ha, fontsize=8.5)

    plt.tight_layout()
    p5 = figures_dir / "05_rfm_and_unit_economics.png"
    fig.savefig(p5, dpi=300)
    plt.close(fig)
    saved_paths.append(p5)

    # 6. Risk Scoring Precision-Recall Curve & Threshold Financial Savings Optimization
    pr_curves = risk_results["pr_curves"]
    curve_df = risk_results["threshold_curve"]
    opt = risk_results["metrics"]["optimal_threshold_summary"]
    benchmarks = {b["model"]: b for b in risk_results["metrics"]["benchmarks"]}

    fig, (ax_pr, ax_sav) = plt.subplots(1, 2, figsize=(14, 4.9))
    pr_style = {
        "HistGradientBoosting": (PALETTE["teal"], benchmarks["HistGradientBoosting"]["pr_auc"]),
        "Logistic Regression": (PALETTE["indigo"], benchmarks["Logistic Regression"]["pr_auc"]),
        "Rule Heuristic": (PALETTE["amber"], benchmarks["Rule-Based Heuristic"]["pr_auc"]),
    }
    for label, coords in pr_curves.items():
        col, ap = pr_style[label]
        ax_pr.plot(coords["recall"], coords["precision"], linewidth=2.1, color=col, label=f"{label} (PR-AUC = {ap:.3f})")
    ax_pr.set_title("Out-of-Time Fraud Model Precision-Recall Benchmark")
    ax_pr.set_xlabel("Recall (Fraud Caught)")
    ax_pr.set_ylabel("Precision (Alert Accuracy)")
    ax_pr.set_xlim(0, 1.02)
    ax_pr.set_ylim(0, 1.02)
    ax_pr.legend(loc="upper right", fontsize=8.5)

    ax_sav.plot(curve_df["threshold"], curve_df["prevented_loss_inr"] / 1e5, color=PALETTE["indigo"], linestyle="--", linewidth=1.8, label="Gross Fraud Prevented (INR Lakhs)")
    ax_sav.plot(curve_df["threshold"], curve_df["net_savings_inr"] / 1e5, color=PALETTE["teal"], linewidth=2.5, label="Net Savings After Review/FP Cost (INR Lakhs)")
    ax_sav.axvline(opt["threshold"], color=PALETTE["coral"], linestyle=":", linewidth=1.8, label=f"Optimal Cutoff = {opt['threshold']:.2f}")
    ax_sav.scatter([opt["threshold"]], [opt["net_savings_inr"] / 1e5], color=PALETTE["coral"], s=60, zorder=5)
    ax_sav.set_title("Risk Alert Threshold Optimization (Out-of-Time Test)")
    ax_sav.set_xlabel("Model Fraud Probability Threshold")
    ax_sav.set_ylabel("Financial Impact (INR Lakhs)")
    ax_sav.legend(loc="lower left", fontsize=8)

    plt.tight_layout()
    p6 = figures_dir / "06_model_pr_and_savings_curve.png"
    fig.savefig(p6, dpi=300)
    plt.close(fig)
    saved_paths.append(p6)

    return saved_paths


def generate_excel_workbook(
    sql_results: dict[str, pd.DataFrame],
    eda_results: dict[str, Any],
    risk_results: dict[str, Any],
    reports_dir: Path = REPORTS_DIR,
) -> Path:
    """Create a multi-sheet styled Excel KPI workbook via XlsxWriter."""
    ensure_directories()
    out_path = reports_dir / "finpulse_kpi_workbook.xlsx"
    kpis = eda_results["kpis"]

    with pd.ExcelWriter(out_path, engine="xlsxwriter") as writer:
        wb = writer.book
        hdr_fmt = wb.add_format({"bold": True, "bg_color": "#1B2A4A", "font_color": "#FFFFFF", "border": 1})
        inr_fmt = wb.add_format({"num_format": "#,##0.00"})
        int_fmt = wb.add_format({"num_format": "#,##0"})
        pct_fmt = wb.add_format({"num_format": "0.00"})

        # Sheet 1: Executive Summary & Hypothesis Tests
        kpi_rows = [{"KPI Metric": k, "Value": v} for k, v in kpis.items()]
        pd.DataFrame(kpi_rows).to_excel(writer, sheet_name="Executive_Summary", index=False, startrow=0)
        ws1 = writer.sheets["Executive_Summary"]
        ws1.set_column(0, 0, 34)
        ws1.set_column(1, 1, 22)

        ht_df = pd.DataFrame(
            [
                {
                    "Test ID": t.test_id,
                    "Method": t.method,
                    "Statistic": t.statistic,
                    "P-Value": f"{t.p_value:.3e}",
                    "Significant (p<0.05)": "Yes" if t.significant_at_05 else "No",
                    "Effect Summary": t.effect_summary,
                }
                for t in eda_results["hypothesis_tests"]
            ]
        )
        ht_start = len(kpi_rows) + 3
        ht_df.to_excel(writer, sheet_name="Executive_Summary", index=False, startrow=ht_start)
        ws1.set_column(2, 5, 28)

        # Sheet 2: Monthly Trend
        monthly = sql_results["monthly_executive_kpis"]
        monthly.to_excel(writer, sheet_name="Monthly_KPIs", index=False)

        # Sheet 3: Cohort Retention Matrix with 3-color conditional formatting
        cohort_piv = sql_results["cohort_retention_matrix"].pivot(
            index="signup_cohort_month", columns="month_offset", values="retention_pct"
        )
        cohort_piv.columns = [f"M{int(c)}" for c in cohort_piv.columns]
        cohort_piv = cohort_piv.reset_index()
        cohort_piv.to_excel(writer, sheet_name="Cohort_Retention", index=False)
        ws_coh = writer.sheets["Cohort_Retention"]
        ws_coh.conditional_format(
            1, 1, len(cohort_piv), len(cohort_piv.columns) - 1,
            {"type": "3_color_scale", "min_color": "#FEE2E2", "mid_color": "#FEF3C7", "max_color": "#10B981"},
        )

        # Remaining analytical sheets
        sheet_map = {
            "Gateway_SLA_Funnel": sql_results["gateway_sla_and_funnel"],
            "Fraud_Ring_Clusters": sql_results["device_ring_clusters"],
            "RFM_Segments": sql_results["rfm_user_segmentation"],
            "Channel_Unit_Economics": sql_results["channel_unit_economics"],
            "Merchant_Risk_Scorecard": sql_results["merchant_risk_scorecard"],
            "Top_ML_Fraud_Alerts": risk_results["top_alerts"],
        }
        for sheet_name, sdf in sheet_map.items():
            sdf.to_excel(writer, sheet_name=sheet_name, index=False)

        # Apply header formatting & column auto-sizing across sheets
        all_sheets = {
            "Monthly_KPIs": monthly,
            "Cohort_Retention": cohort_piv,
            **sheet_map,
        }
        for sname, sdf in all_sheets.items():
            ws = writer.sheets[sname]
            ws.freeze_panes(1, 0)
            for col_idx, col_name in enumerate(sdf.columns):
                ws.write(0, col_idx, col_name, hdr_fmt)
                max_len = max([len(str(col_name))] + [len(str(v)) for v in sdf[col_name].head(40)]) + 4
                col_fmt = inr_fmt if "inr" in col_name else (pct_fmt if "pct" in col_name or "bps" in col_name else int_fmt if sdf[col_name].dtype.kind in "iu" else None)
                ws.set_column(col_idx, col_idx, min(max_len, 38), col_fmt)

    return out_path


def generate_executive_markdown(
    audits: list[Any],
    sql_results: dict[str, pd.DataFrame],
    eda_results: dict[str, Any],
    risk_results: dict[str, Any],
    reports_dir: Path = REPORTS_DIR,
) -> Path:
    """Write a comprehensive executive analytics summary backed strictly by pipeline outputs."""
    ensure_directories()
    k = eda_results["kpis"]
    ht_list = eda_results["hypothesis_tests"]
    rm = risk_results["metrics"]
    opt = rm["optimal_threshold_summary"]
    top_ring_cnt = len(sql_results["device_ring_clusters"])
    vel_df = sql_results["velocity_fraud_bursts"]
    burst_row = vel_df[vel_df["velocity_bucket"] == "Burst (<=2 min)"]
    burst_rate = float(burst_row["settled_fraud_rate_pct"].iloc[0]) if not burst_row.empty else 0.0
    normal_row = vel_df[vel_df["velocity_bucket"] == "Normal (>24h)"]
    normal_rate = float(normal_row["settled_fraud_rate_pct"].iloc[0]) if not normal_row.empty else 0.0

    lines = [
        "# FinPulse Digital Payments Executive Analytics Report",
        "",
        "## 1. Platform Scale & Financial Overview",
        f"- **Total Payment Attempts Analyzed:** {k['total_attempts']:,} ({k['settled_transactions']:,} settled; **{k['auth_conversion_pct']}%** auth conversion)",
        f"- **Settled Gross Merchandise Volume (GMV):** INR {k['settled_gmv_inr']:,.2f}",
        f"- **Gross MDR Revenue:** INR {k['gross_revenue_inr']:,.2f}",
        f"- **Confirmed Settled Fraud Cases:** {k['confirmed_fraud_txns']:,} (**{k['settled_fraud_rate_pct']}%** of settled txns, **{k['fraud_rate_bps']} bps** of GMV)",
        f"- **Net Fraud Loss (Post-Recovery + Dispute Fees):** INR {k['net_fraud_loss_inr']:,.2f} (**{k['chargeback_recovery_rate_pct']}%** recovery rate)",
        f"- **Net Margin After Fraud Loss:** INR {k['net_margin_after_fraud_inr']:,.2f}",
        f"- **Data Quality Quarantine Enforcement:** {k['quarantined_rows']:,} malformed/orphan records isolated from warehouse tables.",
        "",
        "## 2. Key Analytical Findings & Hypothesis Tests",
    ]
    for t in ht_list:
        lines.append(f"- **{t.test_id} ({t.method}):** `stat={t.statistic}`, `p={t.p_value:.3e}` -> {t.effect_summary}")

    lines.extend(
        [
            f"- **Velocity Burst Detection (SQL Window `LAG`):** Transactions occurring within `<= 2 min` of a user's previous payment carry a **{burst_rate:.2f}%** confirmed fraud rate vs. **{normal_rate:.2f}%** for normal cadence (`>24h`).",
            f"- **Multi-Account Device Rings:** Identified **{top_ring_cnt}** high-severity shared device clusters linking 3+ distinct accounts.",
            f"- **Operational SLA Incident Detection:** Rolling 21-day Z-score flagged **{eda_results['n_sla_incident_days']}** gateway latency/timeout anomaly days and **{eda_results['n_gmv_surge_days']}** festival GMV surge days.",
            "",
            "## 3. Out-of-Time Fraud Risk Modeling & Financial ROI",
            f"- **Temporal Split:** Train `{rm['train_rows']:,}` settled txns | Out-of-Time Test `{rm['test_rows']:,}` txns (`{rm['test_period_start']}` to `{rm['test_period_end']}`)",
        ]
    )
    for b in rm["benchmarks"]:
        lines.append(
            f"- **{b['model']}:** ROC-AUC `{b['roc_auc']}`, PR-AUC `{b['pr_auc']}`, Precision@Top5% `{b['precision_at_top5_pct']}%`, Recall@Top5% `{b['recall_at_top5_pct']}%`"
        )
    lines.extend(
        [
            f"- **Optimal Alert Cutoff (`t={opt['threshold']}`):** Captures **{opt['recall_pct']}%** of settled fraud at **{opt['precision_pct']}%** precision (alerting **{opt['alert_rate_pct']}%** of traffic), generating **INR {opt['net_savings_inr']:,.2f}** net savings in the test window after manual review and false-decline friction costs.",
            "",
            "## 4. Data Quality Audit Summary",
            "| Table | Raw Rows | Clean Rows | Duplicates Removed | Imputed | Quarantined |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for a in audits:
        lines.append(f"| `{a.table_name}` | {a.raw_rows:,} | {a.clean_rows:,} | {a.duplicates_removed:,} | {a.nulls_imputed:,} | {a.quarantined_rows:,} |")

    out_path = reports_dir / "executive_summary.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
