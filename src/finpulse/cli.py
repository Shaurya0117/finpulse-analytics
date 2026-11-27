"""End-to-end CLI orchestrator for the FinPulse Analytics pipeline."""

from __future__ import annotations

import argparse
import sys
import time

from finpulse.config import DEFAULT_CONFIG
from finpulse.data_generator import generate_all_raw_datasets
from finpulse.eda_engine import run_eda_suite
from finpulse.etl import run_etl
from finpulse.reporting import (
    generate_excel_workbook,
    generate_executive_markdown,
    generate_figures,
)
from finpulse.risk_scoring import run_risk_scoring_pipeline
from finpulse.sql_analytics import run_sql_analytics


def run_all() -> None:
    """Execute full data generation, ETL, SQL analytics, EDA, risk modeling, and reporting."""
    t0 = time.perf_counter()
    print("[1/6] Generating synthetic multi-table FinTech raw datasets...")
    counts = generate_all_raw_datasets(DEFAULT_CONFIG)
    print(f"      Generated: {counts}")

    print("[2/6] Running ETL cleaning, quarantine isolation, and SQLite Star Schema load...")
    audits = run_etl(DEFAULT_CONFIG)
    for a in audits:
        print(
            f"      {a.table_name}: raw={a.raw_rows:,} -> clean={a.clean_rows:,} "
            f"(dups={a.duplicates_removed}, imputed={a.nulls_imputed}, quarantined={a.quarantined_rows})"
        )

    print("[3/6] Executing advanced SQL analytics queries...")
    sql_results = run_sql_analytics()
    print(f"      Executed {len(sql_results)} SQL analytical modules.")

    print("[4/6] Running Python/Pandas EDA & SciPy statistical hypothesis tests...")
    eda_results = run_eda_suite()
    k = eda_results["kpis"]
    print(
        f"      Settled GMV: INR {k['settled_gmv_inr']:,.2f} | Fraud: {k['fraud_rate_bps']} bps | "
        f"Auth Conv: {k['auth_conversion_pct']}%"
    )

    print("[5/6] Training out-of-time fraud risk scoring model & optimizing alert threshold...")
    risk_results = run_risk_scoring_pipeline(eda_results["df"], DEFAULT_CONFIG)
    best_m = risk_results["metrics"]["benchmarks"][-1]
    opt = risk_results["metrics"]["optimal_threshold_summary"]
    print(
        f"      {best_m['model']}: ROC-AUC={best_m['roc_auc']}, PR-AUC={best_m['pr_auc']} | "
        f"Optimal Net Savings=INR {opt['net_savings_inr']:,.2f} @ t={opt['threshold']}"
    )

    print("[6/6] Rendering 300 DPI figures, Excel KPI workbook, and Executive Summary...")
    figs = generate_figures(sql_results, eda_results, risk_results)
    xlsx_path = generate_excel_workbook(sql_results, eda_results, risk_results)
    md_path = generate_executive_markdown(audits, sql_results, eda_results, risk_results)

    elapsed = time.perf_counter() - t0
    print(f"Pipeline completed in {elapsed:.2f}s.")
    print(f"  - Figures: {len(figs)} PNGs written to outputs/figures/")
    print(f"  - Workbook: {xlsx_path}")
    print(f"  - Executive Report: {md_path}")


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="FinPulse FinTech Data Analytics Pipeline")
    parser.add_argument(
        "command",
        nargs="?",
        default="run-all",
        choices=["generate", "etl", "sql", "eda", "run-all"],
        help="Pipeline stage to run (default: run-all)",
    )
    args = parser.parse_args(argv)

    if args.command == "generate":
        print(generate_all_raw_datasets(DEFAULT_CONFIG))
    elif args.command == "etl":
        run_etl(DEFAULT_CONFIG)
    elif args.command == "sql":
        run_sql_analytics()
    elif args.command == "eda":
        run_eda_suite()
    else:
        run_all()
    return 0


if __name__ == "__main__":
    sys.exit(main())
