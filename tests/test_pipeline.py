"""End-to-end unit and integration tests for the FinPulse Analytics pipeline."""

from __future__ import annotations

import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from finpulse.config import PipelineConfig  # noqa: E402
from finpulse.data_generator import generate_all_raw_datasets  # noqa: E402
from finpulse.eda_engine import run_eda_suite  # noqa: E402
from finpulse.etl import run_etl  # noqa: E402
from finpulse.reporting import (  # noqa: E402
    generate_excel_workbook,
    generate_executive_markdown,
    generate_figures,
)
from finpulse.risk_scoring import engineer_temporal_features, run_risk_scoring_pipeline  # noqa: E402
from finpulse.sql_analytics import run_sql_analytics  # noqa: E402


class TestFinPulsePipeline(unittest.TestCase):
    """Integration test suite executed on an isolated scaled-down synthetic warehouse."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        root = Path(cls._tmp.name)
        cls.raw_dir = root / "raw"
        cls.proc_dir = root / "processed"
        cls.db_path = root / "warehouse" / "finpulse_test.db"
        cls.reports_dir = root / "reports"
        cls.figures_dir = root / "figures"
        cls.figures_dir.mkdir(parents=True, exist_ok=True)

        cls.cfg = PipelineConfig(
            seed=101,
            n_users=450,
            n_merchants=45,
            n_devices=650,
            n_transactions=8000,
        )
        cls.gen_counts = generate_all_raw_datasets(cls.cfg, output_dir=cls.raw_dir)
        cls.audits = run_etl(
            cfg=cls.cfg,
            raw_dir=cls.raw_dir,
            processed_dir=cls.proc_dir,
            db_path=cls.db_path,
            reports_dir=cls.reports_dir,
        )
        cls.sql_results = run_sql_analytics(
            db_path=cls.db_path,
            reports_dir=cls.reports_dir,
            export_csv=True,
        )
        cls.eda_results = run_eda_suite(
            db_path=cls.db_path,
            reports_dir=cls.reports_dir,
        )
        cls.risk_results = run_risk_scoring_pipeline(
            cls.eda_results["df"],
            cfg=cls.cfg,
            reports_dir=cls.reports_dir,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_raw_generation_counts(self) -> None:
        self.assertGreaterEqual(self.gen_counts["raw_transactions"], self.cfg.n_transactions)
        self.assertGreater(self.gen_counts["raw_users"], self.cfg.n_users)  # Includes injected duplicates
        self.assertEqual(self.gen_counts["raw_merchants"], self.cfg.n_merchants)

    def test_etl_quarantine_and_foreign_key_integrity(self) -> None:
        txn_audit = next(a for a in self.audits if a.table_name == "fact_transactions")
        self.assertGreater(txn_audit.duplicates_removed, 0)
        self.assertGreater(txn_audit.quarantined_rows, 0)

        with closing(sqlite3.connect(self.db_path)) as conn:
            fk_violations = conn.execute("PRAGMA foreign_key_check;").fetchall()
            self.assertEqual(fk_violations, [])

            bad_amts = conn.execute("SELECT COUNT(*) FROM fact_transactions WHERE amount_inr <= 0;").fetchone()[0]
            self.assertEqual(bad_amts, 0)

            null_users = conn.execute("SELECT COUNT(*) FROM dim_users WHERE age < 18 OR age > 100;").fetchone()[0]
            self.assertEqual(null_users, 0)

    def test_sql_analytics_invariants(self) -> None:
        self.assertEqual(len(self.sql_results), 8)
        monthly = self.sql_results["monthly_executive_kpis"]
        self.assertFalse(monthly.empty)
        self.assertTrue((monthly["auth_conversion_pct"] > 0).all())
        self.assertTrue((monthly["auth_conversion_pct"] <= 100).all())

        cohort = self.sql_results["cohort_retention_matrix"]
        self.assertTrue(((cohort["retention_pct"] >= 0) & (cohort["retention_pct"] <= 100)).all())

        rings = self.sql_results["device_ring_clusters"]
        if not rings.empty:
            self.assertTrue((rings["linked_users"] >= 3).all())

    def test_eda_hypothesis_tests_and_kpis(self) -> None:
        kpis = self.eda_results["kpis"]
        self.assertGreater(kpis["settled_gmv_inr"], 0)
        self.assertGreater(kpis["confirmed_fraud_txns"], 0)
        tests = self.eda_results["hypothesis_tests"]
        self.assertEqual(len(tests), 5)
        for t in tests:
            self.assertGreaterEqual(t.p_value, 0.0)
            self.assertLessEqual(t.p_value, 1.0)

    def test_temporal_features_and_risk_model(self) -> None:
        featured = engineer_temporal_features(self.eda_results["df"])
        self.assertTrue(featured["txn_timestamp"].is_monotonic_increasing)
        self.assertTrue(((featured["composite_rule_score"] >= 0) & (featured["composite_rule_score"] <= 100)).all())
        self.assertTrue((featured["device_cum_distinct_users"] >= 1).all())

        benchmarks = self.risk_results["metrics"]["benchmarks"]
        hgb = next(b for b in benchmarks if "HistGradient" in b["model"])
        self.assertGreater(hgb["roc_auc"], 0.75)
        self.assertFalse(self.risk_results["threshold_curve"].empty)
        self.assertFalse(self.risk_results["top_alerts"].empty)

    def test_reporting_outputs_and_date_bounds(self) -> None:
        df = self.eda_results["df"]
        self.assertGreaterEqual(df["txn_date"].min(), pd.Timestamp(self.cfg.start_date))
        self.assertLessEqual(df["txn_date"].max(), pd.Timestamp(self.cfg.end_date))

        figs = generate_figures(
            self.sql_results, self.eda_results, self.risk_results, figures_dir=self.figures_dir
        )
        self.assertEqual(len(figs), 6)
        for p in figs:
            self.assertTrue(p.exists())
            self.assertGreater(p.stat().st_size, 5000)

        xlsx = generate_excel_workbook(
            self.sql_results, self.eda_results, self.risk_results, reports_dir=self.reports_dir
        )
        md = generate_executive_markdown(
            self.audits, self.sql_results, self.eda_results, self.risk_results, reports_dir=self.reports_dir
        )
        self.assertTrue(xlsx.exists())
        self.assertTrue(md.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
