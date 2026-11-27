"""Centralized configuration, paths, and FinTech domain parameters."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
WAREHOUSE_DIR = DATA_DIR / "warehouse"
DB_PATH = WAREHOUSE_DIR / "finpulse.db"

SQL_DIR = PROJECT_ROOT / "sql"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
REPORTS_DIR = OUTPUTS_DIR / "reports"


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration for deterministic data generation, ETL, and modeling."""

    seed: int = 42
    n_users: int = 6500
    n_merchants: int = 450
    n_devices: int = 9200
    n_transactions: int = 120000
    start_date: str = "2025-11-01"
    end_date: str = "2026-10-31"
    base_currency: str = "INR"

    # Simulated MDR / Interchange take rates by payment method (in decimal)
    take_rates: dict[str, float] = field(
        default_factory=lambda: {
            "UPI": 0.0045,
            "Debit Card": 0.0095,
            "Credit Card": 0.0215,
            "Wallet": 0.0125,
            "BNPL": 0.0285,
            "NetBanking": 0.0145,
        }
    )

    # FX rates to INR for normalization
    fx_to_inr: dict[str, float] = field(
        default_factory=lambda: {
            "INR": 1.0,
            "USD": 84.5,
            "AED": 23.0,
            "SGD": 63.2,
        }
    )

    # Operational costs for threshold optimization (INR)
    manual_review_cost_inr: float = 180.0
    false_decline_margin_loss_factor: float = 0.035
    chargeback_admin_fee_inr: float = 750.0


DEFAULT_CONFIG = PipelineConfig()


def ensure_directories() -> None:
    """Ensure all required data and output directories exist."""
    for directory in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        WAREHOUSE_DIR,
        FIGURES_DIR,
        REPORTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
