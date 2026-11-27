"""Deterministic multi-table FinTech digital payments synthetic data generator.

Generates messy raw datasets across five relational sources (users, merchants,
nested device JSON, payment transactions, and chargeback/fraud investigations)
with realistic FinTech anomalies, fraud rings, velocity bursts, gateway latency
degradation episodes, and cohort retention dynamics.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from finpulse.config import DEFAULT_CONFIG, PipelineConfig, RAW_DATA_DIR, ensure_directories
from finpulse.utils import parse_mixed_dates


def _format_mixed_dates(dates: pd.Series, rng: np.random.Generator, rate: float = 0.14) -> pd.Series:
    """Inject realistic mixed date formats into ISO date strings."""
    formatted = dates.dt.strftime("%Y-%m-%d").astype(object)
    mask_slash = rng.random(len(dates)) < (rate * 0.65)
    mask_text = (~mask_slash) & (rng.random(len(dates)) < (rate * 0.35))
    formatted.loc[mask_slash] = dates.loc[mask_slash].dt.strftime("%d/%m/%Y")
    formatted.loc[mask_text] = dates.loc[mask_text].dt.strftime("%b %d, %Y")
    return formatted


def generate_users(cfg: PipelineConfig, rng: np.random.Generator) -> pd.DataFrame:
    """Generate raw user dimension table with deliberate data quality noise."""
    n = cfg.n_users
    start_ts = pd.Timestamp(cfg.start_date)
    end_ts = pd.Timestamp(cfg.end_date) - pd.Timedelta(days=15)
    total_days = (end_ts - start_ts).days

    # Bias cohorts slightly earlier so multi-month retention curves are deep,
    # while still keeping fresh monthly signups throughout the year.
    cohort_offsets = rng.beta(1.15, 1.45, size=n) * total_days
    signup_dates = start_ts + pd.to_timedelta(cohort_offsets.astype(int), unit="D")

    channels = np.array(["Organic", "Referral", "UPI-Promo", "Paid-Search", "Partner-Bank"])
    channel_probs = np.array([0.26, 0.18, 0.27, 0.17, 0.12])
    user_channels = rng.choice(channels, size=n, p=channel_probs)

    # Partner-Bank & Referral skew higher KYC; UPI-Promo skews Tier-1
    kyc_tiers = np.empty(n, dtype=object)
    for idx, ch in enumerate(user_channels):
        if ch == "Partner-Bank":
            kyc_tiers[idx] = rng.choice(["Tier-1 Basic", "Tier-2 Verified", "Tier-3 Enhanced"], p=[0.12, 0.45, 0.43])
        elif ch == "Referral":
            kyc_tiers[idx] = rng.choice(["Tier-1 Basic", "Tier-2 Verified", "Tier-3 Enhanced"], p=[0.22, 0.50, 0.28])
        elif ch == "UPI-Promo":
            kyc_tiers[idx] = rng.choice(["Tier-1 Basic", "Tier-2 Verified", "Tier-3 Enhanced"], p=[0.62, 0.30, 0.08])
        else:
            kyc_tiers[idx] = rng.choice(["Tier-1 Basic", "Tier-2 Verified", "Tier-3 Enhanced"], p=[0.38, 0.44, 0.18])

    city_tiers = rng.choice(["Tier-1 Metro", "Tier-2 Urban", "Tier-3 Emerging"], size=n, p=[0.46, 0.34, 0.20])
    income_brackets = rng.choice(
        ["<5L", "5L-12L", "12L-25L", "25L+"],
        size=n,
        p=[0.30, 0.38, 0.22, 0.10],
    )
    ages = np.clip(rng.normal(31, 8.5, size=n).round().astype(int), 19, 72)
    credit_scores = np.clip(rng.normal(715, 65, size=n).round().astype(int), 480, 880)

    # Mark ~0.85% users as latent fraud-ring / bad-actor accounts (skewed toward promo/paid signups)
    ring_prob_by_ch = np.where(np.isin(user_channels, ["UPI-Promo", "Paid-Search"]), 0.015, 0.0035)
    is_fraud_ring_actor = rng.random(n) < ring_prob_by_ch

    user_ids = [f"USR_{i:06d}" for i in range(1, n + 1)]
    emails = [f"user{i}@{'mail-verify.in' if i % 7 else 'fintech-demo.com'}" for i in range(1, n + 1)]

    df = pd.DataFrame(
        {
            "user_id": user_ids,
            "signup_date": _format_mixed_dates(pd.Series(signup_dates), rng),
            "acquisition_channel": user_channels,
            "kyc_tier": kyc_tiers,
            "city_tier": city_tiers,
            "income_bracket": income_brackets,
            "age": ages,
            "credit_score": credit_scores,
            "email": emails,
            "_is_ring_actor": is_fraud_ring_actor,
        }
    )

    # Inject realistic raw messiness: casing/whitespace, missing values, invalid ages, duplicates
    noisy_ch = rng.random(n) < 0.08
    df.loc[noisy_ch, "acquisition_channel"] = df.loc[noisy_ch, "acquisition_channel"].apply(
        lambda s: f" {s.lower()} " if rng.random() < 0.5 else s.upper()
    )
    noisy_kyc = rng.random(n) < 0.07
    df.loc[noisy_kyc, "kyc_tier"] = df.loc[noisy_kyc, "kyc_tier"].apply(lambda s: f" {str(s).lower()} ")

    df.loc[rng.random(n) < 0.028, "kyc_tier"] = np.nan
    df.loc[rng.random(n) < 0.024, "city_tier"] = np.nan

    bad_age_mask = rng.random(n) < 0.008
    df.loc[bad_age_mask, "age"] = rng.choice([-4, 0, 132, 199], size=int(bad_age_mask.sum()))
    bad_email_mask = rng.random(n) < 0.01
    df.loc[bad_email_mask, "email"] = "invalid_email_format"

    # Inject ~1.2% duplicate user rows (stale/updated duplicates)
    dup_indices = rng.choice(df.index, size=max(10, int(n * 0.012)), replace=False)
    dups = df.loc[dup_indices].copy()
    df = pd.concat([df, dups], ignore_index=True)

    return df


def generate_merchants(cfg: PipelineConfig, rng: np.random.Generator) -> pd.DataFrame:
    """Generate raw merchant dimension table across FinTech MCC verticals."""
    n = cfg.n_merchants
    mccs = np.array(
        [
            "E-Commerce",
            "Food & Delivery",
            "Utilities & Bills",
            "Travel & Ticketing",
            "Healthcare",
            "Luxury Retail",
            "Gaming & Digital Goods",
            "Crypto & Remittance",
        ]
    )
    mcc_probs = np.array([0.24, 0.20, 0.16, 0.12, 0.09, 0.07, 0.07, 0.05])
    merchant_mccs = rng.choice(mccs, size=n, p=mcc_probs)

    # Risk multiplier & average ticket profile per MCC
    mcc_base_risk = {
        "E-Commerce": 0.014,
        "Food & Delivery": 0.006,
        "Utilities & Bills": 0.004,
        "Travel & Ticketing": 0.022,
        "Healthcare": 0.005,
        "Luxury Retail": 0.028,
        "Gaming & Digital Goods": 0.048,
        "Crypto & Remittance": 0.068,
    }

    countries = rng.choice(["IN", "IN", "IN", "IN", "AE", "SG", "US"], size=n)
    sla_days = np.where(np.isin(merchant_mccs, ["Travel & Ticketing", "Crypto & Remittance"]), 3, rng.choice([1, 2], size=n))
    risk_scores = np.array([mcc_base_risk[m] * rng.uniform(0.7, 1.7) for m in merchant_mccs])

    df = pd.DataFrame(
        {
            "merchant_id": [f"MER_{i:05d}" for i in range(1, n + 1)],
            "merchant_name": [f"{m.split()[0]}_Partner_{i:03d}" for i, m in enumerate(merchant_mccs, start=1)],
            "mcc_category": merchant_mccs,
            "country_code": countries,
            "settlement_sla_days": sla_days.astype(float),
            "baseline_risk_index": np.round(risk_scores, 4),
            "onboard_date": pd.date_range("2024-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
        }
    )

    # Inject minor messiness
    noisy_mcc = rng.random(n) < 0.06
    df.loc[noisy_mcc, "mcc_category"] = df.loc[noisy_mcc, "mcc_category"].apply(lambda s: f" {s.lower()} ")
    df.loc[rng.random(n) < 0.022, "settlement_sla_days"] = np.nan
    return df


def generate_devices(
    cfg: PipelineConfig,
    users_clean_ref: pd.DataFrame,
    rng: np.random.Generator,
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    """Generate nested device records JSON and user->device mapping.

    Includes deliberate shared fraud-ring devices where 4-11 compromised or
    fraud-ring user accounts share a single emulator/VPN fingerprint.
    """
    n_devices = cfg.n_devices
    os_choices = ["Android 14", "Android 13", "iOS 18", "iOS 17", "Windows Web", "macOS Web"]
    os_probs = [0.34, 0.22, 0.18, 0.10, 0.11, 0.05]

    devices: list[dict[str, Any]] = []
    # Reserve first 48 devices as high-risk shared fraud-ring hubs
    n_ring_devices = 48
    for idx in range(1, n_devices + 1):
        dev_id = f"DEV_{idx:06d}"
        is_ring_hub = idx <= n_ring_devices
        is_vpn = bool(rng.random() < (0.85 if is_ring_hub else 0.04))
        is_emulator = bool(rng.random() < (0.78 if is_ring_hub else 0.015))
        asn_risk = float(np.round(rng.uniform(0.68, 0.98) if is_ring_hub else rng.beta(1.4, 8.5), 3))
        os_name = str(rng.choice(os_choices, p=os_probs))

        devices.append(
            {
                "device_id": dev_id,
                "specs": {
                    "os": os_name,
                    "app_version": f"4.{int(rng.integers(1, 9))}.{int(rng.integers(0, 15))}",
                },
                "network": {
                    "ip_subnet": f"103.{int(rng.integers(10, 240))}.{int(rng.integers(0, 255))}.0/24",
                    "is_vpn": is_vpn,
                    "is_emulator": is_emulator,
                    "asn_risk_score": asn_risk,
                },
            }
        )

    # Map users to devices
    user_device_map: dict[str, list[str]] = {}
    ring_dev_ids = [f"DEV_{i:06d}" for i in range(1, n_ring_devices + 1)]
    normal_dev_ids = [f"DEV_{i:06d}" for i in range(n_ring_devices + 1, n_devices + 1)]

    normal_idx = 0
    for uid, is_ring_actor in zip(users_clean_ref["user_id"], users_clean_ref["_is_ring_actor"]):
        if is_ring_actor:
            # Assign 1 ring hub device
            hub = str(rng.choice(ring_dev_ids))
            user_device_map[uid] = [hub]
        else:
            # 1-2 personal devices
            k = 1 if rng.random() < 0.72 else 2
            assigned = []
            for _ in range(k):
                assigned.append(normal_dev_ids[normal_idx % len(normal_dev_ids)])
                normal_idx += 1
            user_device_map[uid] = assigned

    return devices, user_device_map


def generate_transactions_and_chargebacks(
    cfg: PipelineConfig,
    users_df: pd.DataFrame,
    merchants_df: pd.DataFrame,
    devices: list[dict[str, Any]],
    user_device_map: dict[str, list[str]],
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate 120K+ realistic FinTech transactions and linked chargebacks."""
    # Deduplicated reference users with parsed signup dates
    users_ref = users_df.drop_duplicates(subset=["user_id"]).copy()
    users_ref["channel_clean"] = users_ref["acquisition_channel"].astype(str).str.strip().str.lower()
    users_ref["kyc_clean"] = users_ref["kyc_tier"].fillna("Tier-1 Basic").astype(str).str.strip().str.lower()
    users_ref["signup_dt"] = parse_mixed_dates(users_ref["signup_date"])

    n_users = len(users_ref)
    end_dt = pd.Timestamp(cfg.end_date) + pd.Timedelta(hours=23, minutes=59)

    # Channel & KYC retention / transaction frequency weights
    channel_weight_map = {
        "partner-bank": 1.65,
        "referral": 1.40,
        "organic": 1.15,
        "paid-search": 0.90,
        "upi-promo": 0.62,
    }
    kyc_weight_map = {
        "tier-3 enhanced": 1.55,
        "tier-2 verified": 1.15,
        "tier-1 basic": 0.72,
    }

    u_weights = np.array(
        [
            channel_weight_map.get(c, 1.0)
            * kyc_weight_map.get(k, 1.0)
            * (1.05 if r else 1.0)
            * max(0.25, ((end_dt - s).days / 365.0))
            for c, k, r, s in zip(
                users_ref["channel_clean"],
                users_ref["kyc_clean"],
                users_ref["_is_ring_actor"],
                users_ref["signup_dt"],
            )
        ],
        dtype=float,
    )
    u_probs = u_weights / u_weights.sum()

    n_txn = cfg.n_transactions
    sampled_user_idx = rng.choice(n_users, size=n_txn, p=u_probs)

    u_ids = users_ref["user_id"].to_numpy()[sampled_user_idx]
    u_signups = users_ref["signup_dt"].to_numpy()[sampled_user_idx]
    u_channels = users_ref["channel_clean"].to_numpy()[sampled_user_idx]
    u_kyc = users_ref["kyc_clean"].to_numpy()[sampled_user_idx]
    u_ring = users_ref["_is_ring_actor"].to_numpy()[sampled_user_idx]

    # Sample transaction timestamps on or after user signup_dt up to end_dt
    # UPI-Promo users decay quickly (exponential decay toward signup), Partner-Bank stays active!
    signup_series = pd.Series(pd.to_datetime(u_signups))
    max_span_seconds = (pd.Timestamp(end_dt) - signup_series).dt.total_seconds().clip(lower=3600).to_numpy()
    decay_u = np.where(u_channels == "upi-promo", rng.beta(0.65, 2.4, size=n_txn), rng.beta(1.05, 1.15, size=n_txn))
    # Ring actors stay active throughout the year (including Q3/Q4 festive surges)
    decay_u = np.where(u_ring, rng.beta(1.25, 0.90, size=n_txn), decay_u)

    txn_ts = signup_series + pd.to_timedelta((decay_u * max_span_seconds).astype(np.int64), unit="s")

    # Apply realistic hour-of-day distribution (daytime peak; ring actors spike 01:00-04:00)
    hour_probs = np.array(
        [
            0.012, 0.008, 0.006, 0.005, 0.006, 0.010,
            0.022, 0.038, 0.052, 0.062, 0.068, 0.072,
            0.070, 0.065, 0.062, 0.058, 0.055, 0.058,
            0.066, 0.072, 0.068, 0.052, 0.032, 0.021,
        ],
        dtype=float,
    )
    hour_probs /= hour_probs.sum()
    normal_hours = rng.choice(np.arange(24), size=n_txn, p=hour_probs)
    ring_hours = rng.choice([0, 1, 2, 3, 4, 23], size=n_txn, p=[0.12, 0.24, 0.26, 0.20, 0.10, 0.08])
    chosen_hours = np.where(u_ring, ring_hours, normal_hours)
    txn_ts = txn_ts.dt.normalize() + pd.to_timedelta(chosen_hours, unit="h") + pd.to_timedelta(rng.integers(0, 3600, size=n_txn), unit="s")
    # Ensure timestamp >= signup_dt
    txn_ts = pd.Series(np.maximum(txn_ts.to_numpy(), signup_series.to_numpy()))

    # Inject a realistic ~20% festival surge shift into Oct 2026 for non-ring transactions
    fest_mask = (~u_ring) & (txn_ts >= pd.Timestamp("2026-09-15")) & (rng.random(n_txn) < 0.25)
    txn_ts.loc[fest_mask] = pd.Timestamp("2026-10-08") + pd.to_timedelta(rng.integers(0, 22 * 86400, size=int(fest_mask.sum())), unit="s")
    txn_ts = pd.Series(np.maximum(txn_ts.to_numpy(), signup_series.to_numpy())).clip(upper=end_dt)

    # Device mapping
    dev_lookup = {d["device_id"]: d for d in devices}
    txn_devices = np.array([user_device_map[uid][0] if len(user_device_map[uid]) == 1 else user_device_map[uid][int(rng.integers(0, len(user_device_map[uid])))] for uid in u_ids])
    dev_vpn = np.array([dev_lookup[d]["network"]["is_vpn"] for d in txn_devices])
    dev_emu = np.array([dev_lookup[d]["network"]["is_emulator"] for d in txn_devices])
    dev_asn_risk = np.array([dev_lookup[d]["network"]["asn_risk_score"] for d in txn_devices])

    # Merchants (ring actors heavily target Crypto & Remittance, Gaming, Travel)
    merch_clean = merchants_df.copy()
    merch_clean["mcc_clean"] = merch_clean["mcc_category"].astype(str).str.strip().str.lower()
    m_ids = merch_clean["merchant_id"].to_numpy()
    m_mccs = merch_clean["mcc_clean"].to_numpy()
    m_risks = merch_clean["baseline_risk_index"].to_numpy()
    m_countries = merch_clean["country_code"].to_numpy()

    high_risk_merch_mask = np.isin(m_mccs, ["crypto & remittance", "gaming & digital goods", "travel & ticketing"])
    normal_m_weights = np.where(high_risk_merch_mask, 0.7, 1.2)
    ring_m_weights = np.where(high_risk_merch_mask, 5.5, 0.4)

    normal_m_probs = normal_m_weights / normal_m_weights.sum()
    ring_m_probs = ring_m_weights / ring_m_weights.sum()

    m_idx = np.where(
        u_ring,
        rng.choice(len(merch_clean), size=n_txn, p=ring_m_probs),
        rng.choice(len(merch_clean), size=n_txn, p=normal_m_probs),
    )
    txn_merch_ids = m_ids[m_idx]
    txn_mccs = m_mccs[m_idx]
    txn_m_risks = m_risks[m_idx]
    txn_m_countries = m_countries[m_idx]

    # Payment methods & Gateways
    pm_choices = np.array(["UPI", "Debit Card", "Credit Card", "Wallet", "BNPL", "NetBanking"])
    pm_normal_probs = np.array([0.46, 0.18, 0.16, 0.10, 0.05, 0.05])
    pm_ring_probs = np.array([0.15, 0.15, 0.42, 0.10, 0.14, 0.04])
    txn_pm = np.where(
        u_ring,
        rng.choice(pm_choices, size=n_txn, p=pm_ring_probs),
        rng.choice(pm_choices, size=n_txn, p=pm_normal_probs),
    )

    # Gateway routing realistic to method
    txn_gateway = np.empty(n_txn, dtype=object)
    upi_mask = txn_pm == "UPI"
    card_mask = np.isin(txn_pm, ["Credit Card", "Debit Card"])
    other_mask = ~(upi_mask | card_mask)
    txn_gateway[upi_mask] = rng.choice(["NPCI-UPI", "Razorpay-Sim", "PayU-Sim"], size=int(upi_mask.sum()), p=[0.55, 0.28, 0.17])
    txn_gateway[card_mask] = rng.choice(["Stripe-Sim", "Razorpay-Sim", "PayU-Sim"], size=int(card_mask.sum()), p=[0.36, 0.34, 0.30])
    txn_gateway[other_mask] = rng.choice(["Razorpay-Sim", "PayU-Sim"], size=int(other_mask.sum()), p=[0.60, 0.40])

    # Auth methods
    auth_choices = np.array(["Biometric", "3DS2", "OTP", "PIN"])
    txn_auth = np.where(
        txn_pm == "UPI",
        rng.choice(["PIN", "Biometric"], size=n_txn, p=[0.62, 0.38]),
        rng.choice(auth_choices, size=n_txn, p=[0.24, 0.36, 0.32, 0.08]),
    )
    # Fraud rings favor OTP/PIN social engineering over Biometric
    txn_auth = np.where(u_ring & (rng.random(n_txn) < 0.72), rng.choice(["OTP", "PIN"], size=n_txn), txn_auth)

    # Currency & Amount
    txn_currency = np.where(
        (txn_m_countries == "IN") | (txn_pm == "UPI"),
        "INR",
        np.where(txn_m_countries == "US", "USD", np.where(txn_m_countries == "AE", "AED", "SGD")),
    )
    # Ticket size in INR-equivalent lognormal distribution scaled by MCC
    mcc_ticket_scale = {
        "food & delivery": 480,
        "utilities & bills": 1350,
        "healthcare": 2400,
        "e-commerce": 2200,
        "gaming & digital goods": 1950,
        "travel & ticketing": 6800,
        "luxury retail": 12500,
        "crypto & remittance": 9500,
    }
    base_scale = np.array([mcc_ticket_scale[m] for m in txn_mccs], dtype=float)
    amt_inr = base_scale * np.exp(rng.normal(0.0, 0.68, size=n_txn))
    amt_inr = np.where(u_ring, amt_inr * rng.uniform(1.15, 1.85, size=n_txn), amt_inr)
    amt_inr = np.round(np.clip(amt_inr, 45.0, 280000.0), 2)

    fx_divisor = np.array([cfg.fx_to_inr[c] for c in txn_currency], dtype=float)
    raw_amount = np.round(amt_inr / fx_divisor, 2)

    # Gateway latency (ms) with Oct 2026 PayU-Sim degradation incident!
    oct_degradation = (
        (txn_gateway == "PayU-Sim")
        & (txn_ts >= pd.Timestamp("2026-10-05"))
        & (txn_ts <= pd.Timestamp("2026-10-22"))
    )
    base_latency = np.where(txn_gateway == "NPCI-UPI", 310, np.where(txn_gateway == "Razorpay-Sim", 420, np.where(txn_gateway == "Stripe-Sim", 470, 560)))
    latency_ms = np.clip(rng.gamma(shape=3.2, scale=base_latency / 3.2, size=n_txn), 85, 9500)
    latency_ms = np.where(oct_degradation, latency_ms * rng.uniform(2.1, 4.4, size=n_txn), latency_ms)
    latency_ms = np.round(latency_ms).astype(int)

    # Compute latent fraud probability (used for realistic pre-auth risk decline + post-settlement chargebacks)
    account_age_days = np.maximum(0.0, (txn_ts - signup_series).dt.total_seconds().to_numpy() / 86400.0)
    is_night = np.isin(txn_ts.dt.hour.to_numpy(), [0, 1, 2, 3, 4])
    is_cross_border = txn_currency != "INR"
    weak_auth = np.isin(txn_auth, ["OTP", "PIN"])

    logit = (
        -8.35
        + 3.55 * u_ring.astype(float)
        + 1.35 * dev_vpn.astype(float)
        + 1.65 * dev_emu.astype(float)
        + 1.10 * dev_asn_risk
        + 0.85 * is_night.astype(float)
        + 0.75 * is_cross_border.astype(float)
        + 0.65 * weak_auth.astype(float)
        + 0.55 * (account_age_days < 7).astype(float)
        + 0.45 * (amt_inr > 18000).astype(float)
        + 7.5 * txn_m_risks
    )
    fraud_prob = 1.0 / (1.0 + np.exp(-logit))
    is_true_fraud = rng.random(n_txn) < fraud_prob

    # Transaction Status generation (SUCCESS, TIMEOUT, FAILED_AUTH, FAILED_INSUFFICIENT_FUNDS, DECLINED_RISK)
    status = np.full(n_txn, "SUCCESS", dtype=object)

    # Pre-auth rule engine catches ~26% of true fraud + tiny 0.4% false positives
    preauth_decline = (is_true_fraud & (rng.random(n_txn) < 0.26)) | ((~is_true_fraud) & (dev_asn_risk > 0.72) & (rng.random(n_txn) < 0.14)) | (rng.random(n_txn) < 0.004)
    timeout_fail = (~preauth_decline) & ((latency_ms > 2400) & (rng.random(n_txn) < 0.58) | (rng.random(n_txn) < 0.012))
    auth_fail = (~preauth_decline) & (~timeout_fail) & (
        ((txn_auth == "3DS2") & (rng.random(n_txn) < 0.028))
        | ((txn_auth == "OTP") & (rng.random(n_txn) < 0.036))
        | (rng.random(n_txn) < 0.012)
    )
    funds_fail = (~preauth_decline) & (~timeout_fail) & (~auth_fail) & (rng.random(n_txn) < 0.024)

    status[preauth_decline] = "DECLINED_RISK"
    status[timeout_fail] = "TIMEOUT"
    status[auth_fail] = "FAILED_AUTH"
    status[funds_fail] = "FAILED_INSUFFICIENT_FUNDS"

    # Sort chronologically before assigning TXN IDs and velocity bursts
    order = np.argsort(txn_ts.to_numpy())
    txn_ids = [f"TXN_{i:07d}" for i in range(1, n_txn + 1)]

    df_txn = pd.DataFrame(
        {
            "txn_id": txn_ids,
            "user_id": u_ids[order],
            "merchant_id": txn_merch_ids[order],
            "device_id": txn_devices[order],
            "txn_timestamp": txn_ts.iloc[order].dt.strftime("%Y-%m-%d %H:%M:%S").to_numpy(),
            "payment_method": txn_pm[order],
            "gateway": txn_gateway[order],
            "auth_method": txn_auth[order],
            "currency": txn_currency[order],
            "amount": raw_amount[order],
            "status": status[order],
            "latency_ms": latency_ms[order],
            "_amt_inr": amt_inr[order],
            "_is_true_fraud": is_true_fraud[order],
            "_u_channel": u_channels[order],
            "_days_since_signup": account_age_days[order],
        }
    )

    # Simulate realistic early checkout friction churn: ~45% of users experiencing >=2 Week-1
    # payment failures churn and abandon transactions after Day 14.
    w1_fail_counts = (
        df_txn[(df_txn["_days_since_signup"] <= 7) & (df_txn["status"] != "SUCCESS")]
        .groupby("user_id")
        .size()
    )
    frustrated_users = w1_fail_counts[w1_fail_counts >= 2].index.to_numpy()
    if len(frustrated_users) > 0:
        churned_mask = rng.random(len(frustrated_users)) < 0.48
        churned_users = set(frustrated_users[churned_mask])
        keep_mask = ~(df_txn["user_id"].isin(churned_users) & (df_txn["_days_since_signup"] > 14))
        df_txn = df_txn.loc[keep_mask].reset_index(drop=True)

    # Inject explicit velocity bursts for ring-actor transactions (rapid retries within 25-110s)
    ring_settled = df_txn[df_txn["_is_true_fraud"] & (df_txn["status"] == "SUCCESS")].head(220).copy()
    if not ring_settled.empty:
        burst_rows = ring_settled.copy()
        burst_rows["txn_id"] = [f"TXN_{n_txn + i:07d}" for i in range(1, len(burst_rows) + 1)]
        burst_ts = pd.to_datetime(burst_rows["txn_timestamp"]) + pd.to_timedelta(rng.integers(25, 110, size=len(burst_rows)), unit="s")
        burst_rows["txn_timestamp"] = burst_ts.dt.strftime("%Y-%m-%d %H:%M:%S")
        burst_rows["amount"] = np.round(burst_rows["amount"] * rng.uniform(0.85, 1.35, size=len(burst_rows)), 2)
        burst_rows["_amt_inr"] = np.round(burst_rows["_amt_inr"] * rng.uniform(0.85, 1.35, size=len(burst_rows)), 2)
        df_txn = pd.concat([df_txn, burst_rows], ignore_index=True)

    # Build raw_chargebacks.csv BEFORE injecting corrupt/duplicate rows
    settled_mask = df_txn["status"] == "SUCCESS"
    settled_fraud = df_txn[settled_mask & df_txn["_is_true_fraud"]].copy()
    # ~84% of settled fraud triggers a chargeback / confirmed fraud investigation; ~0.25% friendly fraud on legit txns
    cb_fraud = settled_fraud.sample(frac=0.84, random_state=cfg.seed)
    legit_settled = df_txn[settled_mask & (~df_txn["_is_true_fraud"])]
    cb_friendly = legit_settled.sample(frac=0.0025, random_state=cfg.seed + 1)

    cb_fraud["dispute_type"] = np.where(rng.random(len(cb_fraud)) < 0.72, "Chargeback", "Fraud Ops Investigation")
    cb_fraud["reason_code"] = rng.choice(
        ["Account Takeover", "Unrecognized Transaction", "Duplicate Charge"],
        size=len(cb_fraud),
        p=[0.46, 0.44, 0.10],
    )
    cb_fraud["is_confirmed_fraud"] = 1
    cb_fraud["dispute_status"] = rng.choice(["Lost", "Won", "Confirmed Fraud", "Pending"], size=len(cb_fraud), p=[0.46, 0.24, 0.22, 0.08])
    cb_fraud["recovery_amount_inr"] = np.where(
        cb_fraud["dispute_status"] == "Won",
        cb_fraud["_amt_inr"],
        np.where(cb_fraud["dispute_status"] == "Lost", np.round(cb_fraud["_amt_inr"] * rng.uniform(0.05, 0.25, size=len(cb_fraud)), 2), 0.0),
    )

    cb_friendly["dispute_type"] = "Chargeback"
    cb_friendly["reason_code"] = rng.choice(["Friendly Fraud", "Merchant Non-Delivery"], size=len(cb_friendly), p=[0.65, 0.35])
    cb_friendly["is_confirmed_fraud"] = 0
    cb_friendly["dispute_status"] = rng.choice(["Won", "Lost", "Pending"], size=len(cb_friendly), p=[0.58, 0.30, 0.12])
    cb_friendly["recovery_amount_inr"] = np.where(
        cb_friendly["dispute_status"] == "Won",
        cb_friendly["_amt_inr"],
        0.0,
    )

    cb_all = pd.concat([cb_fraud, cb_friendly], ignore_index=True)
    filed_lag_days = rng.integers(5, 42, size=len(cb_all))
    filed_dt = pd.to_datetime(cb_all["txn_timestamp"]) + pd.to_timedelta(filed_lag_days, unit="D")
    filed_dt = filed_dt.clip(upper=pd.Timestamp(cfg.end_date) + pd.Timedelta(days=15))

    df_chargebacks = pd.DataFrame(
        {
            "dispute_id": [f"DSP_{i:06d}" for i in range(1, len(cb_all) + 1)],
            "txn_id": cb_all["txn_id"].to_numpy(),
            "filed_date": filed_dt.dt.strftime("%Y-%m-%d").to_numpy(),
            "dispute_type": cb_all["dispute_type"].to_numpy(),
            "reason_code": cb_all["reason_code"].to_numpy(),
            "dispute_status": cb_all["dispute_status"].to_numpy(),
            "is_confirmed_fraud": cb_all["is_confirmed_fraud"].to_numpy(),
            "recovery_amount_inr": cb_all["recovery_amount_inr"].to_numpy(),
            "admin_fee_inr": np.where(cb_all["dispute_type"] == "Chargeback", cfg.chargeback_admin_fee_inr, 0.0),
        }
    )

    # Strip internal simulation columns from raw_transactions before injecting raw noise
    raw_txn = df_txn.drop(columns=["_amt_inr", "_is_true_fraud", "_u_channel", "_days_since_signup"]).copy()

    # Inject raw anomalies:
    # 1) ~1.2% duplicate idempotency rows
    dup_txn = raw_txn.sample(n=int(len(raw_txn) * 0.012), random_state=cfg.seed + 2)
    # 2) ~0.4% corrupted rows (negative amount, missing user_id, invalid currency, invalid timestamp)
    corrupt_rows = raw_txn.sample(n=int(len(raw_txn) * 0.004), random_state=cfg.seed + 3).copy()
    n_c = len(corrupt_rows)
    corrupt_rows["txn_id"] = [f"TXN_ERR_{i:05d}" for i in range(1, n_c + 1)]
    q1 = n_c // 4
    corrupt_rows.iloc[:q1, corrupt_rows.columns.get_loc("amount")] = -150.0
    corrupt_rows.iloc[q1 : 2 * q1, corrupt_rows.columns.get_loc("user_id")] = np.nan
    corrupt_rows.iloc[2 * q1 : 3 * q1, corrupt_rows.columns.get_loc("currency")] = "XXX"
    corrupt_rows.iloc[3 * q1 :, corrupt_rows.columns.get_loc("txn_timestamp")] = "BAD_TIMESTAMP"

    # 3) Mixed timestamp formatting on ~8% of valid rows
    mixed_ts_mask = rng.random(len(raw_txn)) < 0.08
    parsed_valid_ts = pd.to_datetime(raw_txn.loc[mixed_ts_mask, "txn_timestamp"])
    raw_txn.loc[mixed_ts_mask, "txn_timestamp"] = parsed_valid_ts.dt.strftime("%d-%m-%Y %H:%M:%S")

    raw_txn = pd.concat([raw_txn, dup_txn, corrupt_rows], ignore_index=True)
    # Shuffle rows to mimic out-of-order ingestion logs
    raw_txn = raw_txn.sample(frac=1.0, random_state=cfg.seed + 4).reset_index(drop=True)

    return raw_txn, df_chargebacks


def generate_all_raw_datasets(
    cfg: PipelineConfig = DEFAULT_CONFIG,
    output_dir: Path = RAW_DATA_DIR,
) -> dict[str, int]:
    """Generate and persist all 5 raw FinTech datasets under data/raw/."""
    ensure_directories()
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)

    raw_users = generate_users(cfg, rng)
    users_clean_ref = raw_users.drop_duplicates(subset=["user_id"]).copy()
    raw_merchants = generate_merchants(cfg, rng)
    devices_json, user_device_map = generate_devices(cfg, users_clean_ref, rng)
    raw_txn, raw_chargebacks = generate_transactions_and_chargebacks(
        cfg, raw_users, raw_merchants, devices_json, user_device_map, rng
    )

    # Drop internal simulation helper column from exported raw_users.csv
    raw_users_export = raw_users.drop(columns=["_is_ring_actor"])

    raw_users_export.to_csv(output_dir / "raw_users.csv", index=False)
    raw_merchants.to_csv(output_dir / "raw_merchants.csv", index=False)
    with open(output_dir / "raw_devices.json", "w", encoding="utf-8") as f:
        json.dump(devices_json, f, indent=2)
    raw_txn.to_csv(output_dir / "raw_transactions.csv", index=False)
    raw_chargebacks.to_csv(output_dir / "raw_chargebacks.csv", index=False)

    return {
        "raw_users": len(raw_users_export),
        "raw_merchants": len(raw_merchants),
        "raw_devices": len(devices_json),
        "raw_transactions": len(raw_txn),
        "raw_chargebacks": len(raw_chargebacks),
    }
