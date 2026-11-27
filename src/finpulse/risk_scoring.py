"""Leakage-free temporal feature engineering, rule-based risk scoring,
ML fraud detection benchmark, and financial threshold optimization.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from finpulse.config import DEFAULT_CONFIG, PipelineConfig, REPORTS_DIR, ensure_directories

HIGH_RISK_MCCS = {"Crypto & Remittance", "Gaming & Digital Goods", "Travel & Ticketing"}


def engineer_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer zero-leakage chronological behavioral & graph features on settled transactions."""
    settled = df[df["is_success"] == 1].copy()
    settled = settled.sort_values(["txn_timestamp", "txn_id"]).reset_index(drop=True)

    # Prior user transaction count & inter-transaction velocity
    settled["user_prev_txn_cnt"] = settled.groupby("user_id").cumcount()
    settled["seconds_since_prev_txn"] = (
        settled.groupby("user_id")["txn_timestamp"].diff().dt.total_seconds().fillna(999999.0).clip(lower=0.0)
    )
    settled["is_velocity_burst_2m"] = (settled["seconds_since_prev_txn"] <= 120.0).astype(int)

    # Expanding user average amount prior to current transaction
    prior_sum = settled.groupby("user_id")["amount_inr"].cumsum() - settled["amount_inr"]
    prior_mean = np.where(settled["user_prev_txn_cnt"] > 0, prior_sum / settled["user_prev_txn_cnt"], settled["amount_inr"])
    settled["amount_vs_user_avg_ratio"] = (settled["amount_inr"] / np.maximum(prior_mean, 100.0)).clip(upper=20.0)

    # Expanding count of distinct users sharing the same device up to current transaction
    settled["_is_first_dev_user_pair"] = (~settled.duplicated(subset=["device_id", "user_id"], keep="first")).astype(int)
    settled["device_cum_distinct_users"] = settled.groupby("device_id")["_is_first_dev_user_pair"].cumsum()

    # Contextual risk flags
    settled["log_amount_inr"] = np.log1p(settled["amount_inr"])
    settled["is_night_hour"] = settled["txn_hour"].isin([0, 1, 2, 3, 4]).astype(int)
    settled["is_cross_border"] = (settled["currency"] != "INR").astype(int)
    settled["is_weak_auth"] = settled["auth_method"].isin(["OTP", "PIN"]).astype(int)
    settled["is_new_account_7d"] = (settled["account_age_days"] < 7).astype(int)
    settled["is_high_risk_mcc"] = settled["mcc_category"].isin(HIGH_RISK_MCCS).astype(int)

    # Interpretable composite rule-based risk score (0 to 100)
    rule_score = (
        22.0 * (settled["device_cum_distinct_users"] >= 3).astype(float)
        + 16.0 * settled["is_velocity_burst_2m"]
        + 15.0 * settled["is_emulator"]
        + 12.0 * settled["is_vpn"]
        + 10.0 * (settled["asn_risk_score"] >= 0.65).astype(float)
        + 8.0 * settled["is_night_hour"]
        + 7.0 * settled["is_cross_border"]
        + 6.0 * settled["is_weak_auth"]
        + 4.0 * settled["is_high_risk_mcc"]
    )
    settled["composite_rule_score"] = np.clip(rule_score, 0.0, 100.0)

    return settled.drop(columns=["_is_first_dev_user_pair"])


def evaluate_threshold_savings(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    amounts_inr: np.ndarray,
    cfg: PipelineConfig = DEFAULT_CONFIG,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute net fraud savings across probability alert thresholds."""
    thresholds = np.round(np.linspace(0.05, 0.95, 37), 3)
    rows = []
    for t in thresholds:
        flagged = y_prob >= t
        tp_mask = flagged & (y_true == 1)
        fp_mask = flagged & (y_true == 0)

        tp = int(tp_mask.sum())
        fp = int(fp_mask.sum())
        fn = int((~flagged & (y_true == 1)).sum())

        prevented_loss_inr = float(amounts_inr[tp_mask].sum())
        fp_friction_cost_inr = float(
            fp * cfg.manual_review_cost_inr
            + (amounts_inr[fp_mask].sum() * cfg.false_decline_margin_loss_factor)
        )
        net_savings_inr = prevented_loss_inr - fp_friction_cost_inr
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)

        rows.append(
            {
                "threshold": float(t),
                "alert_rate_pct": round(100.0 * flagged.mean(), 2),
                "precision_pct": round(100.0 * precision, 2),
                "recall_pct": round(100.0 * recall, 2),
                "true_positives": tp,
                "false_positives": fp,
                "prevented_loss_inr": round(prevented_loss_inr, 2),
                "fp_friction_cost_inr": round(fp_friction_cost_inr, 2),
                "net_savings_inr": round(net_savings_inr, 2),
            }
        )

    curve_df = pd.DataFrame(rows)
    best_row = curve_df.loc[curve_df["net_savings_inr"].idxmax()].to_dict()
    return curve_df, best_row


def run_risk_scoring_pipeline(
    df: pd.DataFrame,
    cfg: PipelineConfig = DEFAULT_CONFIG,
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, Any]:
    """Train & evaluate out-of-time fraud scoring models and export operational outputs."""
    ensure_directories()
    featured = engineer_temporal_features(df)

    numeric_features = [
        "log_amount_inr",
        "amount_vs_user_avg_ratio",
        "user_prev_txn_cnt",
        "seconds_since_prev_txn",
        "is_velocity_burst_2m",
        "device_cum_distinct_users",
        "is_night_hour",
        "is_cross_border",
        "is_weak_auth",
        "is_new_account_7d",
        "is_high_risk_mcc",
        "account_age_days",
        "is_vpn",
        "is_emulator",
        "asn_risk_score",
        "baseline_risk_index",
        "credit_score",
    ]
    categorical_features = ["payment_method", "auth_method", "mcc_category", "kyc_tier", "acquisition_channel"]

    # Strict chronological 75% train / 25% out-of-time test split
    split_idx = int(len(featured) * 0.75)
    train_df = featured.iloc[:split_idx].copy()
    test_df = featured.iloc[split_idx:].copy()

    X_train = train_df[numeric_features + categorical_features]
    y_train = train_df["is_confirmed_fraud"].to_numpy()
    X_test = test_df[numeric_features + categorical_features]
    y_test = test_df["is_confirmed_fraud"].to_numpy()

    preprocessor_lr = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
        ]
    )
    lr_pipe = Pipeline(
        [
            ("prep", preprocessor_lr),
            ("clf", LogisticRegression(max_iter=600, class_weight={0: 1.0, 1: 4.0}, random_state=cfg.seed)),
        ]
    )

    preprocessor_hgb = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
        ]
    )
    hgb_pipe = Pipeline(
        [
            ("prep", preprocessor_hgb),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_depth=6,
                    learning_rate=0.06,
                    max_iter=180,
                    class_weight={0: 1.0, 1: 4.0},
                    random_state=cfg.seed,
                ),
            ),
        ]
    )

    lr_pipe.fit(X_train, y_train)
    hgb_pipe.fit(X_train, y_train)

    lr_probs = lr_pipe.predict_proba(X_test)[:, 1]
    hgb_probs = hgb_pipe.predict_proba(X_test)[:, 1]
    rule_probs = (test_df["composite_rule_score"] / 100.0).to_numpy()

    def _model_eval(probs: np.ndarray, name: str) -> dict[str, Any]:
        roc_auc = float(roc_auc_score(y_test, probs))
        pr_auc = float(average_precision_score(y_test, probs))
        top5_cutoff = np.percentile(probs, 95)
        top5_mask = probs >= top5_cutoff
        precision_at_5 = float(y_test[top5_mask].mean() * 100.0)
        recall_at_5 = float(y_test[top5_mask].sum() / max(y_test.sum(), 1) * 100.0)
        return {
            "model": name,
            "roc_auc": round(roc_auc, 4),
            "pr_auc": round(pr_auc, 4),
            "precision_at_top5_pct": round(precision_at_5, 2),
            "recall_at_top5_pct": round(recall_at_5, 2),
        }

    model_benchmarks = [
        _model_eval(rule_probs, "Rule-Based Heuristic"),
        _model_eval(lr_probs, "Logistic Regression"),
        _model_eval(hgb_probs, "HistGradientBoosting"),
    ]

    # Select winning model for operational savings curve & alert queue
    best_model_name = max(model_benchmarks, key=lambda m: m["pr_auc"])["model"]
    best_probs = hgb_probs if "HistGradient" in best_model_name else lr_probs

    curve_df, optimal_threshold = evaluate_threshold_savings(
        y_true=y_test,
        y_prob=best_probs,
        amounts_inr=test_df["amount_inr"].to_numpy(),
        cfg=cfg,
    )

    # Permutation importance on out-of-time test subset for crisp feature explainability
    sample_n = min(6000, len(X_test))
    perm = permutation_importance(
        hgb_pipe,
        X_test.iloc[:sample_n],
        y_test[:sample_n],
        n_repeats=5,
        scoring="average_precision",
        random_state=cfg.seed,
    )
    feat_names = numeric_features + categorical_features
    importance_df = (
        pd.DataFrame(
            {
                "feature": feat_names,
                "importance_mean": np.round(perm.importances_mean, 5),
                "importance_std": np.round(perm.importances_std, 5),
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )

    # Top 25 flagged alerts from out-of-time test window
    test_df["ml_fraud_probability"] = np.round(best_probs, 4)
    alerts_df = (
        test_df.sort_values(["ml_fraud_probability", "amount_inr"], ascending=False)
        .head(25)[
            [
                "txn_id",
                "txn_timestamp",
                "user_id",
                "device_id",
                "mcc_category",
                "payment_method",
                "auth_method",
                "amount_inr",
                "device_cum_distinct_users",
                "is_velocity_burst_2m",
                "is_vpn",
                "is_emulator",
                "composite_rule_score",
                "ml_fraud_probability",
                "is_confirmed_fraud",
            ]
        ]
        .reset_index(drop=True)
    )

    # PR & ROC curve coordinates for visualization
    pr_curves = {}
    roc_curves = {}
    for label, p in [("Rule Heuristic", rule_probs), ("Logistic Regression", lr_probs), ("HistGradientBoosting", hgb_probs)]:
        prec, rec, _ = precision_recall_curve(y_test, p)
        fpr, tpr, _ = roc_curve(y_test, p)
        pr_curves[label] = {"precision": prec, "recall": rec}
        roc_curves[label] = {"fpr": fpr, "tpr": tpr}

    metrics_payload = {
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "test_period_start": str(test_df["txn_date"].min().date()),
        "test_period_end": str(test_df["txn_date"].max().date()),
        "test_fraud_rate_pct": round(float(y_test.mean() * 100.0), 3),
        "benchmarks": model_benchmarks,
        "winning_model": best_model_name,
        "optimal_threshold_summary": optimal_threshold,
    }

    with open(reports_dir / "risk_model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)
    curve_df.to_csv(reports_dir / "risk_threshold_curve.csv", index=False)
    importance_df.to_csv(reports_dir / "risk_feature_importance.csv", index=False)
    alerts_df.to_csv(reports_dir / "top_flagged_alerts.csv", index=False)

    return {
        "metrics": metrics_payload,
        "threshold_curve": curve_df,
        "feature_importance": importance_df,
        "top_alerts": alerts_df,
        "pr_curves": pr_curves,
        "roc_curves": roc_curves,
        "scored_test_df": test_df,
    }
