"""Ablation 1: deterministic KYC and SQL velocity rules baseline."""

from __future__ import annotations

import numpy as np
import pandas as pd


def score_rules(df: pd.DataFrame) -> np.ndarray:
    """Return a heuristic risk score in [0, 1] using only SQL rules and hard KYC checks."""
    score = np.zeros(len(df), dtype=np.float32)

    # Compliance / onboarding gaps (India Business/PAN/purpose code)
    in_missing_biz = (df["seller_country"] == "IN") & (df["seller_account_type"] != "BUSINESS")
    in_missing_pan = (df["seller_country"] == "IN") & (df["seller_pan_verified"] == 0)
    in_missing_code = (df["seller_country"] == "IN") & (df["seller_has_purpose_code"] == 0)
    score += np.where(in_missing_biz | in_missing_pan | in_missing_code, 0.42, 0.0)

    # Simple static velocity / spend rules
    score += np.where(df["card_small_tx_1h"] >= 2, 0.45, 0.0)
    score += np.where((df["buyer_new_device"] == 1) & (df["ip_country_mismatch"] == 1), 0.35, 0.0)
    score += np.where(df["amount_vs_buyer_median"] >= 3.0, 0.25, 0.0)
    score += np.where(df["ip_is_vpn_proxy"] == 1, 0.16, 0.0)
    score += np.where(df["device_is_emulator"] == 1, 0.16, 0.0)
    score += np.where(df["buyer_prior_disputes"] >= 2, 0.32, 0.0)
    score += np.where(df["seller_vol_spike_ratio"] >= 4.0, 0.22, 0.0)

    # Classic blunt rule: flags large first-time invoices for new sellers (drives FP fairness gap)
    score += np.where((df["seller_age_days"] < 30.0) & (df["amount_usd"] >= 1000.0), 0.36, 0.0)

    return np.clip(score, 0.0, 1.0)
