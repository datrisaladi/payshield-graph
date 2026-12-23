"""SQLite feature loader and leakage-safe chronological splitting."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from payshield.config import DB_PATH, FEATURES_SQL, NUMERIC_FEATURES, TRAIN_FRAC, VAL_FRAC

KYC_LEVEL_MAP = {"PENDING": 0.0, "LITE_KYC": 1.0, "FULL_KYC": 2.0}


@dataclass
class SplitBundle:
    df: pd.DataFrame
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    train_cutoff_ts: int
    val_cutoff_ts: int
    delayed_label_mask: np.ndarray  # True where train label was confirmed by train_cutoff_ts


def load_sql_features(db_path: Path = DB_PATH) -> pd.DataFrame:
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found at {db_path}. Run `payshield generate` first.")
    with sqlite3.connect(str(db_path)) as conn:
        return query_features(conn)


def query_features(conn: sqlite3.Connection, min_ts: int = 0) -> pd.DataFrame:
    """Build model features for payments at or after `min_ts` (history before it is still used)."""
    query = FEATURES_SQL.read_text(encoding="utf-8")
    df = pd.read_sql_query(query, conn, params={"min_ts": int(min_ts)})

    # Derived numeric features computed strictly from point-in-time SQL columns
    df["log_amount"] = np.log1p(df["amount_usd"].clip(lower=0.0))
    df["seller_is_india"] = (df["seller_country"] == "IN").astype(float)
    df["seller_is_business"] = (df["seller_account_type"] == "BUSINESS").astype(float)
    df["seller_kyc_level"] = df["seller_kyc_status"].map(KYC_LEVEL_MAP).fillna(0.0)
    df["buyer_is_guest"] = (df["buyer_account_type"] == "GUEST").astype(float)

    base_vol = np.maximum(df["seller_avg_daily_vol_30d"], df["seller_typical_daily_vol"].clip(lower=25.0))
    df["seller_vol_spike_ratio"] = np.clip((df["seller_vol_24h"] + df["amount_usd"]) / np.maximum(base_vol, 25.0), 0.0, 40.0)
    df["buyer_dispute_rate"] = df["buyer_prior_disputes"] / np.maximum(df["buyer_prior_tx_count"], 1.0)
    df["seller_chargeback_rate"] = df["seller_prior_chargebacks"] / np.maximum(df["seller_prior_tx_count"], 1.0)

    # Fairness segment label
    def segment(row: pd.Series) -> str:
        if row["seller_country"] == "IN" and row["seller_age_days"] < 30.0:
            return "new_in_seller"
        if row["seller_country"] == "IN":
            return "established_in_seller"
        return "global_seller"

    df["seller_segment"] = df.apply(segment, axis=1)

    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype(float)

    df = df.sort_values(["ts", "tx_id"]).reset_index(drop=True)
    return df


def make_chronological_splits(
    df: pd.DataFrame,
    train_frac: float = TRAIN_FRAC,
    val_frac: float = VAL_FRAC,
    simulate_label_delay: bool = True,
) -> SplitBundle:
    n = len(df)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    train_idx = np.arange(0, train_end)
    val_idx = np.arange(train_end, val_end)
    test_idx = np.arange(val_end, n)

    train_cutoff_ts = int(df.loc[train_end - 1, "ts"])
    val_cutoff_ts = int(df.loc[val_end - 1, "ts"])

    # In production, chargebacks confirmed after train_cutoff_ts are not yet known during training.
    if simulate_label_delay:
        confirm_ts = df["label_confirm_ts"].fillna(df["ts"]).to_numpy()
        delayed_mask = (np.arange(n) < train_end) & (confirm_ts <= train_cutoff_ts)
    else:
        delayed_mask = np.arange(n) < train_end

    return SplitBundle(
        df=df,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        train_cutoff_ts=train_cutoff_ts,
        val_cutoff_ts=val_cutoff_ts,
        delayed_label_mask=delayed_mask,
    )


def fetch_transaction_context(tx_id: str, db_path: Path = DB_PATH) -> dict:
    """Fetch raw entity records and disputes for a single transaction investigation."""
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        tx = conn.execute(
            """
            SELECT t.*, s.business_name, s.email AS seller_email, s.phone AS seller_phone,
                   s.pan_token, s.country AS seller_country, s.account_type AS seller_account_type,
                   s.kyc_status AS seller_kyc_status, s.pan_verified, s.bank_account_id,
                   s.rbi_purpose_code, s.category AS seller_category, s.created_ts AS seller_created_ts,
                   b.email AS buyer_email, b.phone AS buyer_phone, b.home_country AS buyer_home_country,
                   b.account_type AS buyer_account_type, b.kyc_status AS buyer_kyc_status,
                   b.created_ts AS buyer_created_ts, b.typical_amount AS buyer_typical_amount,
                   c.card_bin, c.card_last4, c.issuer_country,
                   d.os_family, d.is_emulator,
                   ip.masked_ip, ip.subnet, ip.country AS ip_country, ip.is_vpn_proxy, ip.asn_type
            FROM transactions t
            JOIN sellers s ON s.seller_id = t.seller_id
            JOIN buyers b ON b.buyer_id = t.buyer_id
            JOIN cards c ON c.card_id = t.card_id
            JOIN devices d ON d.device_id = t.device_id
            JOIN ips ip ON ip.ip_id = t.ip_id
            WHERE t.tx_id = ?
            """,
            (tx_id,),
        ).fetchone()
        if tx is None:
            raise KeyError(f"Transaction {tx_id} not found")

        disputes = conn.execute(
            """
            SELECT d.* FROM disputes d
            JOIN transactions t ON t.tx_id = d.tx_id
            WHERE t.buyer_id = ? OR t.seller_id = ?
            ORDER BY d.filed_ts DESC
            LIMIT 10
            """,
            (tx["buyer_id"], tx["seller_id"]),
        ).fetchall()

    return {"tx": dict(tx), "disputes": [dict(r) for r in disputes]}
