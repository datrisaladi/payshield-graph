"""Score a hypothetical new payment with the same features, models, and agents as stored ones.

The payment is added to an in-memory copy of the database, so the real one is never changed.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field

from payshield.agents import PaymentRiskInvestigator
from payshield.config import DB_PATH, GRAPH_FEATURES
from payshield.features import query_features
from payshield.graph_builder import build_entity_graph, compute_point_in_time_graph_features
from payshield.models.gnn_model import predict_gnn
from payshield.models.rules_baseline import score_rules
from payshield.models.tabular_model import explain_tabular_row, predict_tabular
from payshield.pipeline import RuntimeContext

DAY_SEC = 86_400
TX_ID = "TX-NEW"


class NewPayment(BaseModel):
    """An India-based seller receiving one payment from an overseas buyer."""

    amount_usd: float = Field(2500.0, gt=0, le=100_000)
    memo: str = Field("Website development milestone payment", max_length=500)

    seller_age_days: int = Field(10, ge=0, le=3650)
    seller_kyc: Literal["LITE_KYC", "FULL_KYC"] = "FULL_KYC"
    seller_is_business: bool = True
    seller_pan_verified: bool = True
    seller_has_purpose_code: bool = True

    buyer_usual_amount: float = Field(400.0, gt=0, le=100_000)
    buyer_new_device: bool = False
    buyer_foreign_vpn: bool = False
    buyer_won_disputes: int = Field(0, ge=0, le=5)
    small_card_payments: int = Field(0, ge=0, le=5)
    other_sellers_on_device: int = Field(0, ge=0, le=5)


def _insert_tx(
    conn: sqlite3.Connection, tx_id: str, ts: int, buyer: str, seller: str, card: str, device: str, ip: str, amount: float, memo: str
) -> None:
    conn.execute(
        "INSERT INTO transactions VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'USD', 'CARD', ?, 0, 'simulated', NULL)",
        (tx_id, ts, buyer, seller, card, device, ip, amount, memo),
    )


def _add_payment(conn: sqlite3.Connection, p: NewPayment, last_ts: int) -> None:
    """Insert the described payment, plus the earlier activity it implies, after `last_ts`."""
    ts = last_ts + DAY_SEC

    # Borrow a well-behaved existing buyer so the payment has a realistic purchase history
    buyer, country = conn.execute(
        """
        SELECT b.buyer_id, b.home_country FROM buyers b
        JOIN transactions t ON t.buyer_id = b.buyer_id
        WHERE b.kyc_status = 'FULL_KYC'
          AND NOT EXISTS (
              SELECT 1 FROM disputes d JOIN transactions x ON x.tx_id = d.tx_id
              WHERE x.buyer_id = b.buyer_id AND d.status = 'WON_BUYER')
        GROUP BY b.buyer_id
        HAVING COUNT(*) >= 5 AND SUM(t.is_fraud) = 0
        ORDER BY ABS(b.typical_amount - ?), b.buyer_id
        LIMIT 1
        """,
        (p.buyer_usual_amount,),
    ).fetchone()
    conn.execute("UPDATE buyers SET typical_amount = ? WHERE buyer_id = ?", (p.buyer_usual_amount, buyer))
    card = conn.execute("SELECT card_id FROM cards WHERE buyer_id = ? ORDER BY card_id", (buyer,)).fetchone()[0]
    device = conn.execute("SELECT device_id FROM buyer_devices WHERE buyer_id = ?", (buyer,)).fetchone()[0]
    ip = conn.execute(
        "SELECT t.ip_id FROM transactions t JOIN ips i ON i.ip_id = t.ip_id "
        "WHERE t.buyer_id = ? AND i.country = ? AND i.is_vpn_proxy = 0 GROUP BY t.ip_id ORDER BY COUNT(*) DESC, t.ip_id",
        (buyer, country),
    ).fetchone()[0]

    conn.execute(
        "INSERT INTO sellers VALUES ('SEL-NEW', 'Your business', '', '', NULL, 'IN', ?, ?, ?, 'BNK-NEW', ?, 'software_dev', ?, 150.0)",
        (
            "BUSINESS" if p.seller_is_business else "PERSONAL",
            p.seller_kyc,
            int(p.seller_pan_verified),
            "P0802" if p.seller_has_purpose_code else None,
            ts - p.seller_age_days * DAY_SEC,
        ),
    )

    if p.buyer_new_device or p.other_sellers_on_device:
        device = "DEV-NEW"
        conn.execute("INSERT INTO devices VALUES (?, 'Windows', 0, ?)", (device, last_ts))
    if p.buyer_foreign_vpn or p.other_sellers_on_device:
        ip = "IP-NEW"
        ip_country = "RO" if p.buyer_foreign_vpn else country
        conn.execute(
            "INSERT INTO ips VALUES (?, '198.51.100.xxx', '198.51.100.0/24', ?, ?, ?)",
            (ip, ip_country, int(p.buyer_foreign_vpn), "hosting" if p.buyer_foreign_vpn else "residential"),
        )

    # Other sellers were recently paid by different buyers from this same device and connection
    others = conn.execute(
        "SELECT seller_id FROM sellers WHERE country = 'IN' AND kyc_status = 'FULL_KYC' AND seller_id != 'SEL-NEW' ORDER BY seller_id LIMIT ?",
        (p.other_sellers_on_device,),
    ).fetchall()
    other_buyers = conn.execute(
        "SELECT buyer_id, MIN(card_id) FROM cards WHERE buyer_id != ? GROUP BY buyer_id ORDER BY buyer_id LIMIT 3", (buyer,)
    ).fetchall()
    for i, (other,) in enumerate(others):
        for j, (other_buyer, other_card) in enumerate(other_buyers):
            _insert_tx(conn, f"TX-NEW-LINK-{i}-{j}", last_ts + 3600 * (1 + 3 * i + j), other_buyer, other, other_card, device, ip, 300.0, "Linked payment")

    for i in range(p.small_card_payments):
        _insert_tx(conn, f"TX-NEW-SMALL-{i}", ts - 300 * (p.small_card_payments - i), buyer, "SEL-NEW", card, device, ip, 2.0, "Small payment")

    # Turn some of the buyer's older purchases into refund claims they won
    conn.execute(
        """
        INSERT INTO disputes
        SELECT 'DSP-NEW-' || tx_id, tx_id, ts, ?, 'ITEM_NOT_RECEIVED', 'WON_BUYER', '' FROM transactions
        WHERE buyer_id = ? AND ts <= ? AND tx_id NOT IN (SELECT tx_id FROM disputes)
        ORDER BY ts LIMIT ?
        """,
        (last_ts, buyer, last_ts, p.buyer_won_disputes),
    )

    _insert_tx(conn, TX_ID, ts, buyer, "SEL-NEW", card, device, ip, p.amount_usd, p.memo)


@dataclass
class ScoredPayment:
    df: pd.DataFrame  # stored history followed by the simulated rows; the payment itself is last
    tabular_score: float
    gnn_score: float
    rules_score: float

    @property
    def row(self) -> pd.Series:
        return self.df.iloc[-1]


def score_payment(ctx: RuntimeContext, payment: NewPayment, db_path: Path = DB_PATH) -> ScoredPayment:
    history = ctx.prepared.df
    last_ts = int(history["ts"].max())

    source = sqlite3.connect(str(db_path))
    conn = sqlite3.connect(":memory:")
    try:
        source.backup(conn)
        _add_payment(conn, payment, last_ts)
        new_rows = query_features(conn, min_ts=last_ts + 1)
    finally:
        conn.close()
        source.close()

    df = pd.concat([history.drop(columns=GRAPH_FEATURES), new_rows], ignore_index=True)
    graph_features, edge_lists = compute_point_in_time_graph_features(df)
    df = pd.concat([df, graph_features], axis=1)

    # The payment being checked is always the most recent row
    last = df.iloc[[-1]]
    return ScoredPayment(
        df=df,
        tabular_score=float(predict_tabular(ctx.tabular, last)[0]),
        gnn_score=float(predict_gnn(ctx.gnn, df, edge_lists)[-1]),
        rules_score=float(score_rules(last)[0]),
    )


def simulate_payment(ctx: RuntimeContext, payment: NewPayment, db_path: Path = DB_PATH) -> dict:
    t0 = time.perf_counter()
    scored = score_payment(ctx, payment, db_path)
    reasons = explain_tabular_row(ctx.tabular, scored.row, top_k=5)
    scoring_ms = (time.perf_counter() - t0) * 1000

    investigator = PaymentRiskInvestigator(ctx.retriever, build_entity_graph(scored.df), db_path=db_path)
    result = investigator.investigate(
        row=scored.row,
        tabular_score=scored.tabular_score,
        gnn_score=scored.gnn_score,
        rules_score=scored.rules_score,
        reason_codes=reasons,
        fast_path_ms=scoring_ms,
        mode="SIMULATION",
        persist_audit=False,
    ).to_dict()

    history = ctx.prepared.df
    honest_max = float(history.loc[history["is_fraud"] == 0, "amount_usd"].max())
    result["payment"] = {
        "amount_usd": payment.amount_usd,
        "buyer_country": str(scored.row["buyer_home_country"]),
        "seller_country": "IN",
        "seller_id": "SEL-NEW",
    }
    result["warnings"] = (
        [f"The sample data has no honest payment above ${honest_max:,.0f}, so this result is less reliable."]
        if payment.amount_usd > honest_max
        else []
    )
    return result
