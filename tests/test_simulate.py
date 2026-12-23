"""Verify as-of-time graph evidence and scoring of user-entered payments."""

from __future__ import annotations

import sqlite3

import pandas as pd
import pytest

from payshield.config import DB_PATH
from payshield.graph_builder import build_entity_graph, extract_khop_evidence
from payshield.pipeline import load_runtime
from payshield.simulate import NewPayment, simulate_payment


def _tx(tx_id: str, ts: int, seller: str, buyer: str = "B1", is_fraud: int = 0, confirm_ts: int | None = None) -> dict:
    return {
        "tx_id": tx_id, "ts": ts, "seller_id": seller, "buyer_id": buyer, "device_id": "D1", "ip_id": "I1", "card_id": "C1",
        "seller_country": "IN", "seller_kyc_status": "FULL_KYC", "buyer_home_country": "US", "buyer_kyc_status": "FULL_KYC",
        "device_is_emulator": 0, "ip_is_vpn_proxy": 0, "is_fraud": is_fraud, "label_confirm_ts": confirm_ts,
    }


def test_graph_evidence_hides_the_future() -> None:
    G = build_entity_graph(pd.DataFrame([_tx("T1", 100, "S1", is_fraud=1, confirm_ts=250), _tx("T2", 200, "S2", buyer="B2"), _tx("T3", 300, "S3")]))

    def evidence(ts: int | None) -> dict:
        return extract_khop_evidence(G, "S1", "B1", "D1", "I1", "C1", as_of_ts=ts)

    assert evidence(100)["linked_sellers"] == ["S1"]
    assert evidence(100)["shared_device_sellers"] == []
    assert evidence(200)["shared_device_sellers"] == ["S1", "S2"]
    assert evidence(200)["confirmed_cb_links"] == 0  # fraud happened but was not confirmed yet
    assert evidence(300)["shared_device_sellers"] == ["S1", "S2", "S3"]
    assert evidence(300)["confirmed_cb_links"] > 0
    assert evidence(None)["linked_sellers"] == ["S1", "S2", "S3"]


def test_one_buyer_with_many_sellers_is_not_a_ring() -> None:
    G = build_entity_graph(pd.DataFrame([_tx("T1", 100, "S1"), _tx("T2", 200, "S2"), _tx("T3", 300, "S3")]))
    evidence = extract_khop_evidence(G, "S3", "B1", "D1", "I1", "C1", as_of_ts=300)
    assert evidence["linked_sellers"] == ["S1", "S2", "S3"]
    assert evidence["shared_device_sellers"] == [] and evidence["shared_ip_sellers"] == []


@pytest.fixture(scope="module")
def ctx():
    return load_runtime()


@pytest.mark.parametrize(
    ("changes", "allowed"),
    [
        ({}, {"APPROVE"}),
        ({"seller_kyc": "LITE_KYC"}, {"STEP_UP_VERIFY"}),
        ({"seller_has_purpose_code": False}, {"HOLD_REVIEW"}),
        ({"buyer_new_device": True, "buyer_foreign_vpn": True}, {"STEP_UP_VERIFY", "HOLD_REVIEW", "BLOCK"}),
        ({"small_card_payments": 3, "buyer_new_device": True, "buyer_foreign_vpn": True}, {"BLOCK"}),
        ({"small_card_payments": 3}, {"STEP_UP_VERIFY", "HOLD_REVIEW", "BLOCK"}),
        ({"other_sellers_on_device": 3}, {"HOLD_REVIEW", "BLOCK"}),
    ],
)
def test_new_payment_decisions(ctx, changes: dict, allowed: set[str]) -> None:
    result = simulate_payment(ctx, NewPayment(**changes))
    assert result["decision"] in allowed, (result["fast_risk_score"], result["findings"])


def test_new_payment_is_not_saved(ctx) -> None:
    def counts() -> list[int]:
        with sqlite3.connect(str(DB_PATH)) as conn:
            return [conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("transactions", "sellers", "disputes", "audit_logs")]

    before = counts()
    simulate_payment(ctx, NewPayment(buyer_won_disputes=2))
    assert counts() == before
