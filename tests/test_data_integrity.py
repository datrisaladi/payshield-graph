"""Verify KYC, 1-to-1 bank uniqueness, and realistic post-KYC fraud scenario invariants."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from payshield.data_gen import generate_dataset


def test_bank_uniqueness_and_kyc_invariants(tmp_path: Path) -> None:
    db = tmp_path / "test.db"
    stats = generate_dataset(db, seed=7, horizon_days=60)
    assert stats.transactions > 4000
    assert 0.03 < stats.fraud_rate < 0.25

    with sqlite3.connect(str(db)) as conn:
        total_sellers = conn.execute("SELECT COUNT(*) FROM sellers").fetchone()[0]
        distinct_banks = conn.execute("SELECT COUNT(DISTINCT bank_account_id) FROM sellers").fetchone()[0]
        assert total_sellers == distinct_banks

        # All mule collusion sellers individually passed KYC and hold Business accounts
        mule_non_compliant = conn.execute(
            """
            SELECT COUNT(*) FROM transactions t
            JOIN sellers s ON s.seller_id = t.seller_id
            WHERE t.scenario = 'mule_collusion'
              AND (s.kyc_status != 'FULL_KYC' OR s.account_type != 'BUSINESS' OR s.pan_verified != 1)
            """
        ).fetchone()[0]
        assert mule_non_compliant == 0

        # Ensure expected scenarios exist
        scenarios = {r[0] for r in conn.execute("SELECT DISTINCT scenario FROM transactions").fetchall()}
        assert {"account_takeover", "card_testing", "mule_collusion", "dispute_abuse", "honest_new_in_freelancer", "compliance_incomplete_kyc"}.issubset(scenarios)
