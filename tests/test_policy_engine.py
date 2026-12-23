"""Verify that the policy files alone decide what happens to a payment."""

from __future__ import annotations

import itertools
from pathlib import Path

import pytest

from payshield.config import POLICIES_DIR
from payshield.policy_engine import (
    ACTIONS,
    FRAUD_PATTERNS,
    SIGNALS,
    decide_action,
    get_policies,
    parse_policies,
)

NO_RING = {"shared_device_sellers": [], "shared_ip_sellers": []}
RING = {"shared_device_sellers": ["S1", "S2"], "shared_ip_sellers": []}
SELLER = {
    "seller_country": "IN", "seller_account_type": "BUSINESS", "seller_kyc_status": "FULL_KYC", "seller_pan_verified": 1,
    "seller_has_purpose_code": 1, "seller_age_days": 400.0, "amount_usd": 900.0,
}
TAKEOVER = {"buyer_new_device": 1, "ip_country_mismatch": 1, "amount_vs_buyer_median": 5.0}
TESTING = {"card_small_tx_1h": 3}
DISPUTES = {"buyer_prior_disputes": 3, "buyer_dispute_rate": 0.6}


@pytest.mark.parametrize(
    ("changes", "evidence", "risk", "injected", "action", "policy"),
    [
        ({}, NO_RING, 0.10, False, "APPROVE", "POL-RISK-07"),
        ({}, NO_RING, 0.45, False, "STEP_UP_VERIFY", "POL-RISK-07"),
        ({}, NO_RING, 0.70, False, "HOLD_REVIEW", "POL-RISK-07"),
        ({}, NO_RING, 0.95, False, "BLOCK", "POL-RISK-07"),
        ({"seller_age_days": 5.0}, NO_RING, 0.45, False, "APPROVE", "POL-FAIR-06"),
        ({"seller_pan_verified": 0}, NO_RING, 0.10, False, "HOLD_REVIEW", "POL-KYC-01"),
        ({"seller_kyc_status": "LITE_KYC", "amount_usd": 1500.0}, NO_RING, 0.10, False, "STEP_UP_VERIFY", "POL-KYC-01"),
        (TAKEOVER, NO_RING, 0.99, False, "STEP_UP_VERIFY", "POL-ATO-02"),
        (TAKEOVER, RING, 0.99, False, "HOLD_REVIEW", "POL-ATO-02"),
        (TESTING, NO_RING, 0.60, False, "BLOCK", "POL-CARD-03"),
        (TESTING, NO_RING, 0.10, False, "STEP_UP_VERIFY", "POL-CARD-03"),
        ({}, RING, 0.99, False, "HOLD_REVIEW", "POL-RING-04"),
        ({"seller_prior_chargebacks": 3}, RING, 0.50, False, "BLOCK", "POL-RING-04"),
        (DISPUTES, NO_RING, 0.95, False, "HOLD_REVIEW", "POL-DISP-05"),
        (DISPUTES, NO_RING, 0.10, False, "STEP_UP_VERIFY", "POL-DISP-05"),
        ({}, NO_RING, 0.30, True, "HOLD_REVIEW", "POL-FAIR-06"),
        ({}, NO_RING, 0.95, True, "BLOCK", "POL-RISK-07"),  # a trick message never softens the decision
    ],
)
def test_each_policy_decides_its_own_cases(changes, evidence, risk, injected, action, policy) -> None:
    outcome = decide_action(risk, {**SELLER, **changes}, evidence, injected)
    assert outcome.action == action
    assert policy in {rule.policy_id for rule in outcome.rules}
    assert outcome.findings and outcome.next_step


def test_travel_or_a_few_refund_claims_alone_are_fine() -> None:
    travel = {"ip_country_mismatch": 1, "amount_vs_buyer_median": 1.0}
    few_claims = {"buyer_prior_disputes": 2, "buyer_dispute_rate": 0.1}
    for changes in (travel, few_claims):
        assert decide_action(0.1, {**SELLER, **changes}, NO_RING, False).action == "APPROVE"


def test_every_situation_is_covered_by_a_rule() -> None:
    rules = get_policies().rules
    inputs = [s for s in SIGNALS if s not in ("known_pattern", "honest_new_seller")]
    for values in itertools.product([False, True], repeat=len(inputs)):
        signals = dict(zip(inputs, values, strict=True))
        signals["known_pattern"] = any(signals[p] for p in FRAUD_PATTERNS)
        clean = not (signals["known_pattern"] or signals["documents_missing"] or signals["trick_message"])
        for honest_new in {False, clean}:
            for risk in (0.0, 0.3, 0.4, 0.5, 0.7, 0.9):
                assert any(r.matches({**signals, "honest_new_seller": honest_new}, risk) for r in rules), (signals, risk)


def _copy_with(tmp_path: Path, name: str, old: str, new: str) -> Path:
    for path in POLICIES_DIR.glob("*.md"):
        text = path.read_text(encoding="utf-8")
        if path.name == name:
            assert old in text
            text = text.replace(old, new)
        (tmp_path / path.name).write_text(text, encoding="utf-8")
    return tmp_path


def test_editing_a_policy_file_changes_the_decision(tmp_path: Path, monkeypatch) -> None:
    edited = parse_policies(_copy_with(tmp_path, "04_mule_collusion_graph.md", "`ring_sellers`: `2`", "`ring_sellers`: `3`"))
    monkeypatch.setattr("payshield.policy_engine.get_policies", lambda: edited)
    assert decide_action(0.1, SELLER, RING, False).action == "APPROVE"


@pytest.mark.parametrize(
    ("old", "new"),
    [("`seller_ring`: `HOLD_REVIEW`", "`seler_ring`: `HOLD_REVIEW`"), ("`HOLD_REVIEW`. Pause", "`PAUSE`. Pause"), ("- When `seller_ring`:", "- When seller_ring:")],
)
def test_mistakes_in_policy_files_are_reported(tmp_path: Path, old: str, new: str) -> None:
    with pytest.raises(ValueError, match="04_mule_collusion_graph.md line"):
        parse_policies(_copy_with(tmp_path, "04_mule_collusion_graph.md", old, new))


def test_actions_are_ordered_from_least_to_most_strict() -> None:
    assert ACTIONS == ("APPROVE", "STEP_UP_VERIFY", "HOLD_REVIEW", "BLOCK")
