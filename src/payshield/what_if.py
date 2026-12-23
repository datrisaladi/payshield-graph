"""Counterfactual explanations: which changes to a payment would lead to approval?

Every answer comes from re-scoring an altered payment with the full pipeline (SQL features, both
models, rules, and the decision policy), not from an approximation of it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from payshield.agents import combined_risk
from payshield.config import DB_PATH
from payshield.graph_builder import build_entity_graph, shared_seller_evidence
from payshield.pipeline import RuntimeContext
from payshield.policy_engine import decide_action, get_policies
from payshield.safety import detect_prompt_injection
from payshield.simulate import NewPayment, score_payment


@dataclass(frozen=True)
class Change:
    field: str
    value: Any
    label: str
    # "seller": a step the seller can take. "reviewer": a risk signal only the reviewer should see,
    # because telling the payer how to avoid it would help a fraudster.
    audience: Literal["seller", "reviewer"]


def possible_changes(p: NewPayment) -> list[Change]:
    """List the risky details of this payment, each with its ordinary value."""
    candidates = [
        (not p.seller_is_business, Change("seller_is_business", True, "Seller switches to a Business account", "seller")),
        (not p.seller_pan_verified, Change("seller_pan_verified", True, "Seller verifies their PAN", "seller")),
        (not p.seller_has_purpose_code, Change("seller_has_purpose_code", True, "Seller adds an RBI purpose code", "seller")),
        (p.seller_kyc != "FULL_KYC", Change("seller_kyc", "FULL_KYC", "Seller completes Full KYC", "seller")),
        (p.buyer_new_device, Change("buyer_new_device", False, "Buyer was on their usual device", "reviewer")),
        (p.buyer_foreign_vpn, Change("buyer_foreign_vpn", False, "Buyer was in their usual country without a VPN", "reviewer")),
        (p.buyer_won_disputes > 0, Change("buyer_won_disputes", 0, "Buyer had no past refund claims", "reviewer")),
        (p.small_card_payments > 0, Change("small_card_payments", 0, "Card had no tiny payments just before", "reviewer")),
        (p.other_sellers_on_device > 0, Change("other_sellers_on_device", 0, "Device was not linked to other sellers", "reviewer")),
        (detect_prompt_injection(p.memo)[0], Change("memo", "Invoice payment", "Payment note had no trick message", "reviewer")),
        (
            p.amount_usd >= get_policies().limits["takeover_amount_multiple"] * p.buyer_usual_amount,
            Change("amount_usd", p.buyer_usual_amount, f"Amount matched the buyer's usual ${p.buyer_usual_amount:,.0f}", "reviewer"),
        ),
    ]
    return [change for applies, change in candidates if applies]


def _decide(ctx: RuntimeContext, payment: NewPayment, db_path: Path) -> dict:
    scored = score_payment(ctx, payment, db_path)
    row = scored.row.to_dict()
    # Only sellers sharing this device or IP affect the decision, so a graph of those rows is enough
    linked = scored.df[(scored.df["device_id"] == row["device_id"]) | (scored.df["ip_id"] == row["ip_id"])]
    evidence = shared_seller_evidence(build_entity_graph(linked), row["device_id"], row["ip_id"], int(row["ts"]))
    risk = combined_risk(scored.tabular_score, scored.gnn_score, scored.rules_score)
    outcome = decide_action(risk, row, evidence, detect_prompt_injection(payment.memo)[0])
    return {"decision": outcome.action, "risk": round(risk, 4)}


def explain_what_if(ctx: RuntimeContext, payment: NewPayment, db_path: Path = DB_PATH) -> dict:
    cache: dict[frozenset[str], dict] = {}
    changes = possible_changes(payment)

    def decide_with(selected: list[Change]) -> dict:
        key = frozenset(c.field for c in selected)
        if key not in cache:
            cache[key] = _decide(ctx, payment.model_copy(update={c.field: c.value for c in selected}), db_path)
        return cache[key]

    current = decide_with([])
    result: dict[str, Any] = {"current": current, "single_changes": [], "smallest_fix": None}
    if current["decision"] != "APPROVE":
        singles = [(c, decide_with([c])) for c in changes]
        result["single_changes"] = [{"label": c.label, "audience": c.audience, **outcome} for c, outcome in singles]

        fix = next(([c] for c, outcome in singles if outcome["decision"] == "APPROVE"), None)
        if fix is None and changes and decide_with(changes)["decision"] == "APPROVE":
            # Start from every change and drop each one that is not needed. Dropping amount first
            # favours fixes that keep the payment itself intact.
            fix = list(changes)
            for change in reversed(changes):
                fewer = [c for c in fix if c != change]
                if decide_with(fewer)["decision"] == "APPROVE":
                    fix = fewer
        if fix is not None:
            result["smallest_fix"] = [{"label": c.label, "audience": c.audience} for c in fix]
    result["payments_tested"] = len(cache)
    return result
