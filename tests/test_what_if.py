"""Verify counterfactual explanations agree with the real decision."""

from __future__ import annotations

from payshield.pipeline import load_runtime
from payshield.simulate import NewPayment, simulate_payment
from payshield.what_if import explain_what_if


def test_smallest_fix_leads_to_approval() -> None:
    ctx = load_runtime()
    payment = NewPayment(seller_has_purpose_code=False, seller_pan_verified=False)
    result = explain_what_if(ctx, payment)
    assert result["current"]["decision"] == simulate_payment(ctx, payment)["decision"] == "HOLD_REVIEW"
    assert {c["label"] for c in result["smallest_fix"]} == {"Seller verifies their PAN", "Seller adds an RBI purpose code"}
    assert explain_what_if(ctx, NewPayment())["smallest_fix"] is None
