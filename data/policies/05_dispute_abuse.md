# Policy POL-DISP-05: Refund claim abuse

- Scope: Buyers who repeatedly claim an item was not received to get their money back (dispute abuse, friendly fraud). One or two genuine claims among many purchases are normal.
- Signal `dispute_abuse`: the buyer won several past refund claims, and they make up a large share of the buyer's purchases.
- Limit `won_claims`: `2`. Fewest won refund claims that count as repeated.
- Limit `won_claims_share`: `0.25`. Smallest share of past purchases that must have ended in a won claim.
- Seller protection: a seller is never penalized because one buyer often disputes.

## Rules

- When `dispute_abuse and risk < 60%`: `STEP_UP_VERIFY`. Ask the seller to keep proof of delivery before the payment goes ahead.
- When `dispute_abuse and risk >= 60%`: `HOLD_REVIEW`. Pause the payment until the seller provides proof of delivery.
