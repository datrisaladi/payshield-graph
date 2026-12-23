# Policy POL-RISK-07: Overall risk score

- Scope: Payments that do not match a known fraud pattern. The combined score of the models decides.
- Signal `known_pattern`: `account_takeover`, `card_testing`, `seller_ring`, or `dispute_abuse` was found, so that policy decides instead.

## Rules

- When `risk < 38%`: `APPROVE`. Release the payment.
- When `risk >= 38% and not known_pattern and not honest_new_seller`: `STEP_UP_VERIFY`. Ask the buyer to confirm the payment.
- When `risk >= 60% and not known_pattern`: `HOLD_REVIEW`. Have a person check the payment before releasing it.
- When `risk >= 82% and not known_pattern`: `BLOCK`. Stop the payment.
