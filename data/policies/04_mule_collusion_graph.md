# Policy POL-RING-04: Linked seller ring

- Scope: Collusive sellers in a mule network who each passed KYC with distinct bank accounts but appear to be run by the same people.
- Signal `seller_ring`: distinct sellers share an operator device or IP, and at least two different buyers used it. One customer buying from many sellers is not a ring.
- Signal `repeat_chargebacks`: buyers have already won back several past payments made to this seller.
- Limit `ring_sellers`: `2`. Fewest sellers on one device or IP that count as a ring.
- Limit `seller_chargebacks`: `3`. Fewest past chargebacks that count as repeated.

## Rules

- When `seller_ring`: `HOLD_REVIEW`. Pause the payout and check whether the linked sellers are really separate businesses.
- When `seller_ring and card_testing`: `BLOCK`. Stop the payment. The linked sellers are also receiving a card that looks stolen.
- When `seller_ring and repeat_chargebacks`: `BLOCK`. Stop the payment. The linked seller already has repeated chargebacks.
