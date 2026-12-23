# Policy POL-CARD-03: Stolen card testing

- Scope: Thieves often test a stolen card with tiny probe charges before one large payment, usually at guest checkout.
- Signal `card_testing`: the same card made several low-value probe charges ($10 or less) within 1 hour, followed by a much larger payment.
- Limit `probe_payments`: `2`. Fewest tiny payments in the last hour that count as testing.
- Limit `probe_follow_up_usd`: `150`. Smallest following payment in USD that counts as larger.

## Rules

- When `card_testing and risk >= 45%`: `BLOCK`. Stop the payment and tell the card's bank that the card may be stolen.
- When `card_testing and risk < 45%`: `STEP_UP_VERIFY`. Ask the buyer to confirm they own the card.
