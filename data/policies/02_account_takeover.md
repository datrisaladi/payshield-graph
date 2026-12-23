# Policy POL-ATO-02: Account takeover

- Scope: Existing buyer accounts that someone else may be using.
- Signal `account_takeover`: all three are true. The buyer is on a new device never seen on the account, the IP country differs from the buyer's home country, and there is a large amount jump over their usual spending.
- Limit `takeover_amount_multiple`: `3`. How many times the buyer's usual amount counts as a large jump.
- Travel: a different country alone never triggers this policy, so buyers are not penalized for travelling.

## Rules

- When `account_takeover and not seller_ring`: `STEP_UP_VERIFY`. Ask the buyer to confirm the payment by SMS or app before releasing the money.
- When `account_takeover and seller_ring`: `HOLD_REVIEW`. Confirm with the buyer and check the linked sellers before releasing the money.
