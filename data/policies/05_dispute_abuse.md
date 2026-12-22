# Policy POL-DISP-05: Dispute and Chargeback Abuse

- Scope: Transactions involving buyers with prior Item Not Received (INR) or unauthorized-charge claims, and seller delivery records.
- High-risk signals:
  - Buyer historical dispute rate >= 0.25 with at least 2 confirmed or open disputes.
  - Repeating pattern of digital-goods delivery followed by INR claims within 7 days.
- Action:
  - Route high-dispute-rate buyers to `STEP_UP_VERIFY` or `HOLD_REVIEW` with explicit proof-of-delivery capture to protect legitimate sellers from friendly-fraud losses.
  - Never auto-suspend a compliant seller solely because one buyer has a repeat-dispute history.
