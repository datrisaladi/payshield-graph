# Policy POL-ATO-02: Account Takeover (ATO) Controls

- Scope: Existing buyer accounts with prior verified payment history.
- High-risk signals:
  - Transaction originates from a device fingerprint never previously seen on the buyer account (`buyer_new_device = 1`).
  - IP country differs from the buyer's home country (`ip_country_mismatch = 1`).
  - Payment amount exceeds 3x the buyer's historical median (`amount_vs_buyer_median >= 3.0`) or exceeds $800 on a new device.
  - Rapid session change within 15 minutes of a previous login from another region.
- Action:
  - New device + country mismatch + large amount jump: `STEP_UP_VERIFY` (confirm via authenticator/SMS before payout release) when seller graph risk is low, or `HOLD_REVIEW` when seller graph risk is elevated.
  - Never penalize a buyer purely for international travel when device fingerprint is known and amount matches normal history.
