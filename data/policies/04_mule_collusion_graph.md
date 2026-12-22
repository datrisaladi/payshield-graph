# Policy POL-RING-04: Collusive Seller and Mule Network Risk

- Scope: Seller accounts that individually passed KYC and hold unique 1-to-1 bank accounts.
- Context: Distinct bank accounts do not guarantee independent operation. Shared devices, shared IP subnets, synchronized payout spikes, and recycled high-risk buyer clusters reveal coordinated mule or bust-out rings.
- High-risk signals:
  - Two or more KYC-verified sellers share an operator device fingerprint or high-risk IP subnet.
  - Seller's 24-hour inbound volume spikes >= 4x their 30-day daily average without prior invoice history.
  - Connected 2-hop neighborhood contains confirmed prior chargebacks across multiple distinct entities.
- Action:
  - Strong multi-hop graph linkage plus payout spike: `HOLD_REVIEW` (place temporary payout reserve pending manual analyst review with graph evidence attached).
  - Reserve `BLOCK` for cases where graph ring evidence overlaps with confirmed stolen-card activity or severe repeat chargeback history.
