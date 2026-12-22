# Policy POL-CARD-03: Card Testing and Stolen Card Velocity

- Scope: Guest checkouts, new buyer accounts (< 14 days old), and newly linked foreign funding cards.
- High-risk signals:
  - Two or more low-value probe charges (<= $10) from the same card or IP within 1 hour followed by a larger transaction (>= $150).
  - Three or more distinct cards tried from the same device or IP within 24 hours.
  - Elevated card-level historical chargeback ratio (>= 0.15 across settled disputes).
- Action:
  - Clear card-testing sequence (probe charges + spike + high GNN/card risk): `BLOCK` immediately at authorization to prevent issuer chargeback loss and card-network fines.
  - Single small legitimate invoice without repeated card switching: `APPROVE`.
