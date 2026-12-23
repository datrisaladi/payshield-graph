# Policy POL-KYC-01: Seller documents (KYC)

- Scope: Sellers in India receiving international cross-border payments. They need a Business account, a verified PAN, an RBI Purpose Code (for example `P0802` software, `P1007` design, `P0102` goods export), and one bank account that no other seller uses.
- Signal `documents_missing`: the Indian seller has no Business account, no verified PAN, or no RBI purpose code.
- Signal `lite_kyc_over_limit`: the Indian seller is on `LITE_KYC` and the payment is above the Lite KYC limit.
- Limit `lite_kyc_max_usd`: `1000`. Largest single payment in USD allowed on LITE_KYC.

## Rules

- When `documents_missing`: `HOLD_REVIEW`. Ask the seller to complete the missing documents, then release the payment.
- When `lite_kyc_over_limit`: `STEP_UP_VERIFY`. Ask the seller to upgrade to Full KYC.
