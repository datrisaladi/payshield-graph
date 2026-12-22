# Policy POL-KYC-01: Cross-Border Seller Eligibility and KYC (India / RBI)

- Scope: Sellers domiciled in India receiving international payments (USD, EUR, GBP, SGD, AUD).
- Required account type: **Business**. Personal accounts in India cannot receive inbound cross-border payouts.
- Mandatory KYC fields:
  - Verified PAN linked to Aadhaar (`pan_verified = 1`) with legal name matching the bank account.
  - KYC tier must be `FULL_KYC` for monthly inbound volume above $1,000; `LITE_KYC` is capped at $1,000/month and requires step-up verification above that threshold.
  - Valid RBI Purpose Code (for example `P0802` software consultancy, `P1007` design/creative services, `P0102` goods export with IEC).
- Bank uniqueness rule: Each seller account must link to exactly one active bank account (`UNIQUE(bank_account_id)`). Duplicate bank links are rejected at onboarding before any transaction enters risk scoring.
- Action: Missing Business status, missing purpose code, or unverified PAN requires `HOLD_REVIEW` until compliance completes verification. Do not issue permanent `BLOCK` solely for incomplete onboarding documents.
