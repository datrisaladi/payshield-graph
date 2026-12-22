from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
POLICIES_DIR = DATA_DIR / "policies"
SQL_DIR = ROOT_DIR / "sql"
ARTIFACTS_DIR = DATA_DIR / "artifacts"
REPORTS_DIR = ROOT_DIR / "reports"
STATIC_DIR = Path(__file__).resolve().parent / "static"

DB_PATH = Path(os.getenv("PAYSHIELD_DB_PATH", str(DATA_DIR / "payshield.db")))
SCHEMA_SQL = SQL_DIR / "schema.sql"
FEATURES_SQL = SQL_DIR / "features.sql"

SEED = int(os.getenv("PAYSHIELD_SEED", "42"))

# Chronological split fractions (train -> val -> test)
TRAIN_FRAC = 0.60
VAL_FRAC = 0.20

# Assumed business cost parameters for dollar-impact reporting
FALSE_POSITIVE_REVENUE_FRACTION = 0.08  # fee + churn cost of wrongly blocking an honest payment
FALSE_NEGATIVE_CHARGEBACK_MULTIPLIER = 1.15  # principal + dispute network fee

# Decision thresholds on calibrated ensemble risk score [0, 1]
THRESH_STEP_UP = 0.38
THRESH_HOLD = 0.60
THRESH_BLOCK = 0.82

# Flag threshold separating fast-path auto-approval from slow-path agent investigation
INVESTIGATE_THRESHOLD = 0.35

# Latency SLA target for the synchronous fast path
FAST_PATH_SLA_MS = 100.0

NUMERIC_FEATURES = [
    "log_amount",
    "amount_vs_buyer_median",
    "seller_age_days",
    "buyer_age_days",
    "seller_is_india",
    "seller_is_business",
    "seller_pan_verified",
    "seller_has_purpose_code",
    "seller_kyc_level",
    "buyer_is_guest",
    "card_country_mismatch",
    "ip_country_mismatch",
    "ip_is_vpn_proxy",
    "device_is_emulator",
    "buyer_new_device",
    "buyer_tx_1h",
    "buyer_tx_24h",
    "buyer_prior_tx_count",
    "card_small_tx_1h",
    "card_tx_24h",
    "device_distinct_cards_24h",
    "ip_distinct_cards_24h",
    "device_distinct_sellers",
    "device_distinct_buyers",
    "ip_distinct_sellers",
    "ip_distinct_buyers",
    "seller_tx_24h",
    "seller_vol_spike_ratio",
    "buyer_prior_disputes",
    "buyer_dispute_rate",
    "seller_prior_chargebacks",
    "seller_chargeback_rate",
    "card_prior_chargebacks",
]

GRAPH_FEATURES = [
    "g_seller_degree",
    "g_buyer_degree",
    "g_device_shared_sellers",
    "g_device_shared_buyers",
    "g_ip_shared_sellers",
    "g_ip_shared_buyers",
    "g_card_shared_sellers",
    "g_two_hop_cb_count",
    "g_ring_density",
]

FEATURE_LABELS = {
    "log_amount": "Payment amount (log USD)",
    "amount_vs_buyer_median": "Amount vs buyer typical spend",
    "seller_age_days": "Seller account age (days)",
    "buyer_age_days": "Buyer account age (days)",
    "seller_is_india": "India-domiciled seller",
    "seller_is_business": "Business account status",
    "seller_pan_verified": "PAN verified",
    "seller_has_purpose_code": "RBI purpose code on file",
    "seller_kyc_level": "Seller KYC tier",
    "buyer_is_guest": "Guest checkout",
    "card_country_mismatch": "Card issuer country mismatch",
    "ip_country_mismatch": "IP country mismatch",
    "ip_is_vpn_proxy": "VPN/proxy IP detected",
    "device_is_emulator": "Emulator device fingerprint",
    "buyer_new_device": "Unseen device for buyer",
    "buyer_tx_1h": "Buyer txns in last 1h",
    "buyer_tx_24h": "Buyer txns in last 24h",
    "buyer_prior_tx_count": "Buyer prior history count",
    "card_small_tx_1h": "Small card probes (<= $10) in last 1h",
    "card_tx_24h": "Card txns in last 24h",
    "device_distinct_cards_24h": "Distinct cards on device (24h)",
    "ip_distinct_cards_24h": "Distinct cards on IP (24h)",
    "device_distinct_sellers": "Sellers sharing device",
    "device_distinct_buyers": "Buyers sharing device",
    "ip_distinct_sellers": "Sellers sharing IP",
    "ip_distinct_buyers": "Buyers sharing IP",
    "seller_tx_24h": "Seller txns in last 24h",
    "seller_vol_spike_ratio": "Seller 24h volume spike vs 30d avg",
    "buyer_prior_disputes": "Buyer prior won disputes",
    "buyer_dispute_rate": "Buyer historical dispute rate",
    "seller_prior_chargebacks": "Seller prior chargebacks",
    "seller_chargeback_rate": "Seller historical chargeback rate",
    "card_prior_chargebacks": "Card prior chargebacks",
    "g_seller_degree": "Graph seller entity degree",
    "g_buyer_degree": "Graph buyer entity degree",
    "g_device_shared_sellers": "Device linked sellers (graph)",
    "g_device_shared_buyers": "Device linked buyers (graph)",
    "g_ip_shared_sellers": "IP linked sellers (graph)",
    "g_ip_shared_buyers": "IP linked buyers (graph)",
    "g_card_shared_sellers": "Card linked sellers (graph)",
    "g_two_hop_cb_count": "2-hop confirmed chargebacks",
    "g_ring_density": "Local 2-hop graph density",
}
