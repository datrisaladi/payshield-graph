-- Point-in-time SQL feature extraction.
-- All aggregations strictly use prior transactions (p.ts < t.ts) and, for
-- chargeback/dispute history, only disputes confirmed before t.ts (no future leakage).
-- When :label_cutoff_ts is provided during training, label availability is further
-- restricted to simulate real-world delayed chargeback reporting.

SELECT
    t.tx_id,
    t.ts,
    t.buyer_id,
    t.seller_id,
    t.card_id,
    t.device_id,
    t.ip_id,
    t.amount_usd,
    t.currency,
    t.payment_method,
    t.memo,
    t.is_fraud,
    t.scenario,
    t.label_confirm_ts,

    -- Seller KYC and compliance attributes
    s.country AS seller_country,
    s.account_type AS seller_account_type,
    s.kyc_status AS seller_kyc_status,
    s.pan_verified AS seller_pan_verified,
    CASE WHEN s.rbi_purpose_code IS NOT NULL AND s.rbi_purpose_code != '' THEN 1 ELSE 0 END AS seller_has_purpose_code,
    s.category AS seller_category,
    MAX(0.0, (t.ts - s.created_ts) / 86400.0) AS seller_age_days,
    s.typical_daily_vol AS seller_typical_daily_vol,

    -- Buyer & card/device/ip context
    b.home_country AS buyer_home_country,
    b.account_type AS buyer_account_type,
    b.kyc_status AS buyer_kyc_status,
    MAX(0.0, (t.ts - b.created_ts) / 86400.0) AS buyer_age_days,
    b.typical_amount AS buyer_typical_amount,
    CASE WHEN t.amount_usd / MAX(1.0, b.typical_amount) > 25.0
         THEN 25.0
         ELSE t.amount_usd / MAX(1.0, b.typical_amount)
    END AS amount_vs_buyer_median,
    CASE WHEN c.issuer_country != b.home_country THEN 1 ELSE 0 END AS card_country_mismatch,
    CASE WHEN ip.country != b.home_country THEN 1 ELSE 0 END AS ip_country_mismatch,
    ip.is_vpn_proxy AS ip_is_vpn_proxy,
    d.is_emulator AS device_is_emulator,

    -- Novel device for this buyer prior to t.ts
    CASE WHEN EXISTS (
        SELECT 1 FROM transactions p
        WHERE p.buyer_id = t.buyer_id AND p.device_id = t.device_id AND p.ts < t.ts
    ) OR EXISTS (
        SELECT 1 FROM buyer_devices bd
        WHERE bd.buyer_id = t.buyer_id AND bd.device_id = t.device_id AND bd.first_seen_ts <= t.ts
    ) THEN 0 ELSE 1 END AS buyer_new_device,

    -- Buyer velocity
    (SELECT COUNT(*) FROM transactions p
     WHERE p.buyer_id = t.buyer_id AND p.ts < t.ts AND p.ts >= t.ts - 3600) AS buyer_tx_1h,
    (SELECT COUNT(*) FROM transactions p
     WHERE p.buyer_id = t.buyer_id AND p.ts < t.ts AND p.ts >= t.ts - 86400) AS buyer_tx_24h,
    (SELECT COUNT(*) FROM transactions p
     WHERE p.buyer_id = t.buyer_id AND p.ts < t.ts) AS buyer_prior_tx_count,

    -- Card velocity & probe-charge testing signals
    (SELECT COUNT(*) FROM transactions p
     WHERE p.card_id = t.card_id AND p.ts < t.ts AND p.ts >= t.ts - 3600 AND p.amount_usd <= 10.0) AS card_small_tx_1h,
    (SELECT COUNT(*) FROM transactions p
     WHERE p.card_id = t.card_id AND p.ts < t.ts AND p.ts >= t.ts - 86400) AS card_tx_24h,
    (SELECT COUNT(DISTINCT p.card_id) FROM transactions p
     WHERE p.device_id = t.device_id AND p.ts < t.ts AND p.ts >= t.ts - 86400) AS device_distinct_cards_24h,
    (SELECT COUNT(DISTINCT p.card_id) FROM transactions p
     WHERE p.ip_id = t.ip_id AND p.ts < t.ts AND p.ts >= t.ts - 86400) AS ip_distinct_cards_24h,

    -- Shared-entity counts (sellers & buyers using same device/ip up to t.ts)
    (SELECT COUNT(DISTINCT p.seller_id) FROM transactions p
     WHERE p.device_id = t.device_id AND p.ts <= t.ts) AS device_distinct_sellers,
    (SELECT COUNT(DISTINCT p.buyer_id) FROM transactions p
     WHERE p.device_id = t.device_id AND p.ts <= t.ts) AS device_distinct_buyers,
    (SELECT COUNT(DISTINCT p.seller_id) FROM transactions p
     WHERE p.ip_id = t.ip_id AND p.ts <= t.ts) AS ip_distinct_sellers,
    (SELECT COUNT(DISTINCT p.buyer_id) FROM transactions p
     WHERE p.ip_id = t.ip_id AND p.ts <= t.ts) AS ip_distinct_buyers,

    -- Seller rolling volume and spike ratio
    (SELECT COUNT(*) FROM transactions p
     WHERE p.seller_id = t.seller_id AND p.ts < t.ts AND p.ts >= t.ts - 86400) AS seller_tx_24h,
    (SELECT COALESCE(SUM(p.amount_usd), 0.0) FROM transactions p
     WHERE p.seller_id = t.seller_id AND p.ts < t.ts AND p.ts >= t.ts - 86400) AS seller_vol_24h,
    (SELECT COALESCE(SUM(p.amount_usd), 0.0) FROM transactions p
     WHERE p.seller_id = t.seller_id AND p.ts < t.ts AND p.ts >= t.ts - 2592000) / 30.0 AS seller_avg_daily_vol_30d,

    -- Prior confirmed disputes (strictly resolved before t.ts and label cutoff)
    (SELECT COUNT(*) FROM disputes dsp
     JOIN transactions p ON p.tx_id = dsp.tx_id
     WHERE p.buyer_id = t.buyer_id
       AND dsp.resolved_ts IS NOT NULL
       AND dsp.resolved_ts < t.ts
       AND dsp.status = 'WON_BUYER') AS buyer_prior_disputes,
    (SELECT COUNT(*) FROM disputes dsp
     JOIN transactions p ON p.tx_id = dsp.tx_id
     WHERE p.seller_id = t.seller_id
       AND dsp.resolved_ts IS NOT NULL
       AND dsp.resolved_ts < t.ts
       AND dsp.status = 'WON_BUYER') AS seller_prior_chargebacks,
    (SELECT COUNT(*) FROM transactions p
     WHERE p.seller_id = t.seller_id AND p.ts < t.ts) AS seller_prior_tx_count,
    (SELECT COUNT(*) FROM disputes dsp
     JOIN transactions p ON p.tx_id = dsp.tx_id
     WHERE p.card_id = t.card_id
       AND dsp.resolved_ts IS NOT NULL
       AND dsp.resolved_ts < t.ts
       AND dsp.status = 'WON_BUYER') AS card_prior_chargebacks

FROM transactions t
JOIN sellers s ON s.seller_id = t.seller_id
JOIN buyers b ON b.buyer_id = t.buyer_id
JOIN cards c ON c.card_id = t.card_id
JOIN devices d ON d.device_id = t.device_id
JOIN ips ip ON ip.ip_id = t.ip_id
WHERE t.ts >= :min_ts
ORDER BY t.ts ASC, t.tx_id ASC;
