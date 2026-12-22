-- PayShield Graph relational schema (SQLite)
-- Enforces realistic onboarding/KYC invariants before transactions reach ML scoring.

PRAGMA foreign_keys = ON;

DROP TABLE IF EXISTS audit_logs;
DROP TABLE IF EXISTS disputes;
DROP TABLE IF EXISTS transactions;
DROP TABLE IF EXISTS buyer_devices;
DROP TABLE IF EXISTS cards;
DROP TABLE IF EXISTS sellers;
DROP TABLE IF EXISTS buyers;
DROP TABLE IF EXISTS devices;
DROP TABLE IF EXISTS ips;

CREATE TABLE devices (
    device_id TEXT PRIMARY KEY,
    os_family TEXT NOT NULL,
    is_emulator INTEGER NOT NULL CHECK (is_emulator IN (0, 1)),
    first_seen_ts INTEGER NOT NULL
);

CREATE TABLE ips (
    ip_id TEXT PRIMARY KEY,
    masked_ip TEXT NOT NULL,
    subnet TEXT NOT NULL,
    country TEXT NOT NULL,
    is_vpn_proxy INTEGER NOT NULL CHECK (is_vpn_proxy IN (0, 1)),
    asn_type TEXT NOT NULL
);

CREATE TABLE buyers (
    buyer_id TEXT PRIMARY KEY,
    email TEXT NOT NULL,
    phone TEXT NOT NULL,
    home_country TEXT NOT NULL,
    account_type TEXT NOT NULL CHECK (account_type IN ('GUEST', 'REGISTERED')),
    kyc_status TEXT NOT NULL CHECK (kyc_status IN ('NONE', 'BASIC', 'FULL_KYC')),
    created_ts INTEGER NOT NULL,
    typical_amount REAL NOT NULL
);

CREATE TABLE sellers (
    seller_id TEXT PRIMARY KEY,
    business_name TEXT NOT NULL,
    email TEXT NOT NULL,
    phone TEXT NOT NULL,
    pan_token TEXT,
    country TEXT NOT NULL,
    account_type TEXT NOT NULL CHECK (account_type IN ('PERSONAL', 'BUSINESS')),
    kyc_status TEXT NOT NULL CHECK (kyc_status IN ('PENDING', 'LITE_KYC', 'FULL_KYC')),
    pan_verified INTEGER NOT NULL CHECK (pan_verified IN (0, 1)),
    bank_account_id TEXT NOT NULL UNIQUE, -- 1-to-1 bank account rule
    rbi_purpose_code TEXT,
    category TEXT NOT NULL,
    created_ts INTEGER NOT NULL,
    typical_daily_vol REAL NOT NULL
);

CREATE TABLE cards (
    card_id TEXT PRIMARY KEY,
    buyer_id TEXT NOT NULL,
    card_bin TEXT NOT NULL,
    card_last4 TEXT NOT NULL,
    issuer_country TEXT NOT NULL,
    created_ts INTEGER NOT NULL,
    FOREIGN KEY (buyer_id) REFERENCES buyers (buyer_id)
);

CREATE TABLE buyer_devices (
    buyer_id TEXT NOT NULL,
    device_id TEXT NOT NULL,
    first_seen_ts INTEGER NOT NULL,
    PRIMARY KEY (buyer_id, device_id),
    FOREIGN KEY (buyer_id) REFERENCES buyers (buyer_id),
    FOREIGN KEY (device_id) REFERENCES devices (device_id)
);

CREATE TABLE transactions (
    tx_id TEXT PRIMARY KEY,
    ts INTEGER NOT NULL,
    buyer_id TEXT NOT NULL,
    seller_id TEXT NOT NULL,
    card_id TEXT NOT NULL,
    device_id TEXT NOT NULL,
    ip_id TEXT NOT NULL,
    amount_usd REAL NOT NULL CHECK (amount_usd > 0),
    currency TEXT NOT NULL,
    payment_method TEXT NOT NULL CHECK (payment_method IN ('CARD', 'WALLET', 'GUEST_CARD')),
    memo TEXT NOT NULL,
    is_fraud INTEGER NOT NULL CHECK (is_fraud IN (0, 1)),
    scenario TEXT NOT NULL,
    -- Delayed label feedback: chargebacks confirm days after settlement
    label_confirm_ts INTEGER,
    FOREIGN KEY (buyer_id) REFERENCES buyers (buyer_id),
    FOREIGN KEY (seller_id) REFERENCES sellers (seller_id),
    FOREIGN KEY (card_id) REFERENCES cards (card_id),
    FOREIGN KEY (device_id) REFERENCES devices (device_id),
    FOREIGN KEY (ip_id) REFERENCES ips (ip_id)
);

CREATE TABLE disputes (
    dispute_id TEXT PRIMARY KEY,
    tx_id TEXT NOT NULL UNIQUE,
    filed_ts INTEGER NOT NULL,
    resolved_ts INTEGER,
    reason_code TEXT NOT NULL CHECK (reason_code IN ('UNAUTHORIZED', 'ITEM_NOT_RECEIVED', 'NOT_AS_DESCRIBED')),
    status TEXT NOT NULL CHECK (status IN ('OPEN', 'WON_BUYER', 'WON_SELLER')),
    note TEXT NOT NULL,
    FOREIGN KEY (tx_id) REFERENCES transactions (tx_id)
);

CREATE TABLE audit_logs (
    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
    tx_id TEXT NOT NULL,
    created_ts INTEGER NOT NULL,
    mode TEXT NOT NULL CHECK (mode IN ('LIVE', 'SHADOW')),
    decision TEXT NOT NULL,
    final_risk REAL NOT NULL,
    fast_path_ms REAL NOT NULL,
    slow_path_ms REAL,
    injection_detected INTEGER NOT NULL DEFAULT 0,
    pii_redactions INTEGER NOT NULL DEFAULT 0,
    summary TEXT NOT NULL,
    FOREIGN KEY (tx_id) REFERENCES transactions (tx_id)
);

CREATE INDEX idx_tx_ts ON transactions (ts);
CREATE INDEX idx_tx_buyer_ts ON transactions (buyer_id, ts);
CREATE INDEX idx_tx_seller_ts ON transactions (seller_id, ts);
CREATE INDEX idx_tx_card_ts ON transactions (card_id, ts);
CREATE INDEX idx_tx_device_ts ON transactions (device_id, ts);
CREATE INDEX idx_tx_ip_ts ON transactions (ip_id, ts);
CREATE INDEX idx_disputes_resolved ON disputes (resolved_ts);
