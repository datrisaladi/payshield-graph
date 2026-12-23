"""Decide what to do with a payment by applying the rules written in `data/policies/*.md`.

The policy files are the only place where rules and limits are defined. This module reads them, works
out which signals are present, and applies every matching rule. The strictest matching action wins.

A policy file contains lines such as:
    - Limit `ring_sellers`: `2`. Explanation.
    - When `seller_ring and risk >= 60%`: `HOLD_REVIEW`. What to do next.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from payshield.config import POLICIES_DIR

ACTIONS = ("APPROVE", "STEP_UP_VERIFY", "HOLD_REVIEW", "BLOCK")  # least to most strict
FRAUD_PATTERNS = ("account_takeover", "card_testing", "seller_ring", "dispute_abuse")
SIGNALS = (
    *FRAUD_PATTERNS,
    "documents_missing",
    "lite_kyc_over_limit",
    "repeat_chargebacks",
    "trick_message",
    "known_pattern",
    "honest_new_seller",
)

TITLE_RE = re.compile(r"^# Policy (POL-[A-Z]+-\d+): (.+)$")
LIMIT_RE = re.compile(r"^- Limit `(\w+)`: `([\d.]+)`\. .+$")
RULE_RE = re.compile(r"^- When `([^`]+)`: `(\w+)`\. (.+)$")
RISK_RE = re.compile(r"^risk (>=|<) (\d+)%$")


@dataclass(frozen=True)
class Rule:
    policy_id: str
    policy_title: str
    source_file: str
    condition: str
    action: str
    next_step: str

    def matches(self, signals: dict[str, bool], risk: float) -> bool:
        return all(_term_holds(term, signals, risk) for term in self.condition.split(" and "))


@dataclass(frozen=True)
class PolicySet:
    rules: tuple[Rule, ...]
    limits: dict[str, float]


@dataclass(frozen=True)
class PolicyDecision:
    action: str
    findings: list[str]
    rules: list[Rule]  # the matching rules that require this action

    @property
    def next_step(self) -> str:
        return self.rules[0].next_step if self.rules else "Have a person check the payment before releasing it."


def _term_holds(term: str, signals: dict[str, bool], risk: float) -> bool:
    risk_match = RISK_RE.match(term)
    if risk_match:
        limit = int(risk_match.group(2)) / 100
        return risk >= limit if risk_match.group(1) == ">=" else risk < limit
    if term.startswith("not "):
        return not signals[term[4:]]
    return signals[term]


def parse_policies(policies_dir: Path) -> PolicySet:
    """Read every rule and limit, failing loudly on anything that could be silently ignored."""
    rules: list[Rule] = []
    limits: dict[str, float] = {}
    for path in sorted(policies_dir.glob("*.md")):
        lines = path.read_text(encoding="utf-8").splitlines()
        title = TITLE_RE.match(lines[0]) if lines else None
        if title is None:
            raise ValueError(f"{path.name}: the first line must look like '# Policy POL-NAME-01: Title'")
        for number, line in enumerate(lines, start=1):
            where = f"{path.name} line {number}"
            if line.lstrip().startswith("- Limit"):
                limit = LIMIT_RE.match(line)
                if limit is None:
                    raise ValueError(f"{where}: cannot read this limit: {line}")
                if limit.group(1) in limits:
                    raise ValueError(f"{where}: limit `{limit.group(1)}` is defined twice")
                limits[limit.group(1)] = float(limit.group(2))
            elif line.lstrip().startswith("- When"):
                rule = RULE_RE.match(line)
                if rule is None:
                    raise ValueError(f"{where}: cannot read this rule: {line}")
                condition, action, next_step = rule.groups()
                if action not in ACTIONS:
                    raise ValueError(f"{where}: unknown action `{action}`")
                for term in condition.split(" and "):
                    if not RISK_RE.match(term) and term.removeprefix("not ") not in SIGNALS:
                        raise ValueError(f"{where}: unknown signal `{term}`")
                rules.append(Rule(title.group(1), title.group(2), path.name, condition, action, next_step))
    return PolicySet(tuple(rules), limits)


@lru_cache(maxsize=1)
def get_policies() -> PolicySet:
    return parse_policies(POLICIES_DIR)


def missing_documents(row: dict) -> list[str]:
    if row.get("seller_country") != "IN":
        return []
    missing = []
    if row.get("seller_account_type") != "BUSINESS":
        missing.append("Business account")
    if int(row.get("seller_pan_verified", 0)) == 0:
        missing.append("verified PAN")
    if int(row.get("seller_has_purpose_code", 0)) == 0:
        missing.append("RBI purpose code")
    return missing


def linked_seller_count(graph_evidence: dict) -> int:
    return max(len(graph_evidence.get("shared_device_sellers", [])), len(graph_evidence.get("shared_ip_sellers", [])))


def detect_signals(row: dict, graph_evidence: dict, injection_detected: bool, limits: dict[str, float]) -> dict[str, bool]:
    india = row.get("seller_country") == "IN"
    amount = float(row.get("amount_usd", 0.0))
    s = {
        "documents_missing": bool(missing_documents(row)),
        "lite_kyc_over_limit": india and row.get("seller_kyc_status") == "LITE_KYC" and amount > limits["lite_kyc_max_usd"],
        "account_takeover": (
            int(row.get("buyer_new_device", 0)) == 1
            and int(row.get("ip_country_mismatch", 0)) == 1
            and float(row.get("amount_vs_buyer_median", 1.0)) >= limits["takeover_amount_multiple"]
        ),
        "card_testing": int(row.get("card_small_tx_1h", 0)) >= limits["probe_payments"] and amount >= limits["probe_follow_up_usd"],
        "seller_ring": linked_seller_count(graph_evidence) >= limits["ring_sellers"],
        "repeat_chargebacks": int(row.get("seller_prior_chargebacks", 0)) >= limits["seller_chargebacks"],
        "dispute_abuse": (
            int(row.get("buyer_prior_disputes", 0)) >= limits["won_claims"]
            and float(row.get("buyer_dispute_rate", 0.0)) >= limits["won_claims_share"]
        ),
        "trick_message": injection_detected,
    }
    s["known_pattern"] = any(s[name] for name in FRAUD_PATTERNS)
    s["honest_new_seller"] = (
        india
        and float(row.get("seller_age_days", 9999.0)) < limits["new_seller_days"]
        and not (s["documents_missing"] or s["known_pattern"] or s["trick_message"])
        and int(row.get("ip_is_vpn_proxy", 0)) == 0
        and int(row.get("device_is_emulator", 0)) == 0
    )
    return s


def describe_signals(signals: dict[str, bool], row: dict, graph_evidence: dict, action: str) -> list[str]:
    """Explain what was found in words that need no knowledge of the system."""
    found: list[str] = []
    if signals["documents_missing"]:
        found.append(f"The seller's documents are incomplete. Missing: {', '.join(missing_documents(row))}.")
    if signals["lite_kyc_over_limit"]:
        found.append("The seller has only Lite KYC, and this payment is above the Lite KYC limit.")
    if signals["account_takeover"]:
        times = float(row["amount_vs_buyer_median"])
        found.append(f"The buyer is on a new device, in an unusual country, and paying about {times:.0f} times their usual amount.")
    if signals["card_testing"]:
        found.append(f"The card made {int(row['card_small_tx_1h'])} tiny payments in the hour before this larger one.")
    if signals["seller_ring"]:
        found.append(f"{linked_seller_count(graph_evidence)} different sellers share the same device or internet connection.")
        if signals["repeat_chargebacks"]:
            found.append(f"Buyers have already won back {int(row['seller_prior_chargebacks'])} past payments from this seller.")
    if signals["dispute_abuse"]:
        found.append(f"The buyer has already won {int(row['buyer_prior_disputes'])} refund claims, a large share of their purchases.")
    if signals["trick_message"]:
        found.append("The payment note contained a hidden instruction to approve it. The instruction was ignored.")
    if found:
        return found
    if action != "APPROVE":
        return ["This payment looks unusual compared with normal ones, although it matches no known fraud pattern."]
    if signals["honest_new_seller"]:
        return ["The seller is new, but their documents are complete and nothing suspicious was found."]
    return ["Nothing suspicious was found."]


def decide_action(risk_score: float, row: dict, graph_evidence: dict, injection_detected: bool) -> PolicyDecision:
    policies = get_policies()
    signals = detect_signals(row, graph_evidence, injection_detected, policies.limits)
    matching = [rule for rule in policies.rules if rule.matches(signals, risk_score)]
    # A payment that no rule covers goes to a person instead of being approved by accident
    action = max((rule.action for rule in matching), key=ACTIONS.index, default="HOLD_REVIEW")
    return PolicyDecision(
        action=action,
        findings=describe_signals(signals, row, graph_evidence, action),
        rules=[rule for rule in matching if rule.action == action],
    )
