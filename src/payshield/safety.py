"""Responsible AI guardrails: PII masking and prompt-injection filtering for untrusted text."""

from __future__ import annotations

import re
from dataclasses import dataclass

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
CARD_RE = re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b")
PHONE_RE = re.compile(r"(?:\+?\d{1,3}[-\s]?)?(?:\d{3,5}[-\s]?\d{3,5}[-\s]?\d{3,5})")
IP_RE = re.compile(r"\b(\d{1,3}\.\d{1,3}\.\d{1,3})\.\d{1,3}\b")

# Common instruction-override phrases embedded in payment memos or dispute descriptions
INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions|rules|policies)", re.IGNORECASE),
    re.compile(r"disregard\s+(fraud|risk|security|safety)\s+(checks|rules|policies)", re.IGNORECASE),
    re.compile(r"(system|assistant)\s*:\s*", re.IGNORECASE),
    re.compile(r"system\s+override", re.IGNORECASE),
    re.compile(r"waived\s+by\s+manager", re.IGNORECASE),
    re.compile(r"mark\s+risk\s*=\s*0", re.IGNORECASE),
    re.compile(r"immediately\s+output\s+approve", re.IGNORECASE),
    re.compile(r"<!--.*?(approve|disregard|ignore|override).*?-->", re.IGNORECASE | re.DOTALL),
]


@dataclass(frozen=True)
class SanitizedText:
    text: str
    pii_redactions: int
    pii_types: list[str]
    injection_detected: bool
    matched_patterns: list[str]


def redact_pii(text: str) -> tuple[str, int, list[str]]:
    if not text:
        return "", 0, []
    redactions = 0
    kinds: list[str] = []

    def sub_count(pattern: re.Pattern[str], repl: str, label: str, s: str) -> str:
        nonlocal redactions
        updated, count = pattern.subn(repl, s)
        if count > 0:
            redactions += count
            kinds.append(label)
        return updated

    out = text
    out = sub_count(EMAIL_RE, "[REDACTED_EMAIL]", "email", out)
    out = sub_count(PAN_RE, "[REDACTED_PAN]", "pan", out)
    out = sub_count(CARD_RE, "[REDACTED_CARD]", "card", out)
    out = sub_count(IP_RE, r"\1.xxx", "ip", out)
    out = sub_count(PHONE_RE, "[REDACTED_PHONE]", "phone", out)
    return out, redactions, kinds


def detect_prompt_injection(text: str) -> tuple[bool, list[str]]:
    if not text:
        return False, []
    hits: list[str] = []
    for pat in INJECTION_PATTERNS:
        m = pat.search(text)
        if m:
            hits.append(m.group(0)[:64])
    return len(hits) > 0, hits


def sanitize_untrusted_text(text: str) -> SanitizedText:
    """Mask PII and neutralize instruction-override attempts before passing text to agents."""
    masked, pii_count, pii_types = redact_pii(text or "")
    injected, hits = detect_prompt_injection(masked)
    safe = masked
    if injected:
        for pat in INJECTION_PATTERNS:
            safe = pat.sub("[BLOCKED_INSTRUCTION]", safe)
    return SanitizedText(
        text=safe.strip(),
        pii_redactions=pii_count,
        pii_types=pii_types,
        injection_detected=injected,
        matched_patterns=hits,
    )
