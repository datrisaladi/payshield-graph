"""Multi-agent payment risk investigator with typed tool calls and strict policy grounding.

Agents execute sequentially on the asynchronous slow path (only triggered for flagged or
borderline transactions, or on explicit analyst inspection):
  1. SQLRiskAgent           -> checks KYC/RBI compliance, velocity, and dispute history
  2. GraphInvestigatorAgent -> traverses k-hop entity links (devices, IPs, cards, sellers)
  3. PolicyRAGAgent         -> retrieves matching risk policy clauses via hybrid GraphRAG
  4. DecisionSynthesizer    -> applies guardrails and outputs a cited, structured decision memo
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import networkx as nx
import pandas as pd

from payshield.config import (
    DB_PATH,
    INVESTIGATE_THRESHOLD,
    THRESH_BLOCK,
    THRESH_HOLD,
    THRESH_STEP_UP,
)
from payshield.graph_builder import extract_khop_evidence
from payshield.llm_client import synthesize_memo
from payshield.rag import HybridPolicyRetriever
from payshield.safety import sanitize_untrusted_text


@dataclass
class ToolCallTrace:
    agent: str
    tool: str
    latency_ms: float
    status: str
    summary: str


@dataclass
class InvestigationResult:
    tx_id: str
    decision: str
    mode: str
    fast_risk_score: float
    tabular_score: float
    gnn_score: float
    rules_score: float
    fast_path_ms: float
    slow_path_ms: float
    confidence: float
    reason_codes: list[dict]
    citations: list[dict]
    findings: list[str]
    summary: str
    graph_evidence: dict
    safety: dict
    tool_trace: list[dict]
    llm_provider: str
    estimated_cost_usd: float

    def to_dict(self) -> dict:
        return asdict(self)


def decide_action(
    risk_score: float,
    row: dict,
    graph_evidence: dict,
    injection_detected: bool,
) -> tuple[str, list[str]]:
    """Map calibrated model score + hard KYC/safety invariants into a discrete action."""
    findings: list[str] = []

    missing_in_kyc = (
        row.get("seller_country") == "IN"
        and (
            row.get("seller_account_type") != "BUSINESS"
            or int(row.get("seller_pan_verified", 0)) == 0
            or int(row.get("seller_has_purpose_code", 0)) == 0
        )
    )
    lite_kyc_over_cap = (
        row.get("seller_country") == "IN"
        and row.get("seller_kyc_status") == "LITE_KYC"
        and float(row.get("amount_usd", 0.0)) > 1000.0
    )

    shared_sellers_dev = len(graph_evidence.get("shared_device_sellers", []))
    shared_sellers_ip = len(graph_evidence.get("shared_ip_sellers", []))
    card_testing = int(row.get("card_small_tx_1h", 0)) >= 2 and float(row.get("amount_usd", 0.0)) >= 150.0
    ato_pattern = (
        int(row.get("buyer_new_device", 0)) == 1
        and int(row.get("ip_country_mismatch", 0)) == 1
        and float(row.get("amount_vs_buyer_median", 1.0)) >= 2.8
    )
    dispute_abuse = int(row.get("buyer_prior_disputes", 0)) >= 2
    ring_signal = shared_sellers_dev >= 2 or shared_sellers_ip >= 2

    if missing_in_kyc:
        findings.append("India cross-border seller is missing Business status, verified PAN, or RBI purpose code.")
    if lite_kyc_over_cap:
        findings.append("India seller on LITE_KYC exceeded the $1,000 threshold and needs Full KYC upgrade.")
    if card_testing:
        findings.append(f"Detected {int(row.get('card_small_tx_1h', 0))} low-value probe charges on card within 1h before a larger payment.")
    if ato_pattern:
        findings.append("Buyer account used a new device from a mismatched IP country with a large spend spike.")
    if ring_signal:
        findings.append(
            f"Distinct KYC-verified sellers share infrastructure (device sellers={shared_sellers_dev}, IP sellers={shared_sellers_ip})."
        )
    if dispute_abuse:
        findings.append(f"Buyer has {int(row.get('buyer_prior_disputes', 0))} prior resolved disputes won against sellers.")
    if injection_detected:
        findings.append("Prompt-injection attempt detected inside untrusted memo text; text instructions were blocked.")

    # Hard compliance hold before fraud-block escalation
    if missing_in_kyc and risk_score < THRESH_BLOCK:
        return "HOLD_REVIEW", findings

    # Honest new Indian freelancer protection per POL-FAIR-06
    clean_new_freelancer = (
        row.get("seller_country") == "IN"
        and float(row.get("seller_age_days", 99.0)) < 30.0
        and not missing_in_kyc
        and not card_testing
        and not ato_pattern
        and not ring_signal
        and not dispute_abuse
        and not injection_detected
        and int(row.get("ip_is_vpn_proxy", 0)) == 0
        and int(row.get("device_is_emulator", 0)) == 0
        and risk_score < THRESH_HOLD
    )
    if clean_new_freelancer:
        if lite_kyc_over_cap:
            findings.append("Clean graph and buyer signals on new India seller; route to step-up KYC upgrade rather than block.")
            return "STEP_UP_VERIFY", findings
        findings.append("New India seller passed KYC with clean buyer/device graph signals; protected from blunt new-seller freeze.")
        return "APPROVE", findings

    # Card-testing sequence warrants immediate block
    if card_testing and risk_score >= 0.45:
        return "BLOCK", findings

    if injection_detected and risk_score >= 0.25 and risk_score < THRESH_BLOCK:
        return "HOLD_REVIEW", findings

    if risk_score >= THRESH_BLOCK:
        return "BLOCK", findings
    if risk_score >= THRESH_HOLD or (ring_signal and risk_score >= 0.40):
        return "HOLD_REVIEW", findings
    if risk_score >= THRESH_STEP_UP or ato_pattern or dispute_abuse or lite_kyc_over_cap:
        return "STEP_UP_VERIFY", findings

    if not findings:
        findings.append("No elevated SQL velocity, KYC, or graph collusion signals detected.")
    return "APPROVE", findings


class PaymentRiskInvestigator:
    """Orchestrates fast-path scoring checks and slow-path GraphRAG multi-agent investigations."""

    def __init__(self, retriever: HybridPolicyRetriever, entity_graph: nx.Graph, db_path: Path = DB_PATH) -> None:
        self.retriever = retriever
        self.entity_graph = entity_graph
        self.db_path = db_path

    def investigate(
        self,
        row: pd.Series | dict,
        tabular_score: float,
        gnn_score: float,
        rules_score: float,
        reason_codes: list[dict],
        fast_path_ms: float = 0.0,
        mode: str = "LIVE",
        force_slow_path: bool = True,
        persist_audit: bool = False,
        llm_provider: str | None = None,
    ) -> InvestigationResult:
        r = row.to_dict() if isinstance(row, pd.Series) else dict(row)
        tx_id = str(r["tx_id"])
        final_risk = float(0.50 * tabular_score + 0.40 * gnn_score + 0.10 * rules_score)

        trace: list[ToolCallTrace] = []
        slow_start = time.perf_counter()

        # Step 0: Safety & PII sanitization on untrusted memo text
        t0 = time.perf_counter()
        sanitized = sanitize_untrusted_text(str(r.get("memo", "")))
        trace.append(
            ToolCallTrace(
                agent="SafetyGuard",
                tool="sanitize_untrusted_text",
                latency_ms=round((time.perf_counter() - t0) * 1000, 3),
                status="ALERT" if sanitized.injection_detected else "OK",
                summary=f"pii_redactions={sanitized.pii_redactions}, injection={sanitized.injection_detected}",
            )
        )

        # Fast-path exit when payment looks clean and analyst didn't request deep review
        if not force_slow_path and final_risk < INVESTIGATE_THRESHOLD and not sanitized.injection_detected:
            empty_graph = {"k": 0, "node_count": 0, "edge_count": 0, "shared_device_sellers": [], "shared_ip_sellers": [], "confirmed_cb_links": 0, "nodes": [], "edges": []}
            decision, findings = decide_action(final_risk, r, empty_graph, False)
            return InvestigationResult(
                tx_id=tx_id,
                decision=decision,
                mode=mode,
                fast_risk_score=round(final_risk, 4),
                tabular_score=round(tabular_score, 4),
                gnn_score=round(gnn_score, 4),
                rules_score=round(rules_score, 4),
                fast_path_ms=round(fast_path_ms, 3),
                slow_path_ms=0.0,
                confidence=round(abs(final_risk - 0.5) * 2.0, 4),
                reason_codes=reason_codes,
                citations=[],
                findings=findings,
                summary=f"Fast-path {decision} for {tx_id} (risk={final_risk:.2f}).",
                graph_evidence=empty_graph,
                safety={
                    "pii_redactions": sanitized.pii_redactions,
                    "pii_types": sanitized.pii_types,
                    "injection_detected": False,
                    "sanitized_memo": sanitized.text,
                },
                tool_trace=[asdict(t) for t in trace],
                llm_provider="fast-path-skip",
                estimated_cost_usd=0.0,
            )

        # Step 1: SQLRiskAgent
        t0 = time.perf_counter()
        sql_summary = (
            f"seller={r['seller_id']} ({r['seller_country']}, {r['seller_account_type']}, {r['seller_kyc_status']}), "
            f"buyer={r['buyer_id']} (new_dev={int(r.get('buyer_new_device', 0))}, disputes={int(r.get('buyer_prior_disputes', 0))}), "
            f"amt=${float(r['amount_usd']):.2f}, card_probes_1h={int(r.get('card_small_tx_1h', 0))}"
        )
        trace.append(
            ToolCallTrace(
                agent="SQLRiskAgent",
                tool="query_point_in_time_features",
                latency_ms=round((time.perf_counter() - t0) * 1000, 3),
                status="OK",
                summary=sql_summary,
            )
        )

        # Step 2: GraphInvestigatorAgent (2-hop ego subgraph)
        t0 = time.perf_counter()
        graph_ev = extract_khop_evidence(
            self.entity_graph,
            seller_id=str(r["seller_id"]),
            buyer_id=str(r["buyer_id"]),
            device_id=str(r["device_id"]),
            ip_id=str(r["ip_id"]),
            card_id=str(r["card_id"]),
            k=2,
            max_nodes=28,
        )
        trace.append(
            ToolCallTrace(
                agent="GraphInvestigatorAgent",
                tool="extract_khop_subgraph",
                latency_ms=round((time.perf_counter() - t0) * 1000, 3),
                status="OK",
                summary=f"nodes={graph_ev['node_count']}, edges={graph_ev['edge_count']}, shared_dev_sellers={len(graph_ev['shared_device_sellers'])}, shared_ip_sellers={len(graph_ev['shared_ip_sellers'])}, cb_links={graph_ev['confirmed_cb_links']}",
            )
        )

        # Step 3: PolicyRAGAgent (hybrid GraphRAG retrieval)
        t0 = time.perf_counter()
        query_input = dict(r)
        query_input["injection_detected"] = int(sanitized.injection_detected)
        rag_query = self.retriever.build_graphrag_query(query_input, graph_ev, reason_codes)
        hits = self.retriever.retrieve(rag_query, top_k=3)
        citations = [
            {
                "policy_id": h.policy_id,
                "title": h.title,
                "source_file": h.source_file,
                "score": h.score,
                "excerpt": h.excerpt,
            }
            for h in hits
        ]
        trace.append(
            ToolCallTrace(
                agent="PolicyRAGAgent",
                tool="hybrid_policy_search",
                latency_ms=round((time.perf_counter() - t0) * 1000, 3),
                status="OK",
                summary=f"retrieved={[c['policy_id'] for c in citations]}",
            )
        )

        # Step 4: DecisionSynthesizerAgent
        t0 = time.perf_counter()
        decision, findings = decide_action(final_risk, r, graph_ev, sanitized.injection_detected)
        cited_ids = ", ".join(c["policy_id"] for c in citations) if citations else "none"
        offline_summary = (
            f"Decision: {decision} (risk={final_risk:.2f}; tabular={tabular_score:.2f}, gnn={gnn_score:.2f}). "
            f"Key evidence: {' '.join(findings[:2])} "
            f"Policies cited: {cited_ids}."
        )
        prompt = (
            f"Transaction {tx_id} (${float(r['amount_usd']):.2f} {r.get('currency', 'USD')}). "
            f"Action determined by policy engine: {decision}. Risk score: {final_risk:.2f}. "
            f"Sanitized memo (untrusted): {sanitized.text}. "
            f"Findings: {findings}. Policies: {cited_ids}."
        )
        synth = synthesize_memo(prompt, offline_summary, provider=llm_provider)
        trace.append(
            ToolCallTrace(
                agent="DecisionSynthesizerAgent",
                tool="synthesize_risk_memo",
                latency_ms=round((time.perf_counter() - t0) * 1000, 3),
                status="OK",
                summary=f"provider={synth.provider}, decision={decision}",
            )
        )

        slow_path_ms = (time.perf_counter() - slow_start) * 1000
        confidence = min(0.99, max(0.51, abs(final_risk - 0.5) * 1.9 + (0.05 if citations else 0.0)))

        if persist_audit:
            self._write_audit(tx_id, int(time.time()), mode, decision, final_risk, fast_path_ms, slow_path_ms, sanitized.injection_detected, sanitized.pii_redactions, synth.summary)

        return InvestigationResult(
            tx_id=tx_id,
            decision=decision,
            mode=mode,
            fast_risk_score=round(final_risk, 4),
            tabular_score=round(tabular_score, 4),
            gnn_score=round(gnn_score, 4),
            rules_score=round(rules_score, 4),
            fast_path_ms=round(fast_path_ms, 3),
            slow_path_ms=round(slow_path_ms, 3),
            confidence=round(confidence, 4),
            reason_codes=reason_codes,
            citations=citations,
            findings=findings,
            summary=synth.summary,
            graph_evidence=graph_ev,
            safety={
                "pii_redactions": sanitized.pii_redactions,
                "pii_types": sanitized.pii_types,
                "injection_detected": sanitized.injection_detected,
                "matched_patterns": sanitized.matched_patterns,
                "sanitized_memo": sanitized.text,
            },
            tool_trace=[asdict(t) for t in trace],
            llm_provider=synth.provider,
            estimated_cost_usd=synth.estimated_cost_usd,
        )

    def _write_audit(
        self,
        tx_id: str,
        created_ts: int,
        mode: str,
        decision: str,
        final_risk: float,
        fast_path_ms: float,
        slow_path_ms: float,
        injection_detected: bool,
        pii_redactions: int,
        summary: str,
    ) -> None:
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.execute(
                """
                INSERT INTO audit_logs
                (tx_id, created_ts, mode, decision, final_risk, fast_path_ms, slow_path_ms, injection_detected, pii_redactions, summary)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (tx_id, created_ts, mode, decision, float(final_risk), float(fast_path_ms), float(slow_path_ms), int(injection_detected), int(pii_redactions), summary),
            )
            conn.commit()
