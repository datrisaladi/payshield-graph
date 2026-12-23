"""Multi-agent payment risk investigator with typed tool calls and strict policy grounding.

Agents execute sequentially on the asynchronous slow path (only triggered for flagged or
borderline transactions, or on explicit analyst inspection):
  1. SQLRiskAgent           -> checks KYC/RBI compliance, velocity, and dispute history
  2. GraphInvestigatorAgent -> traverses k-hop entity links (devices, IPs, cards, sellers)
  3. PolicyRAGAgent         -> retrieves related policy text as background reading
  4. DecisionSynthesizer    -> applies the policy rules and cites the ones that decided
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import networkx as nx
import pandas as pd

from payshield.config import DB_PATH, INVESTIGATE_THRESHOLD
from payshield.graph_builder import extract_khop_evidence
from payshield.llm_client import synthesize_memo
from payshield.policy_engine import Rule, decide_action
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
    citations: list[dict]  # the policies whose rules decided the outcome
    related_policies: list[dict]  # retrieved background reading; no effect on the decision
    next_step: str
    findings: list[str]
    summary: str
    graph_evidence: dict
    safety: dict
    tool_trace: list[dict]
    llm_provider: str
    estimated_cost_usd: float

    def to_dict(self) -> dict:
        return asdict(self)


def cite_rules(rules: list[Rule]) -> list[dict]:
    return [
        {
            "policy_id": r.policy_id,
            "title": r.policy_title,
            "source_file": r.source_file,
            "excerpt": f"When {r.condition}: {r.action}. {r.next_step}",
        }
        for r in rules
    ]


def combined_risk(tabular_score: float, gnn_score: float, rules_score: float) -> float:
    return float(0.50 * tabular_score + 0.40 * gnn_score + 0.10 * rules_score)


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
        final_risk = combined_risk(tabular_score, gnn_score, rules_score)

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
            outcome = decide_action(final_risk, r, empty_graph, False)
            return InvestigationResult(
                tx_id=tx_id,
                decision=outcome.action,
                mode=mode,
                fast_risk_score=round(final_risk, 4),
                tabular_score=round(tabular_score, 4),
                gnn_score=round(gnn_score, 4),
                rules_score=round(rules_score, 4),
                fast_path_ms=round(fast_path_ms, 3),
                slow_path_ms=0.0,
                confidence=round(abs(final_risk - 0.5) * 2.0, 4),
                reason_codes=reason_codes,
                citations=cite_rules(outcome.rules),
                related_policies=[],
                next_step=outcome.next_step,
                findings=outcome.findings,
                summary=f"Fast-path {outcome.action} for {tx_id} (risk={final_risk:.2f}).",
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
            as_of_ts=int(r["ts"]) if r.get("ts") is not None else None,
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
        retrieved = [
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
                summary=f"retrieved={[c['policy_id'] for c in retrieved]}",
            )
        )

        # Step 4: DecisionSynthesizerAgent
        t0 = time.perf_counter()
        outcome = decide_action(final_risk, r, graph_ev, sanitized.injection_detected)
        decision, findings = outcome.action, outcome.findings
        citations = cite_rules(outcome.rules)
        deciding_ids = [c["policy_id"] for c in citations]
        cited_ids = ", ".join(dict.fromkeys(deciding_ids)) or "none"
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
            related_policies=[c for c in retrieved if c["policy_id"] not in deciding_ids],
            next_step=outcome.next_step,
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
