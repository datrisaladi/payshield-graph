"""FastAPI service exposing fast-path scoring, slow-path GraphRAG investigations, and benchmarks."""

from __future__ import annotations

import json
import sqlite3
import time
from functools import lru_cache

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from payshield.agents import PaymentRiskInvestigator
from payshield.config import DB_PATH, REPORTS_DIR, STATIC_DIR
from payshield.eval.benchmark import run_benchmark
from payshield.graph_builder import extract_khop_evidence, shared_seller_evidence
from payshield.models.tabular_model import explain_tabular_row
from payshield.pipeline import RuntimeContext, load_runtime
from payshield.policy_engine import ACTIONS, decide_action
from payshield.safety import detect_prompt_injection
from payshield.simulate import NewPayment, simulate_payment
from payshield.what_if import explain_what_if

app = FastAPI(title="PayShield Graph API", version="0.1.0")

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@lru_cache(maxsize=1)
def get_ctx() -> RuntimeContext:
    return load_runtime(DB_PATH)


@lru_cache(maxsize=1)
def get_decisions() -> dict[int, str]:
    """Decision for every recent (test period) payment, keyed by row number."""
    ctx = get_ctx()
    decisions = {}
    for idx in map(int, ctx.prepared.splits.test_idx):
        row = ctx.prepared.df.iloc[idx].to_dict()
        evidence = shared_seller_evidence(ctx.entity_graph, row["device_id"], row["ip_id"], int(row["ts"]))
        injected = detect_prompt_injection(str(row["memo"]))[0]
        decisions[idx] = decide_action(float(ctx.ensemble_scores[idx]), row, evidence, injected).action
    return decisions


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict:
    ctx = get_ctx()
    return {
        "status": "ok",
        "transactions": len(ctx.prepared.df),
        "graph_nodes": ctx.entity_graph.number_of_nodes(),
        "graph_edges": ctx.entity_graph.number_of_edges(),
        "gnn_device": ctx.gnn.device_used,
    }


@app.get("/api/transactions")
def list_transactions(
    decision: str = Query("all"),
    scenario: str = Query("all"),
    limit: int = Query(60, ge=5, le=200),
) -> dict:
    """List recent payments, those needing the most attention first."""
    ctx = get_ctx()
    df = ctx.prepared.df
    decisions = get_decisions()
    rows = []
    for idx, action in decisions.items():
        if decision != "all" and action != decision:
            continue
        r = df.iloc[idx]
        if scenario != "all" and r["scenario"] != scenario:
            continue
        rows.append(
            {
                "tx_id": str(r["tx_id"]),
                "seller_id": str(r["seller_id"]),
                "seller_country": str(r["seller_country"]),
                "seller_kyc_status": str(r["seller_kyc_status"]),
                "buyer_id": str(r["buyer_id"]),
                "buyer_country": str(r["buyer_home_country"]),
                "decision": action,
                "amount_usd": round(float(r["amount_usd"]), 2),
                "currency": str(r["currency"]),
                "scenario": str(r["scenario"]),
                "is_fraud": int(r["is_fraud"]),
                "risk_score": round(float(ctx.ensemble_scores[int(idx)]), 4),
                "tabular_score": round(float(ctx.tabular_scores[int(idx)]), 4),
                "gnn_score": round(float(ctx.gnn_scores[int(idx)]), 4),
                "rules_score": round(float(ctx.rules_scores[int(idx)]), 4),
            }
        )
    rows.sort(key=lambda x: (ACTIONS.index(x["decision"]), x["risk_score"]), reverse=True)
    totals = {action: sum(1 for a in decisions.values() if a == action) for action in ACTIONS}
    return {"count": len(rows[:limit]), "total_matching": len(rows), "totals": totals, "transactions": rows[:limit]}


@app.get("/api/outcomes")
def outcomes() -> dict:
    """Compare final decisions with what each recent payment turned out to be."""
    df = get_ctx().prepared.df
    groups: dict[str, dict[str, int]] = {g: dict.fromkeys(ACTIONS, 0) for g in ("fraud", "honest", "honest_new_in_seller")}
    for idx, action in get_decisions().items():
        r = df.iloc[idx]
        # Incomplete documents are held on purpose, so they are not counted as honest payments stopped
        if r["scenario"] == "compliance_incomplete_kyc":
            continue
        groups["fraud" if r["is_fraud"] else "honest"][action] += 1
        if not r["is_fraud"] and r["seller_segment"] == "new_in_seller":
            groups["honest_new_in_seller"][action] += 1
    return groups


@app.post("/api/investigate/{tx_id}")
def investigate_tx(
    tx_id: str,
    shadow: bool = Query(False),
    force_slow_path: bool = Query(True),
) -> dict:
    ctx = get_ctx()
    idx = ctx.tx_to_row.get(tx_id)
    if idx is None:
        raise HTTPException(status_code=404, detail=f"Transaction {tx_id} not found")

    t0 = time.perf_counter()
    row = ctx.prepared.df.iloc[idx]
    reasons = explain_tabular_row(ctx.tabular, row, top_k=5)
    fast_ms = (time.perf_counter() - t0) * 1000

    investigator = PaymentRiskInvestigator(ctx.retriever, ctx.entity_graph, db_path=DB_PATH)
    res = investigator.investigate(
        row=row,
        tabular_score=float(ctx.tabular_scores[idx]),
        gnn_score=float(ctx.gnn_scores[idx]),
        rules_score=float(ctx.rules_scores[idx]),
        reason_codes=reasons,
        fast_path_ms=fast_ms,
        mode="SHADOW" if shadow else "LIVE",
        force_slow_path=force_slow_path,
        persist_audit=True,
    )
    payload = res.to_dict()
    payload["payment"] = {
        "amount_usd": float(row["amount_usd"]),
        "buyer_country": str(row["buyer_home_country"]),
        "seller_country": str(row["seller_country"]),
        "seller_id": str(row["seller_id"]),
    }
    payload["ground_truth"] = {"is_fraud": int(row["is_fraud"]), "scenario": str(row["scenario"])}
    return payload


@app.post("/api/simulate")
def simulate(payment: NewPayment) -> dict:
    """Score a payment typed in by the user. Nothing is written to the database."""
    return simulate_payment(get_ctx(), payment, db_path=DB_PATH)


@app.post("/api/what-if")
def what_if(payment: NewPayment) -> dict:
    """Find which changes to a payment would lead to approval. Nothing is written to the database."""
    return explain_what_if(get_ctx(), payment, db_path=DB_PATH)


@app.get("/api/graph/{tx_id}")
def get_subgraph(tx_id: str, k: int = Query(2, ge=1, le=3)) -> dict:
    ctx = get_ctx()
    idx = ctx.tx_to_row.get(tx_id)
    if idx is None:
        raise HTTPException(status_code=404, detail=f"Transaction {tx_id} not found")
    r = ctx.prepared.df.iloc[idx]
    return extract_khop_evidence(
        ctx.entity_graph,
        seller_id=str(r["seller_id"]),
        buyer_id=str(r["buyer_id"]),
        device_id=str(r["device_id"]),
        ip_id=str(r["ip_id"]),
        card_id=str(r["card_id"]),
        k=k,
        max_nodes=30,
        as_of_ts=int(r["ts"]),
    )


@app.get("/api/benchmarks")
def get_benchmarks() -> dict:
    json_path = REPORTS_DIR / "latest_benchmark.json"
    if json_path.exists():
        return json.loads(json_path.read_text(encoding="utf-8"))
    return run_benchmark(DB_PATH, write_reports=True)


@app.get("/api/audit")
def list_audit(limit: int = Query(25, ge=1, le=100)) -> dict:
    with sqlite3.connect(str(DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM audit_logs ORDER BY audit_id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return {"logs": [dict(r) for r in rows]}
