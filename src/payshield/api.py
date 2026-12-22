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
from payshield.graph_builder import extract_khop_evidence
from payshield.models.tabular_model import explain_tabular_row
from payshield.pipeline import RuntimeContext, load_runtime

app = FastAPI(title="PayShield Graph API", version="0.1.0")

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@lru_cache(maxsize=1)
def get_ctx() -> RuntimeContext:
    return load_runtime(DB_PATH)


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
    scenario: str = Query("all"),
    limit: int = Query(60, ge=5, le=200),
    split: str = Query("test"),
) -> dict:
    ctx = get_ctx()
    df = ctx.prepared.df
    indices = ctx.prepared.splits.test_idx if split == "test" else range(len(df))
    rows = []
    for idx in indices:
        r = df.iloc[int(idx)]
        if scenario != "all" and r["scenario"] != scenario:
            continue
        rows.append(
            {
                "tx_id": str(r["tx_id"]),
                "seller_id": str(r["seller_id"]),
                "seller_country": str(r["seller_country"]),
                "seller_kyc_status": str(r["seller_kyc_status"]),
                "buyer_id": str(r["buyer_id"]),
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
    # Show diverse high-signal cases first when viewing all
    if scenario == "all":
        rows.sort(key=lambda x: x["risk_score"], reverse=True)
    return {"count": len(rows[:limit]), "total_matching": len(rows), "transactions": rows[:limit]}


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
    payload["ground_truth"] = {"is_fraud": int(row["is_fraud"]), "scenario": str(row["scenario"])}
    return payload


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
