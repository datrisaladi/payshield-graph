"""Smoke tests for FastAPI endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from payshield.api import app


def test_api_endpoints() -> None:
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_txs = client.get("/api/transactions?limit=10")
    assert r_txs.status_code == 200
    txs = r_txs.json()["transactions"]
    assert len(txs) > 0

    tx_id = txs[0]["tx_id"]
    r_inv = client.post(f"/api/investigate/{tx_id}?shadow=true")
    assert r_inv.status_code == 200
    payload = r_inv.json()
    assert payload["mode"] == "SHADOW"
    assert payload["decision"] in {"APPROVE", "STEP_UP_VERIFY", "HOLD_REVIEW", "BLOCK"}

    r_graph = client.get(f"/api/graph/{tx_id}?k=2")
    assert r_graph.status_code == 200
    assert r_graph.json()["node_count"] >= 1

    r_bench = client.get("/api/benchmarks")
    assert r_bench.status_code == 200
    assert "ablations" in r_bench.json()
