"""Command-line interface for data generation, training, evaluation, investigation, and serving."""

from __future__ import annotations

import argparse
import json
import time

import uvicorn

from payshield.agents import PaymentRiskInvestigator
from payshield.config import DB_PATH
from payshield.data_gen import generate_dataset
from payshield.eval.benchmark import run_benchmark
from payshield.eval.report import render_benchmark_markdown
from payshield.models.tabular_model import explain_tabular_row
from payshield.pipeline import load_runtime, train_and_save_all


def main() -> None:
    parser = argparse.ArgumentParser(prog="payshield", description="PayShield Graph CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate", help="Generate synthetic SQLite dataset")
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.add_argument("--days", type=int, default=90)

    p_train = sub.add_parser("train", help="Train tabular ML and PyTorch GraphSAGE models")
    p_train.add_argument("--epochs", type=int, default=90)

    sub.add_parser("eval", help="Run full ablation, fairness, safety, and latency benchmark")

    p_inv = sub.add_parser("investigate", help="Run agent investigation on a single transaction ID")
    p_inv.add_argument("tx_id")
    p_inv.add_argument("--shadow", action="store_true")

    p_srv = sub.add_parser("serve", help="Start FastAPI server and dashboard UI")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()

    if args.command == "generate":
        stats = generate_dataset(DB_PATH, seed=args.seed, horizon_days=args.days)
        print(json.dumps(stats.__dict__, indent=2))
    elif args.command == "train":
        summary = train_and_save_all(DB_PATH, epochs=args.epochs)
        print(json.dumps(summary, indent=2))
    elif args.command == "eval":
        report = run_benchmark(DB_PATH, write_reports=True)
        print(render_benchmark_markdown(report))
    elif args.command == "investigate":
        ctx = load_runtime(DB_PATH)
        idx = ctx.tx_to_row.get(args.tx_id)
        if idx is None:
            raise SystemExit(f"Transaction {args.tx_id} not found.")
        t0 = time.perf_counter()
        row = ctx.prepared.df.iloc[idx]
        reasons = explain_tabular_row(ctx.tabular, row, top_k=5)
        fast_ms = (time.perf_counter() - t0) * 1000
        inv = PaymentRiskInvestigator(ctx.retriever, ctx.entity_graph, db_path=DB_PATH)
        res = inv.investigate(
            row=row,
            tabular_score=float(ctx.tabular_scores[idx]),
            gnn_score=float(ctx.gnn_scores[idx]),
            rules_score=float(ctx.rules_scores[idx]),
            reason_codes=reasons,
            fast_path_ms=fast_ms,
            mode="SHADOW" if args.shadow else "LIVE",
            force_slow_path=True,
            persist_audit=True,
        )
        print(json.dumps(res.to_dict(), indent=2))
    elif args.command == "serve":
        uvicorn.run("payshield.api:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
