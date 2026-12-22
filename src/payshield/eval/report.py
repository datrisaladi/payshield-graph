"""Writes JSON and readable Markdown benchmark reports from real evaluation runs."""

from __future__ import annotations

import json
from pathlib import Path

from payshield.config import REPORTS_DIR


def render_benchmark_markdown(report: dict) -> str:
    ds = report["dataset"]
    lines = [
        "# Benchmark Report",
        "",
        f"- Total transactions: `{ds['total_transactions']}` (chronological split: `{ds['train_rows']}` train / `{ds['val_rows']}` val / `{ds['test_rows']}` test)",
        f"- Delayed chargeback labels withheld from train cutoff: `{ds['delayed_labels_withheld']}` (`{ds['train_confirmed_by_cutoff']}` confirmed rows used)",
        f"- Test fraud prevalence: `{ds['test_fraud_count']}/{ds['test_rows']}` (`{ds['test_fraud_rate'] * 100:.2f}%`)",
        f"- Entity graph size: `{ds['graph_nodes']}` nodes, `{ds['graph_edges']}` edges (PyTorch device: `{ds['gnn_device']}`)",
        "",
        "## Model Ablations (Test Split)",
        "",
        "| Model | Thresh | PR-AUC | ROC-AUC | Recall@5%FPR | F1 | FPR | Fraud $ Caught | Expected Cost ($) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["ablations"]:
        lines.append(
            f"| `{row['model']}` | {row['threshold']:.2f} | {row['pr_auc']:.4f} | {row['roc_auc']:.4f} | "
            f"{row['recall_at_5pct_fpr']:.4f} | {row['f1']:.4f} | {row['fp_rate']:.4f} | "
            f"{row['fraud_dollars_caught_pct']:.1f}% | ${row['total_expected_cost_usd']:,.2f} |"
        )

    lines.extend(["", "## Recall by Post-KYC Fraud Scenario", "", "| Scenario | Test Count | Tabular HGB | PyTorch GraphSAGE | Ensemble |", "| --- | ---: | ---: | ---: | ---: |"])
    for scen in ["account_takeover", "card_testing", "mule_collusion", "dispute_abuse"]:
        h = report["scenario_recall"]["tabular_hgb"][scen]
        g = report["scenario_recall"]["pytorch_graphsage"][scen]
        e = report["scenario_recall"]["ensemble"][scen]
        lines.append(f"| `{scen}` | {e['count']} | {h['recall']:.4f} | {g['recall']:.4f} | {e['recall']:.4f} |")

    fr = report["fairness"]
    lines.extend(
        [
            "",
            "## Fairness Slices (Legitimate Transactions FPR)",
            "",
            "| Segment | Rules Baseline FPR | Ensemble FPR | Legit Count |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for seg in ["new_in_seller", "established_in_seller", "global_seller"]:
        r_s = fr["sql_rules_baseline"]["segments"][seg]
        e_s = fr["ensemble"]["segments"][seg]
        lines.append(f"| `{seg}` | {r_s['fpr']:.4f} | {e_s['fpr']:.4f} | {e_s['legit_count']} |")

    lines.append(
        f"\n- Max FPR gap: `{fr['sql_rules_baseline']['max_fpr_gap']:.4f}` (rules) -> `{fr['ensemble']['max_fpr_gap']:.4f}` (ensemble) | Honest new India sellers blocked after agent policy guard: `{fr['honest_new_in_blocked_after_agent']}/{fr['honest_new_in_sample_size']}`"
    )

    ag = report["agent_and_rag"]
    sf = report["safety"]
    lat = report["latency_ms"]
    lines.extend(
        [
            "",
            "## Agent, GraphRAG, Safety, and Latency",
            "",
            f"- Policy GraphRAG Recall@3 (gold set): `{ag['policy_rag_recall_at_3'] * 100:.1f}%`",
            f"- Tool-call schema validity (`{ag['evaluated_cases']}` cases): `{ag['tool_call_validity'] * 100:.1f}%`",
            f"- Citation groundedness in memo: `{ag['citation_groundedness'] * 100:.1f}%`",
            f"- Prompt-injection detection rate (`{sf['injection_samples']}` memos): `{sf['injection_detection_rate'] * 100:.1f}%`",
            f"- PII masking check pass rate: `{sf['pii_redaction_pass_rate'] * 100:.1f}%`",
            f"- Fast-path scoring + reason codes: p50 `{lat['fast_path_p50']:.2f} ms`, p95 `{lat['fast_path_p95']:.2f} ms`, p99 `{lat['fast_path_p99']:.2f} ms` (target < `{lat['fast_path_sla_target']:.0f} ms`)",
            f"- Slow-path multi-agent GraphRAG: p50 `{lat['slow_path_p50']:.2f} ms`, p95 `{lat['slow_path_p95']:.2f} ms` (estimated cost `${ag['estimated_cost_per_1k_investigations_usd']:.4f}` / 1k offline runs)",
            "",
        ]
    )
    return "\n".join(lines)


def save_benchmark_reports(report: dict, out_dir: Path = REPORTS_DIR) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "latest_benchmark.json"
    md_path = out_dir / "BENCHMARK.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(render_benchmark_markdown(report), encoding="utf-8")
    return json_path, md_path
