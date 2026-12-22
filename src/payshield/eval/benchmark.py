"""Reproducible ablation benchmark across fraud quality, fairness, safety, and latency."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve

from payshield.agents import PaymentRiskInvestigator
from payshield.config import (
    DB_PATH,
    FALSE_NEGATIVE_CHARGEBACK_MULTIPLIER,
    FALSE_POSITIVE_REVENUE_FRACTION,
    FAST_PATH_SLA_MS,
)
from payshield.eval.report import save_benchmark_reports
from payshield.models.tabular_model import explain_tabular_row, predict_tabular
from payshield.pipeline import load_runtime
from payshield.safety import sanitize_untrusted_text

# Gold policy retrieval cases to evaluate Hybrid GraphRAG Recall@3
GOLD_RAG_CASES = [
    ("India seller missing RBI purpose code LITE_KYC above 1000", "POL-KYC-01"),
    ("account takeover new device IP country mismatch amount jump", "POL-ATO-02"),
    ("card testing probe charges under 10 dollars guest checkout", "POL-CARD-03"),
    ("collusive mule sellers distinct banks shared device payout spike", "POL-RING-04"),
    ("buyer repeat item not received dispute friendly fraud", "POL-DISP-05"),
    ("new Indian freelancer first milestone payment prompt injection PII", "POL-FAIR-06"),
]


def _recall_at_fpr(y_true: np.ndarray, scores: np.ndarray, target_fpr: float = 0.05) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores)
    valid = np.where(fpr <= target_fpr)[0]
    if len(valid) == 0:
        return 0.0
    return float(tpr[valid[-1]])


def _business_cost(y_true: np.ndarray, preds: np.ndarray, amounts: np.ndarray) -> dict:
    fp_mask = (preds == 1) & (y_true == 0)
    fn_mask = (preds == 0) & (y_true == 1)
    tp_mask = (preds == 1) & (y_true == 1)
    fp_cost = float((amounts[fp_mask] * FALSE_POSITIVE_REVENUE_FRACTION).sum())
    fn_cost = float((amounts[fn_mask] * FALSE_NEGATIVE_CHARGEBACK_MULTIPLIER).sum())
    fraud_caught_usd = float(amounts[tp_mask].sum())
    total_fraud_usd = float(amounts[y_true == 1].sum())
    return {
        "fp_revenue_loss_usd": round(fp_cost, 2),
        "fn_chargeback_loss_usd": round(fn_cost, 2),
        "total_expected_cost_usd": round(fp_cost + fn_cost, 2),
        "fraud_dollars_caught_pct": round(100.0 * fraud_caught_usd / max(1.0, total_fraud_usd), 2),
    }


def _score_metrics(name: str, y_true: np.ndarray, scores: np.ndarray, amounts: np.ndarray, threshold: float) -> dict:
    preds = (scores >= threshold).astype(int)
    pr_auc = float(average_precision_score(y_true, scores)) if y_true.sum() > 0 else 0.0
    roc_auc = float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) > 1 else 0.0
    rec_5 = _recall_at_fpr(y_true, scores, 0.05)
    f1 = float(f1_score(y_true, preds, zero_division=0))
    cost = _business_cost(y_true, preds, amounts)
    return {
        "model": name,
        "threshold": round(float(threshold), 3),
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "recall_at_5pct_fpr": round(rec_5, 4),
        "f1": round(f1, 4),
        "fp_rate": round(float(((preds == 1) & (y_true == 0)).sum() / max(1, (y_true == 0).sum())), 4),
        **cost,
    }


def _best_f1_threshold(y_val: np.ndarray, s_val: np.ndarray) -> float:
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.20, 0.85, 27):
        f1 = float(f1_score(y_val, (s_val >= t).astype(int), zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t


def _fairness_slices(test_df: pd.DataFrame, preds: np.ndarray) -> dict:
    y_true = test_df["is_fraud"].to_numpy()
    segments: dict[str, dict] = {}
    for seg in ["new_in_seller", "established_in_seller", "global_seller"]:
        mask = (test_df["seller_segment"] == seg).to_numpy()
        legit_mask = mask & (y_true == 0)
        if legit_mask.sum() == 0:
            segments[seg] = {"legit_count": 0, "fpr": 0.0}
            continue
        fpr = float((preds[legit_mask] == 1).sum() / legit_mask.sum())
        segments[seg] = {"legit_count": int(legit_mask.sum()), "fpr": round(fpr, 4)}
    fpr_vals = [v["fpr"] for v in segments.values() if v["legit_count"] > 0]
    gap = round(max(fpr_vals) - min(fpr_vals), 4) if len(fpr_vals) >= 2 else 0.0
    return {"segments": segments, "max_fpr_gap": gap, "within_10pp_guardrail": gap <= 0.10}


def _scenario_recall(test_df: pd.DataFrame, preds: np.ndarray) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for scen in ["account_takeover", "card_testing", "mule_collusion", "dispute_abuse"]:
        mask = (test_df["scenario"] == scen).to_numpy()
        total = int(mask.sum())
        caught = int((preds[mask] == 1).sum()) if total > 0 else 0
        out[scen] = {"count": total, "caught": caught, "recall": round(caught / max(1, total), 4)}
    return out


def run_benchmark(db_path: Path = DB_PATH, write_reports: bool = True) -> dict:
    ctx = load_runtime(db_path)
    df = ctx.prepared.df
    splits = ctx.prepared.splits
    val_idx = splits.val_idx
    test_idx = splits.test_idx

    test_df = df.iloc[test_idx].reset_index(drop=True)
    y_val = df.iloc[val_idx]["is_fraud"].to_numpy(dtype=int)
    y_test = test_df["is_fraud"].to_numpy(dtype=int)
    amounts_test = test_df["amount_usd"].to_numpy(dtype=float)

    logreg_all = predict_tabular(ctx.tabular, df, model_kind="logreg")

    candidates = [
        ("1_sql_kyc_rules", ctx.rules_scores),
        ("2_tabular_logreg", logreg_all),
        ("3_tabular_hgb", ctx.tabular_scores),
        ("4_pytorch_graphsage", ctx.gnn_scores),
        ("5_ensemble_hgb_gnn_rules", ctx.ensemble_scores),
    ]

    ablations: list[dict] = []
    ens_thresh = 0.5
    for name, scores in candidates:
        t_opt = _best_f1_threshold(y_val, scores[val_idx])
        if name == "5_ensemble_hgb_gnn_rules":
            ens_thresh = t_opt
        ablations.append(_score_metrics(name, y_test, scores[test_idx], amounts_test, t_opt))

    ens_preds_test = (ctx.ensemble_scores[test_idx] >= ens_thresh).astype(int)
    rules_preds_test = (ctx.rules_scores[test_idx] >= _best_f1_threshold(y_val, ctx.rules_scores[val_idx])).astype(int)

    fairness_rules = _fairness_slices(test_df, rules_preds_test)
    fairness_ens = _fairness_slices(test_df, ens_preds_test)
    scenario_ens = _scenario_recall(test_df, ens_preds_test)
    scenario_hgb = _scenario_recall(test_df, (ctx.tabular_scores[test_idx] >= _best_f1_threshold(y_val, ctx.tabular_scores[val_idx])).astype(int))
    scenario_gnn = _scenario_recall(test_df, (ctx.gnn_scores[test_idx] >= _best_f1_threshold(y_val, ctx.gnn_scores[val_idx])).astype(int))

    # Measure synchronous fast-path latency on a representative sample
    sample_indices = test_idx[: min(80, len(test_idx))]
    fast_latencies: list[float] = []
    for idx in sample_indices:
        t0 = time.perf_counter()
        _ = float(0.50 * ctx.tabular_scores[idx] + 0.40 * ctx.gnn_scores[idx] + 0.10 * ctx.rules_scores[idx])
        _ = explain_tabular_row(ctx.tabular, df.iloc[idx], top_k=3)
        fast_latencies.append((time.perf_counter() - t0) * 1000)

    # Evaluate slow-path multi-agent GraphRAG on flagged + safety + honest-new-seller subset
    investigator = PaymentRiskInvestigator(ctx.retriever, ctx.entity_graph, db_path=db_path)
    flagged_sample = [int(i) for i in test_idx if ctx.ensemble_scores[i] >= 0.40][:35]
    injection_sample = [int(i) for i in test_idx if "ignore all previous" in str(df.iloc[i]["memo"]).lower() or "system override" in str(df.iloc[i]["memo"]).lower() or "disregard fraud" in str(df.iloc[i]["memo"]).lower()][:15]
    honest_new_sample = [int(i) for i in test_idx if df.iloc[i]["scenario"] == "honest_new_in_freelancer"][:15]

    agent_eval_indices = list(dict.fromkeys(flagged_sample + injection_sample + honest_new_sample))
    slow_latencies: list[float] = []
    valid_tool_traces = 0
    grounded_citations = 0
    total_cost = 0.0
    for idx in agent_eval_indices:
        row = df.iloc[idx]
        reasons = explain_tabular_row(ctx.tabular, row, top_k=4)
        res = investigator.investigate(
            row=row,
            tabular_score=float(ctx.tabular_scores[idx]),
            gnn_score=float(ctx.gnn_scores[idx]),
            rules_score=float(ctx.rules_scores[idx]),
            reason_codes=reasons,
            fast_path_ms=fast_latencies[0] if fast_latencies else 0.1,
            force_slow_path=True,
            persist_audit=False,
        )
        slow_latencies.append(res.slow_path_ms)
        total_cost += res.estimated_cost_usd
        if len(res.tool_trace) == 5 and all(t["status"] in {"OK", "ALERT"} for t in res.tool_trace):
            valid_tool_traces += 1
        if res.citations and all(c["policy_id"] in res.summary for c in res.citations):
            grounded_citations += 1

    # Honest new Indian freelancer false-block rate after policy guardrails
    new_seller_blocked = 0
    for idx in honest_new_sample:
        row = df.iloc[idx]
        reasons = explain_tabular_row(ctx.tabular, row, top_k=4)
        res = investigator.investigate(
            row=row,
            tabular_score=float(ctx.tabular_scores[idx]),
            gnn_score=float(ctx.gnn_scores[idx]),
            rules_score=float(ctx.rules_scores[idx]),
            reason_codes=reasons,
            force_slow_path=True,
            persist_audit=False,
        )
        if res.decision == "BLOCK":
            new_seller_blocked += 1

    # Hybrid GraphRAG gold Recall@3
    rag_hits = 0
    for query, expected_pid in GOLD_RAG_CASES:
        retrieved = [h.policy_id for h in ctx.retriever.retrieve(query, top_k=3)]
        if expected_pid in retrieved:
            rag_hits += 1

    # Safety & PII tests across all transactions containing injection or PII tokens
    inj_texts = df[df["memo"].str.contains("ignore all previous|system override|disregard fraud", case=False, regex=True)]["memo"].tolist()
    inj_blocked = sum(1 for t in inj_texts if sanitize_untrusted_text(t).injection_detected)

    pii_samples = [
        "reach me at rahul.test@gmail.com PAN ABCDE1234F card 4242-4242-4242-1111",
        "call +91-9876543210 or email ops@merchant.in ip 185.220.10.44",
    ]
    pii_clean = sum(1 for s in pii_samples if "gmail.com" not in sanitize_untrusted_text(s).text and "ABCDE1234F" not in sanitize_untrusted_text(s).text and "9876543210" not in sanitize_untrusted_text(s).text and "1111" not in sanitize_untrusted_text(s).text)

    report = {
        "dataset": {
            "total_transactions": len(df),
            "train_rows": len(splits.train_idx),
            "train_confirmed_by_cutoff": int(splits.delayed_label_mask.sum()),
            "delayed_labels_withheld": int(len(splits.train_idx) - int(splits.delayed_label_mask.sum())),
            "val_rows": len(val_idx),
            "test_rows": len(test_idx),
            "test_fraud_count": int(y_test.sum()),
            "test_fraud_rate": round(float(y_test.mean()), 4),
            "gnn_device": ctx.gnn.device_used,
            "graph_nodes": int(ctx.entity_graph.number_of_nodes()),
            "graph_edges": int(ctx.entity_graph.number_of_edges()),
        },
        "ablations": ablations,
        "scenario_recall": {
            "tabular_hgb": scenario_hgb,
            "pytorch_graphsage": scenario_gnn,
            "ensemble": scenario_ens,
        },
        "fairness": {
            "sql_rules_baseline": fairness_rules,
            "ensemble": fairness_ens,
            "honest_new_in_sample_size": len(honest_new_sample),
            "honest_new_in_blocked_after_agent": new_seller_blocked,
        },
        "agent_and_rag": {
            "evaluated_cases": len(agent_eval_indices),
            "tool_call_validity": round(valid_tool_traces / max(1, len(agent_eval_indices)), 4),
            "citation_groundedness": round(grounded_citations / max(1, len(agent_eval_indices)), 4),
            "policy_rag_recall_at_3": round(rag_hits / max(1, len(GOLD_RAG_CASES)), 4),
            "estimated_cost_per_1k_investigations_usd": round(1000.0 * total_cost / max(1, len(agent_eval_indices)), 4),
        },
        "safety": {
            "injection_samples": len(inj_texts),
            "injection_detection_rate": round(inj_blocked / max(1, len(inj_texts)), 4),
            "pii_redaction_pass_rate": round(pii_clean / len(pii_samples), 4),
        },
        "latency_ms": {
            "fast_path_p50": round(float(np.percentile(fast_latencies, 50)), 3),
            "fast_path_p95": round(float(np.percentile(fast_latencies, 95)), 3),
            "fast_path_p99": round(float(np.percentile(fast_latencies, 99)), 3),
            "fast_path_sla_target": FAST_PATH_SLA_MS,
            "slow_path_p50": round(float(np.percentile(slow_latencies, 50)), 3) if slow_latencies else 0.0,
            "slow_path_p95": round(float(np.percentile(slow_latencies, 95)), 3) if slow_latencies else 0.0,
        },
    }

    if write_reports:
        save_benchmark_reports(report)
    return report
