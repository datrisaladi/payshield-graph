# Benchmark Report

- Total transactions: `5736` (chronological split: `3441` train / `1147` val / `1148` test)
- Delayed chargeback labels withheld from train cutoff: `254` (`3187` confirmed rows used)
- Test fraud prevalence: `178/1148` (`15.51%`)
- Entity graph size: `2506` nodes, `21701` edges (PyTorch device: `cpu`)

## Model Ablations (Test Split)

| Model | Thresh | PR-AUC | ROC-AUC | Recall@5%FPR | F1 | FPR | Fraud $ Caught | Expected Cost ($) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1_sql_kyc_rules` | 0.28 | 0.7066 | 0.9024 | 0.6461 | 0.6042 | 0.1237 | 82.0% | $25,306.40 |
| `2_tabular_logreg` | 0.42 | 0.9995 | 0.9999 | 1.0000 | 0.9944 | 0.0021 | 100.0% | $54.72 |
| `3_tabular_hgb` | 0.20 | 0.9669 | 0.9821 | 0.9663 | 0.8734 | 0.0000 | 84.2% | $17,278.82 |
| `4_pytorch_graphsage` | 0.20 | 0.9997 | 1.0000 | 1.0000 | 0.9681 | 0.0000 | 91.4% | $9,373.65 |
| `5_ensemble_hgb_gnn_rules` | 0.35 | 1.0000 | 1.0000 | 1.0000 | 0.9915 | 0.0000 | 98.1% | $2,046.19 |

## Recall by Post-KYC Fraud Scenario

| Scenario | Test Count | Tabular HGB | PyTorch GraphSAGE | Ensemble |
| --- | ---: | ---: | ---: | ---: |
| `account_takeover` | 34 | 1.0000 | 0.7941 | 1.0000 |
| `card_testing` | 47 | 1.0000 | 1.0000 | 1.0000 |
| `mule_collusion` | 88 | 0.5795 | 1.0000 | 1.0000 |
| `dispute_abuse` | 9 | 0.6667 | 0.5556 | 0.6667 |

## Fairness Slices (Legitimate Transactions FPR)

| Segment | Rules Baseline FPR | Ensemble FPR | Legit Count |
| --- | ---: | ---: | ---: |
| `new_in_seller` | 0.5000 | 0.0000 | 14 |
| `established_in_seller` | 0.1226 | 0.0000 | 571 |
| `global_seller` | 0.1117 | 0.0000 | 385 |

- Max FPR gap: `0.3883` (rules) -> `0.0000` (ensemble) | Honest new India sellers blocked after agent policy guard: `0/15`

## Agent, GraphRAG, Safety, and Latency

- Policy GraphRAG Recall@3 (gold set): `100.0%`
- Tool-call schema validity (`61` cases): `100.0%`
- Citation groundedness in memo: `100.0%`
- Prompt-injection detection rate (`87` memos): `100.0%`
- PII masking check pass rate: `100.0%`
- Fast-path scoring + reason codes: p50 `0.69 ms`, p95 `1.49 ms`, p99 `1.96 ms` (target < `100 ms`)
- Slow-path multi-agent GraphRAG: p50 `7.66 ms`, p95 `11.68 ms` (estimated cost `$0.0000` / 1k offline runs)
