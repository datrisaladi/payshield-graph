# PayShield Graph

KYC-aware payment fraud and seller risk investigation system for cross-border payments (built around India-to-global freelancer and exporter flows). It combines a point-in-time SQL feature warehouse, a tabular ML baseline, a pure-PyTorch GraphSAGE model, a hybrid policy GraphRAG retriever, and a multi-agent investigator behind a two-tier FastAPI service.

## Screenshots

**A payment on hold (the decision, the reason, and what to do next):**

![A payment held because three sellers share one device](docs/review_console.png)

**How well it works:**

![Test results page](docs/model_results.png)

## Problem Context

Standard KYC and 1-to-1 bank account linking stop simple duplicate-account onboarding before the first payment happens. For Indian cross-border sellers specifically, receiving international payouts requires a Business account, verified PAN linked to Aadhaar, an RBI purpose code, and a unique active bank account (`UNIQUE(bank_account_id)` in `sql/schema.sql`).

Fraud still occurs after onboarding:

1. **Account takeover (ATO):** a compromised buyer account that already passed KYC is accessed from an unfamiliar device or region with a sudden spend jump.
2. **Card testing:** guest or new foreign checkouts run low-value probe charges (`<= $10`) before attempting a larger payment.
3. **Collusive mule rings:** distinct KYC-verified sellers with separate bank accounts share operator devices, IP subnets, or recycled buyers during a coordinated bust-out wave.
4. **Dispute abuse:** repeat Item Not Received claims filed against compliant sellers after digital delivery.

At the same time, blunt static rules tend to freeze honest brand-new Indian freelancers receiving their first large US or EU milestone payment. PayShield Graph models both sides: catching post-KYC fraud networks while tracking false-positive rates across seller segments.

## Architecture

Checkout scoring is split into a synchronous fast path and an asynchronous slow path so policy lookups and agent synthesis never sit inline on every approved payment:

```mermaid
flowchart LR
    A[Incoming Payment] --> B[SQLite Point-in-Time Features]
    B --> C[Tabular HGB + PyTorch GraphSAGE + KYC Rules]
    C --> D{Risk >= 0.35?}
    D -- No --> E[Fast-Path APPROVE < 2 ms p99]
    D -- Yes --> F[SafetyGuard: PII Mask + Prompt-Injection Filter]
    F --> G[SQLRiskAgent]
    G --> H[GraphInvestigatorAgent: 2-Hop Ego Subgraph]
    H --> I[PolicyRAGAgent: Hybrid GraphRAG]
    I --> J[DecisionSynthesizer: Cited Risk Memo]
    J --> K[APPROVE / STEP_UP_VERIFY / HOLD_REVIEW / BLOCK]
    K --> L[(audit_logs: LIVE / SHADOW)]
```

## Key Design Choices

- **Policy files are the only rulebook (`data/policies/*.md`, `src/payshield/policy_engine.py`):** every rule and limit is written once, in the policy files, for example ``When `seller_ring`: `HOLD_REVIEW`.`` The program reads them at startup, applies every matching rule, and keeps the strictest action, so the policies and the decisions cannot disagree. A typo in a policy file stops the program with a clear error.
- **Point-in-time SQL features (`sql/features.sql`):** velocity windows, probe-charge counts, volume spike ratios, and dispute history strictly join `p.ts < t.ts` and `dsp.resolved_ts < t.ts` to prevent future leakage.
- **Chronological split with delayed chargebacks:** training uses the earliest 60% of transactions and withholds labels whose `label_confirm_ts` falls after the train cutoff (`254` delayed labels withheld in the default run). No pre-split SMOTE is used; both HGB and GraphSAGE use class weighting.
- **Pure-PyTorch GraphSAGE (`src/payshield/models/gnn_model.py`):** directed causal edges (`earlier_tx -> current_tx`) link transactions sharing sellers, buyers, devices, IPs, or cards. Weighted message passing runs without PyTorch Geometric binary dependencies.
- **Hybrid GraphRAG (`src/payshield/rag.py`):** finds related policy text as background reading for the reviewer. It does not affect the decision; the cited policies are the ones whose rules decided it. SQL flags, 2-hop subgraph evidence, and reason codes become a retrieval query scored with TF-IDF cosine similarity plus lexical overlap (optional `sentence-transformers` mode via `PAYSHIELD_USE_HF_EMBEDDINGS=1`).
- **Time-safe investigation graph (`src/payshield/graph_builder.py`):** graph evidence only includes links and confirmed chargebacks known when the payment arrived. A device or IP counts as shared between sellers only when at least two different buyers used it, so one customer buying from many sellers is not treated as a ring.
- **Check a new payment (`src/payshield/simulate.py`):** `POST /api/simulate` and the dashboard's "Check a payment" page score a payment you type in with the same features, models, and agents. It runs on an in-memory copy of the database, so nothing is saved.
- **Offline-first LLM layer (`src/payshield/llm_client.py`):** defaults to deterministic grounded synthesis so evaluation and tests run reproducibly with no API key. Supports Ollama, Groq, or any OpenAI-compatible endpoint via `.env`.
- **Shadow mode and guardrails:** `/api/investigate/{tx_id}?shadow=true` logs decisions passively without blocking. `src/payshield/safety.py` masks emails, phones, PAN tokens, card digits, and full IPv4 addresses and strips instruction-override payloads inside untrusted payment memos.

## Benchmark Results

Results below come directly from `python -m payshield.cli eval` on the chronological test split (`seed=42`, `5736` total transactions: `3441` train / `1147` val / `1148` test, `178` test fraud rows = `15.51%`, entity graph `2506` nodes / `21701` edges, CPU PyTorch):

| Model | Thresh | PR-AUC | ROC-AUC | Recall@5%FPR | F1 | FPR | Fraud $ Caught | Expected Cost ($) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1_sql_kyc_rules` | 0.28 | 0.7066 | 0.9024 | 0.6461 | 0.6042 | 0.1237 | 82.0% | $25,306.40 |
| `2_tabular_logreg` | 0.42 | 0.9995 | 0.9999 | 1.0000 | 0.9944 | 0.0021 | 100.0% | $54.72 |
| `3_tabular_hgb` | 0.20 | 0.9669 | 0.9821 | 0.9663 | 0.8734 | 0.0000 | 84.2% | $17,278.82 |
| `4_pytorch_graphsage` | 0.20 | 0.9997 | 1.0000 | 1.0000 | 0.9681 | 0.0000 | 91.4% | $9,373.65 |
| `5_ensemble_hgb_gnn_rules` | 0.35 | 1.0000 | 1.0000 | 1.0000 | 0.9915 | 0.0000 | 98.1% | $2,046.19 |

Expected cost combines `0.08 * amount` for false positives (lost fee and customer friction) and `1.15 * amount` for missed fraud (chargeback principal plus dispute fee).

### Recall by Post-KYC Fraud Scenario

| Scenario | Test Count | Tabular HGB | PyTorch GraphSAGE | Ensemble |
| --- | ---: | ---: | ---: | ---: |
| `account_takeover` | 34 | 1.0000 | 0.7941 | 1.0000 |
| `card_testing` | 47 | 1.0000 | 1.0000 | 1.0000 |
| `mule_collusion` | 88 | 0.5795 | 1.0000 | 1.0000 |
| `dispute_abuse` | 9 | 0.6667 | 0.5556 | 0.6667 |

Tabular HGB catches pointwise anomalies (ATO and card testing) cleanly but misses 42% of unseen `mule_collusion` transactions where sellers use regular non-VPN IPs and distinct bank accounts. GraphSAGE picks up those shared-device and shared-IP ring connections (`1.0000` recall), while the ensemble retains ATO recall and brings expected cost down to `$2,046.19`.

### Final Decisions on the Test Payments

These include the policy rules, not only the risk scores. The two payments with incomplete seller documents were held, as intended, and are left out.

| Payments | Approve | Verify | Hold | Block |
| --- | ---: | ---: | ---: | ---: |
| Fraud (`178`) | 0 | 38 | 90 | 50 |
| Honest (`968`) | 965 | 3 | 0 | 0 |

The policy rules were refined while looking at these same synthetic payments, so treat this table as a check of the rules, not as an independent accuracy estimate.

### Fairness, Agent Evaluation, Safety, and Latency

| Check | Result |
| --- | --- |
| Rules baseline FPR (`new_in_seller` / `established_in_seller` / `global_seller`) | `0.5000` / `0.1226` / `0.1117` (gap `0.3883`) |
| Ensemble FPR (`new_in_seller` / `established_in_seller` / `global_seller`) | `0.0000` / `0.0000` / `0.0000` (gap `0.0000`) |
| Honest new India sellers blocked after agent policy guard | `0 / 15` |
| Policy GraphRAG Recall@3 (6-case gold set) | `100.0%` |
| Tool-call trace schema validity (`61` evaluated cases) | `100.0%` |
| Citation groundedness in generated memos | `100.0%` |
| Prompt-injection detection (`87` injected memos) | `100.0%` |
| PII redaction check pass rate | `100.0%` |
| Fast-path latency (score + reason codes) | p50 `0.69 ms`, p95 `1.49 ms`, p99 `1.96 ms` |
| Slow-path multi-agent GraphRAG (offline mode) | p50 `7.66 ms`, p95 `11.68 ms` |

Full generated metrics live in [reports/BENCHMARK.md](reports/BENCHMARK.md) and `reports/latest_benchmark.json`.

## Limitations and Next Steps

- **Synthetic data separation:** real production payments are noisier than any simulator, which explains why logistic regression and the ensemble approach `1.0` PR-AUC here. Next step is evaluating the same feature/GNN pipeline on an anonymized public event log (such as IEEE-CIS) alongside injected graph rings.
- **Dispute abuse recall (`0.6667`):** only 9 `dispute_abuse` rows fall in the final test window, and early repeat disputes look close to normal digital purchases. Adding time-decayed dispute-to-delivery features and a larger evaluation window would make that slice more reliable.
- **Offline text synthesis & rule-based safety:** default memo generation uses deterministic templates and regex-based prompt-injection patterns. Paraphrased injections would require an auxiliary classifier or constrained structured-output decoding when running with a live LLM.
- **Serving store:** SQLite keeps local setup simple. Production deployment would swap in PostgreSQL for OLTP records and Redis/Aerospike for precomputed online velocity and graph embeddings.

## Tech Stack

| Layer | Tools |
| --- | --- |
| Language & Packaging | Python 3.12, `pyproject.toml`, `Makefile` |
| Database & Features | SQLite (`sqlite3`), point-in-time SQL (`sql/schema.sql`, `sql/features.sql`) |
| Tabular ML & Metrics | `numpy`, `pandas`, `scikit-learn` (`LogisticRegression`, `HistGradientBoostingClassifier`) |
| Graph ML & GraphRAG | `torch` (pure-PyTorch GraphSAGE), `networkx`, TF-IDF + lexical hybrid retrieval (optional `sentence-transformers`) |
| Agent & LLM Layer | Typed multi-agent pipeline, offline grounded default, optional Ollama / Groq / OpenAI-compatible HTTP adapters |
| API & UI | FastAPI, Uvicorn, single-page HTML/CSS/SVG investigation & benchmark dashboard |
| Quality & CI | `pytest`, `ruff`, GitHub Actions |

## Project Structure

```text
.
├── .github/workflows/ci.yml
├── data/policies/                 # The rulebook: every decision rule and limit
├── docs/                          # UI screenshots used in README
├── reports/                       # Generated benchmark JSON and Markdown reports
├── sql/
│   ├── schema.sql                 # Normalized schema enforcing 1-to-1 bank accounts & KYC fields
│   └── features.sql               # Point-in-time velocity, shared-entity, and dispute queries
├── src/payshield/
│   ├── config.py                  # Paths, feature lists, cost weights, thresholds
│   ├── data_gen.py                # Synthetic dataset generator with post-KYC scenarios
│   ├── features.py                # SQL loader & chronological split with delayed labels
│   ├── graph_builder.py           # Incremental graph features, causal GNN edges, k-hop extractor
│   ├── models/
│   │   ├── rules_baseline.py      # KYC + static SQL velocity rules
│   │   ├── tabular_model.py       # LogReg + HistGradientBoosting + reason codes
│   │   └── gnn_model.py           # Pure-PyTorch GraphSAGE model
│   ├── safety.py                  # PII masking and prompt-injection filter
│   ├── rag.py                     # Hybrid Policy + GraphRAG retriever
│   ├── llm_client.py              # Offline default + Ollama / Groq / OpenAI adapters
│   ├── agents.py                  # Multi-agent investigator + audit logging
│   ├── pipeline.py                # Shared train/load runtime helper
│   ├── policy_engine.py           # Reads data/policies/*.md and decides the action
│   ├── simulate.py                # Scores a user-entered payment without saving it
│   ├── what_if.py                 # Finds which changes would lead to approval (API only)
│   ├── api.py                     # FastAPI endpoints
│   ├── cli.py                     # CLI entry point
│   └── static/index.html          # Investigation & benchmark dashboard
├── tests/                         # Data invariants, safety, RAG/agents, ML/eval, API tests
├── Makefile
└── pyproject.toml
```

## Quickstart

```bash
# 1. Create venv and install dependencies (CPU PyTorch recommended for local setup)
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"

# 2. Generate SQLite warehouse, train models, and run evaluation
python -m payshield.cli generate
python -m payshield.cli train
python -m payshield.cli eval

# 3. Run linter and test suite
ruff check src tests
pytest

# 4. Launch API and web dashboard at http://127.0.0.1:8000
python -m payshield.cli serve
```

Inspect a single transaction directly from the CLI (append `--shadow` to log without blocking):

```bash
python -m payshield.cli investigate TX-004500 --shadow
```

## Optional Live LLM Configuration

Copy `.env.example` to `.env` and choose `ollama`, `groq`, or `openai`. If the configured provider is unreachable or unset, synthesis falls back automatically to the deterministic grounded memo.
