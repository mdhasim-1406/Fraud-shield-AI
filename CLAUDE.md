# CLAUDE.md — FraudShield AI v2

Authoritative engineering standard for this repo. Where it disagrees with `AGENTS.md`, older reports
(`working.md`, `FINAL_DELIVERY_REPORT.md`, `DASHBOARD_FIX_SUMMARY.md`) or memory, **this file wins**.
If it disagrees with the code, fix whichever is wrong in the same commit.

@AGENTS.md

## Architecture: 4-layer hybrid, strict sync/async split

```
POST /api/v1/analyze (sync, deterministic, target p50 < 100 ms, no LLM, no FinBERT)
  TransactionEvent (schema.py, the single canonical schema)
    → L2 features: velocity store (features/velocity_store.py) + L3 graph (features/graph_features.py)
                   + L3 IsolationForest anomaly_score (models/anomaly.py), an INPUT FEATURE only
    → L2 LightGBM calibrated probability + SHAP top-5 (models/scorer.py)
    → L1 rules (rules/engine.py, rules/rules.yaml): ACTIVE rules affect the decision, SHADOW rules only log
    → decision ∈ {ALLOW, STEP_UP, REVIEW, BLOCK} = most severe of (model tier, ACTIVE rule actions)
  → if decision != ALLOW: schedule async L4 investigation (never awaited by the request)

L4 async (copilot/agent.py, rag/case_store.py)
  deterministic harness runs read-only tools in fixed order → LLM_BACKEND (deterministic template | local Ollama)
  → Pydantic-validated report; embeddings via EMBEDDING_BACKEND (tfidf offline | minilm opt-in)
  tools: get_shap_explanation, get_velocity_and_graph_context, search_similar_fraud_cases, draft_shadow_rule
  GET /api/v1/investigations/{tx_id}; POST /api/v1/feedback (labels + promote drafted rule to SHADOW)
```

Non-negotiable rules:
1. **Never** call an LLM, FinBERT or any network service in the sync scoring path. FinBERT and the old
   0.3/0.6/0.1 blend are removed; do not reintroduce them.
2. **One schema.** Every input (API, batch, simulator, training, tests) goes through `schema.TransactionEvent`
   / `schema.canonical_frame`. Fields are snake_case; snake_case, CamelCase, Pascal_Snake (CSV) and camelCase
   keys all normalize to the same field. Unknown or missing required fields fail with 422, never with defaults.
3. **No hardcoded thresholds in code.** Decision thresholds and rules live in `rules/rules.yaml`
   (hot-reloaded on mtime change). Rule conditions use the safe AST evaluator in `rules/engine.py`; never `eval`.
   Rules need `id, name, condition, action, mode (ACTIVE|SHADOW), owner, expires_at, priority`. Expired rules are skipped.
4. **Anomaly score is a feature, never a blocker.** No rule or decision path may act on `anomaly_score` alone.
5. **Graph features only from verified entity columns** (see dataset section). Do not invent device/IP/card IDs.
6. **No silent fallbacks.** No fabricated scores (the old 0.5/REVIEW), no demo rows when the API is down,
   no zero-vector embeddings. Fail loudly or return an explicit status (`FAILED_LLM_UNAVAILABLE`,
   `FAILED_INVALID_OUTPUT`, HTTP 4xx/5xx with a reason).
7. **Leak-free ML.** Temporal split only (train Jan–Aug, val Sep–Oct, test Nov–Dec 2023). Fit the
   IsolationForest, calibrator and any target statistics on train (calibrator on val) only. `risk_score` and
   `fraud_label` are never model features (see leakage note).
8. **Zero downloads by default.** `pip install -r requirements.txt`, training, FAISS indexing, API start-up and
   `pytest` work fully offline. Defaults: `EMBEDDING_BACKEND=tfidf` (TF-IDF + SVD, fitted on the case corpus and
   persisted in the store), `LLM_BACKEND=deterministic` (template report from tool outputs, labelled
   `deterministic-template`). `minilm` (`requirements-minilm.txt`, downloads a model) and `ollama` are explicit opt-ins.
9. **Keep the UI stack**: Gradio (`dashboard.py`). Upgrade views; no framework rewrite.

## Dataset (`synthetic_fraud_dataset.csv`, never modify)

50,000 rows × 21 columns, 0 nulls, 0 duplicate `Transaction_ID`s. `Fraud_Label`: 33,933 × 0 / 16,067 × 1
(**32.13 % fraud**, far above real-world rates). `Timestamp` parses for every row, spans
2023-01-01 → 2023-12-31, ~4.1k rows/month with a flat fraud rate, and the file is **not** time-sorted.

| CSV column | dtype | canonical field | notes |
|---|---|---|---|
| Transaction_ID | str | transaction_id | unique |
| User_ID | str | user_id | 8,963 users, median 5 / max 16 rows each |
| Transaction_Amount | float | transaction_amount | |
| Transaction_Type | str | transaction_type | POS, Online, ATM Withdrawal, Bank Transfer |
| Timestamp | str→datetime | timestamp | |
| Account_Balance | float | account_balance | |
| Device_Type | str | device_type | Laptop, Mobile, Tablet (category, not an ID) |
| Location | str | location | London, Mumbai, New York, Sydney, Tokyo |
| Merchant_Category | str | merchant_category | Clothing, Electronics, Groceries, Restaurants, Travel |
| IP_Address_Flag | int 0/1 | ip_address_flag | a flag, not an IP address |
| Previous_Fraudulent_Activity | int | previous_fraudulent_activity | |
| Daily_Transaction_Count | int | daily_transaction_count | precomputed upstream |
| Avg_Transaction_Amount_7d | float | avg_transaction_amount_7d | precomputed upstream |
| Failed_Transaction_Count_7d | int 0–4 | failed_transaction_count_7d | precomputed upstream |
| Card_Type | str | card_type | Amex, Discover, Mastercard, Visa |
| Card_Age | int | card_age | |
| Transaction_Distance | float | transaction_distance | |
| Authentication_Method | str | authentication_method | Biometric, OTP, PIN, Password |
| Risk_Score | float 0–1 | risk_score | **excluded from model (leakage)** |
| Is_Weekend | int 0/1 | is_weekend | |
| Fraud_Label | int 0/1 | fraud_label | target |

**Leakage / label-generator finding (verified):** `Fraud_Label == (Failed_Transaction_Count_7d == 4) OR
(Risk_Score > 0.85)` holds for 100 % of rows. `Risk_Score` is an upstream score whose threshold *is* the label,
so it is excluded. `Failed_Transaction_Count_7d` is a legitimate pre-authorization feature and is kept, but
it alone explains all non-Risk_Score fraud. Every other column has single-feature ROC-AUC ≈ 0.50 and
per-category fraud rates of 31.6–32.6 %. **Offline metrics on this dataset are not real-world estimates**; say so
whenever you report them.

**Velocity (supported, weak):** per `user_id` + `timestamp` sliding windows (10 m, 1 h, 24 h, 7 d count and sum,
time since last tx, amount ÷ user running mean). The median gap between a user's transactions is ~37 days; only
1.5 % fall within 24 h and 0.07 % within 1 h, so short windows are almost always zero on this data.

**Graph (supported, limited):** the only true entity ID is `user_id`. There is **no** device_id, ip_address,
merchant_id, receiver_id or card_id. Feasible: a user ↔ attribute bipartite graph (device_type, location,
merchant_category, card_type values) giving user degree, new-attribute counts and attribute-node fraud density.
Shared-device, shared-IP or shared-card rings are **not** derivable; code must skip absent entity types, not fake them.

## Layout (v2)

| Path | Role |
|---|---|
| `schema.py` | `TransactionEvent`, `canonical_frame`, key normalization |
| `config.py` | env-driven settings (paths, Ollama URL/model, CORS, API URL) |
| `rules/engine.py`, `rules/rules.yaml` | L1 engine, safe evaluator, shadow log, backtest, thresholds |
| `features/velocity_store.py` | `VelocityStore` ABC + `InMemoryVelocityStore` (Redis-ready interface) |
| `features/graph_features.py` | networkx user↔attribute graph features |
| `features/pipeline.py` | shared online/offline feature builder (same code path for train and serve) |
| `models/anomaly.py`, `models/train.py`, `models/scorer.py` | IsolationForest, LightGBM training + report, online scorer + SHAP + decision |
| `rag/case_store.py` | tfidf/MiniLM encoders + FAISS (cosine) + aligned metadata + manifest checksums |
| `copilot/agent.py`, `copilot/feedback.py` | async investigation harness, job store, rule drafting; analyst feedback + rule promotion |
| `main.py`, `simulation_manager.py`, `dashboard.py` | API (`create_app` factory), simulator (HTTP client only), Gradio UI |
| `tests/` | pytest suite; `conftest.py` trains a 20 % sample model once per session and mocks Ollama/MiniLM |
| `scripts/audit_and_prepare.py` | dataset validation, temporal split, leakage checks |
| `artifacts/` | trained model, reports, feedback log, FAISS store (gitignored) |

## Commands

```bash
pip install -r requirements.txt
python scripts/audit_and_prepare.py          # validate CSV, write artifacts/splits.json, fail on leakage
python -m models.train                        # train IsolationForest + LightGBM, write artifacts/ + eval_report.json
python -m rag.case_store --limit 2000         # (re)build the FAISS case store; API start-up auto-builds the offline tfidf one
python -m pytest -q                           # full suite; must pass before any phase is called done
DEBUG=false python main.py                    # API :8000 (needs artifacts/ from models.train)
python dashboard.py                           # Gradio :7860 (API_BASE_URL, DASHBOARD_PORT)
```

Opt-ins: `LLM_BACKEND=ollama` (`OLLAMA_BASE_URL`, default `http://localhost:11434`; `OLLAMA_MODEL`, default
`gemma2:2b`; unreachable → `FAILED_LLM_UNAVAILABLE`, scoring unaffected) and `EMBEDDING_BACKEND=minilm`
(`pip install -r requirements-minilm.txt`; a store built with one backend is refused by the other).
`MAX_CONCURRENT` (default 2) caps simultaneous Ollama investigations; batch scoring itself is serial because the
velocity store is order-dependent.

Verified baseline (full train, Nov–Dec 2023 test split): PR-AUC 0.7786, ROC-AUC 0.8212; at every threshold
precision 1.0, recall 0.6348, FPR 0.0, which is identical to the `failed_transaction_count_7d == 4` baseline. Serving
p50 latency 15–20 ms per transaction, measured in-process and over HTTP.

## Quality gates

- Each phase ships `pytest` tests and the whole suite passes before the next phase starts. Never weaken or skip
  a test to get green; report skipped checks as skipped.
- `requirements.txt` is pinned (`==`) and complete. Anything not verified in this environment says so in a comment.
- Docs (README, this file, AGENTS.md) are updated only after the code they describe is verified.
- Commit per phase with a conventional message; no secrets, artifacts, `*.faiss` or logs in git.
