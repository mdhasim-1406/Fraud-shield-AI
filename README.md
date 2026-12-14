# FraudShield AI v2 — local hybrid fraud intelligence

Offline-first fraud scoring with a strict split between a **millisecond, deterministic sync path** and an
**async LLM copilot** that only looks at flagged transactions. No data leaves the machine; no API keys.

```
POST /api/v1/analyze  (sync, ~15-25 ms p50, no LLM)
  TransactionEvent schema → velocity + graph features → IsolationForest anomaly_score (feature only)
  → LightGBM (calibrated) + SHAP top-5 → rules.yaml (ACTIVE decide, SHADOW only log)
  → ALLOW | STEP_UP | REVIEW | BLOCK
        │ flagged only
        ▼
async SOC copilot: fixed tool sequence → deterministic template (default) or local Ollama → validated report
                    + drafted SHADOW rule
analyst feedback → labels, case store, promote drafted rule into rules.yaml (SHADOW)
```

| Layer | Code |
|---|---|
| Canonical schema | `schema.py` (snake_case, CamelCase, camelCase and CSV keys all normalize; unknown/missing fields → 422) |
| L1 rules | `rules/engine.py`, `rules/rules.yaml` (safe AST evaluator, ACTIVE/SHADOW, expiry, hot reload, backtest) |
| L2 ML + velocity | `features/velocity_store.py`, `features/pipeline.py`, `models/train.py`, `models/scorer.py` |
| L3 anomaly + graph | `models/anomaly.py`, `features/graph_features.py` |
| L4 copilot + RAG | `copilot/agent.py`, `copilot/feedback.py`, `rag/case_store.py` |
| API / UI / load | `main.py`, `dashboard.py` (Gradio), `simulation_manager.py` |

## Setup

```bash
pip install -r requirements.txt
python scripts/audit_and_prepare.py     # validate the CSV, temporal split, leakage checks
python -m models.train                   # ~10 s; writes artifacts/model/* and artifacts/eval_report.json
# Nothing else to download: the offline tfidf case store is built on first API start (or: python -m rag.case_store).
```

## Run

```bash
python main.py        # API on :8000; starts the simulator unless SIMULATOR_ENABLED=false
python dashboard.py   # Gradio on :7860 (API_BASE_URL to point elsewhere)
python -m pytest -q   # full suite (trains a small model in a temp dir; no network needed)
```

Opt-in upgrades (both off by default, both need downloads):

```bash
pip install -r requirements-minilm.txt && EMBEDDING_BACKEND=minilm python -m rag.case_store   # neural embeddings
ollama pull gemma2:2b && ollama serve && LLM_BACKEND=ollama python main.py                     # LLM reports
```

With `LLM_BACKEND=ollama` and Ollama down, investigations end as `FAILED_LLM_UNAVAILABLE`; scoring is unaffected.
A store built with one embedding backend is refused by the other. Nothing falls back to made-up scores or demo rows.

## Endpoints

`GET /health` · `POST /api/v1/analyze` · `POST /api/v1/analyze/batch` · `GET /api/v1/transaction/{tx_id}` ·
`GET /api/v1/investigations/{tx_id}` ·
`GET /api/v1/rules` · `POST /api/v1/feedback` · `GET /api/v1/recent-transactions` · `GET /api/v1/stats`

```bash
curl -X POST localhost:8000/api/v1/analyze -H 'Content-Type: application/json' -d '{
  "transaction_id": "TXN_001", "user_id": "USER_1834", "transaction_amount": 250.0, "transaction_type": "Online",
  "timestamp": "2024-01-15T14:30:00", "account_balance": 5000.0, "device_type": "Mobile", "location": "Tokyo",
  "merchant_category": "Electronics", "ip_address_flag": 1, "previous_fraudulent_activity": 0,
  "daily_transaction_count": 4, "avg_transaction_amount_7d": 120.0, "failed_transaction_count_7d": 4,
  "card_type": "Visa", "card_age": 12, "transaction_distance": 850.0, "authentication_method": "Password"}'
```

## About the dataset and the metrics

`synthetic_fraud_dataset.csv` (50k rows, 32 % fraud) has a deterministic label:
`fraud = failed_transaction_count_7d == 4 OR risk_score > 0.85`. `risk_score` is therefore excluded as leakage, and
every other column carries no signal. On the Nov–Dec test split the model gets PR-AUC 0.78 / ROC-AUC 0.82 with
precision 1.0, recall 0.63, FPR 0.0, exactly matching the `failed_7d == 4` baseline. Treat these as a pipeline check,
not a real-world estimate. Details and the full schema are in `CLAUDE.md`.
