# AGENTS.md — Fraud Shield AI

A guide for coding agents (Claude Code, Codex, etc.) that work in this repo **without a human in the loop**.
It is short on purpose. If anything here disagrees with the code, the code is right: fix this file in the same commit.

## What this is

A local, offline-first fraud-detection demo for transactions.
- **API**: FastAPI, `main.py`, port 8000. Final probability = 0.3 × FinBERT `overall_risk_score` + 0.6 × LLM `fraud_probability` + 0.1 × best RAG similarity (`main.py` analyze step 6). ≥0.8 means BLOCK, ≥0.6 means REVIEW, otherwise APPROVE.
- **LLM**: local Ollama (`gemma2:2b`) through the OpenAI SDK, in `deepseek_detector.py`. The filename is historical: nothing calls DeepSeek or OpenRouter any more.
- **RAG**: FAISS index of past fraud cases, in `rag_system.py`. The index is written to `models/fraud_index.faiss`, which is gitignored.
- **Dashboard**: Gradio, `dashboard.py`, port 7860. It talks to the API over HTTP only.
- **Simulator**: `simulation_manager.py` runs as an asyncio task inside the API process (started in `main.py` lifespan). Every 15–30 s it posts a synthetic transaction to `/api/v1/analyze`.
- **Data**: `synthetic_fraud_dataset.csv` has 50k rows and 21 required columns (`data_loader.py` `EXPECTED_COLUMNS`). **Never modify or regenerate it.**

| File | Role |
|---|---|
| `config.py` | Settings: `os.getenv` + `python-dotenv`, plain class (not pydantic) |
| `main.py` | FastAPI app, endpoints, lifespan (loads models, builds the FAISS index, starts the simulator) |
| `data_loader.py` | CSV load and cleaning (median, mode and 0 fills) |
| `finbert_analyzer.py` | `ProsusAI/finbert` sentiment + behavioural anomalies |
| `deepseek_detector.py` | `OllamaFraudDetector`, `analyze_fraud_locally` |
| `rag_system.py` | `FraudKnowledgeBase` (MiniLM-L6-v2 embeddings, 384-dim, FAISS L2) |
| `simulation_manager.py` | `TransactionSimulator`, `sanitize_payload_for_api` (type coercion only, **not** PII stripping) |
| `dashboard.py` | Gradio UI; shows `SAMPLE_TRANSACTIONS` when the API is down |

Endpoints: `GET /`, `GET /health`, `POST /api/v1/analyze`, `POST /api/v1/batch`, `GET /api/v1/stats` (placeholder zeros), `GET /api/v1/transaction/{id}`, `POST /api/v1/feedback` (logs only), `GET /api/v1/knowledge-base/stats`, `GET /api/v1/recent-transactions`.

## Run and verify

Always run from the repo root, because the dataset, `models/` and `logs/` use relative paths.

```bash
pip install -r requirements.txt            # requires >= pins only; Python 3.11 is the known-good version
python -c "import ast,sys;[ast.parse(open(f).read(),f) for f in sys.argv[1:]]" *.py tests/*.py   # cheap syntax gate
DEBUG=false python main.py                 # API :8000. DEBUG defaults to True, which turns on uvicorn reload
python dashboard.py                        # Gradio :7860 (DASHBOARD_PORT, API_BASE_URL, REFRESH_INTERVAL)
python verify_system.py                    # smoke test; needs the API on :8000 and the dashboard on :7860
```

What needs what:
- **API startup** downloads FinBERT and MiniLM from Hugging Face on first run (several hundred MB, and torch is heavy). Without network or a warm HF cache, startup **aborts**. Budget minutes, not seconds.
- **Ollama** is optional for the API to start. When it is unreachable, each LLM call returns a constant fallback (prob 0.5 / MEDIUM / REVIEW / confidence 0.0). A "working" API can therefore be silently degraded. Check that `fraud_probability` is not exactly 0.5 with confidence 0.0.
- **Dashboard**: shows demo data when the API is offline, so a green dashboard proves nothing.
- **`test_system.py`**: currently **fails at import** (see Known bugs). Do not treat that as something you broke.
- **Selenium tests** (`tests/`): need Chrome or snap Chromium plus network for `webdriver_manager`. In the cloud sandbox, use the preinstalled Playwright Chromium instead, or skip them and say so.

There is no CI, linter or formatter configured. Match the surrounding style (4 spaces, type hints, `logging`, not `print`).

## Known bugs (verified in code — fix deliberately, do not trip over them)

0. **Critical, verified:** `/api/v1/analyze`, `/api/v1/batch`, the simulator and the dashboard send snake_case keys (`transaction_amount`, `user_id`), but `finbert_analyzer.build_financial_context` and `detect_behavioral_anomalies` read CamelCase keys (`Transaction_Amount`, `User_ID`). So the context text sent to the LLM and used for RAG hashing is `User Unknown ... for $0.00 ...`, and FinBERT anomaly checks see zeros. The LLM never sees the real transaction on the live API path. Fix by normalising keys in one place before analysis.
1. `deepseek_detector.py:325,333` use `np`, but numpy is only imported inside `__main__`. The self-consistency path (high-value transactions, amount > 1000) raises `NameError`, which `analyze_transaction` swallows, so those transactions get the 0.5/REVIEW error result.
2. `test_system.py:21` imports `DeepSeekFraudDetector` and `analyze_fraud_with_deepseek`, which no longer exist (renamed to `OllamaFraudDetector` and `analyze_fraud_locally`). Its LLM tests still key off `OPENROUTER_API_KEY`.
3. `main.py:251,406` use an MD5 hash as the RAG "embedding" instead of the MiniLM model, so similarity results are meaningless.
4. `simulation_manager.py:280` hardcodes `http://localhost:8000/api/v1/analyze`. Changing `PORT` silently breaks the simulator (it falls back to rule-based analysis).
5. `rag_system.py`: on reload, a persisted index is loaded without its case mapping, and the rebuild appends from index 0, so hits map to the wrong cases. `main.py` rebuilds the index on every startup anyway.
6. `/api/v1/batch` awaits items serially (`max_concurrent` is unused). `/analyze` is `async def` but calls blocking model code.
7. `data_loader.py` calls `logging.basicConfig` before `main.py` does, so `LOG_LEVEL` is effectively ignored.
8. CORS is `allow_origins=["*"]` with credentials. That is fine for a local demo; flag it before any deployment work.
9. `requirements.txt` is missing `requests`, `selenium` and `webdriver_manager`, which the test and verify scripts import.

Documentation drift: `working.md`, `FINAL_DELIVERY_REPORT.md` and `DASHBOARD_FIX_SUMMARY.md` are historical reports. They mention OpenRouter/DeepSeek, port 7861, a 3 s refresh, `/home/hasim001` paths and untested accuracy claims. Trust `README.md` and the code over them, and don't cite their metrics as fact.

## Autonomy rules

**Do without asking:**
- Read anything; run the syntax gate, the scripts and tests above, and the servers locally.
- Fix bugs, including the list above, in small focused commits. Add or repair tests for the logic you touch.
- Update this file when you learn something that would have saved you time.
- Commit and push to the working branch you were given.

**Stop and ask (or leave a note in your final report) before you:**
- Change the verdict weights or thresholds (0.3/0.6/0.1, 0.8/0.6, `HIGH_VALUE_THRESHOLD`). These are product decisions.
- Add a dependency, swap models or providers, or reintroduce any cloud LLM or API key. "Offline, no keys" is a core promise.
- Modify or replace `synthetic_fraud_dataset.csv`, delete files, or rewrite git history.
- Push to `main`, open PRs, or post on GitHub unless the task says so.

**Never:**
- Commit `.env`, keys, `models/`, `*.faiss` or logs (already gitignored, so keep it that way).
- Send transaction data to a non-local host. `OLLAMA_BASE_URL` must stay local by default.
- Make a test pass by weakening it. Several Selenium asserts are already always-true (`tests/test_dashboard_selenium.py:142,217`); don't add more.
- Report a check as passing when it was skipped. Say what you ran, what you skipped, and why.

## Working loop

1. Read the files you will touch, and grep every caller before you change a function. Most of the logic lives in a few large modules.
2. Make the smallest change that fully solves the task.
3. Verify with the cheapest check that actually exercises the change: syntax gate → targeted Python snippet or unit test → full API run only when needed (it is slow).
4. Commit with a conventional message (`fix:`, `feat:`, `refactor:`, `docs:`) matching the git log.
5. In the final report, list what changed, what you verified, what you skipped, and any decision left for a human.

### Delegating to subagents
- Cheap, fast models (e.g. Haiku) are good for read-only exploration. Split by area: API+config+data / ML+LLM+RAG / dashboard+simulator / tests+docs. Ask for file:line facts and a word limit.
- Spot-check load-bearing claims from subagents before you act on them or write them down.
- Keep edits in the main agent, or give a subagent its own worktree, so parallel agents never edit the same file.
