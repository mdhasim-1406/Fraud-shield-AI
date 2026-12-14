# AGENTS.md — FraudShield AI

How coding agents (Claude Code, Codex, etc.) work in this repo **without a human in the loop**.
Architecture, dataset facts and commands live in `CLAUDE.md`, which is authoritative. If this file and the code
disagree, the code is right: fix this file in the same commit.

## Verify

```bash
python -m pytest -q                       # must be green before any commit; ~15 s, trains a small model in tmp
python scripts/audit_and_prepare.py       # dataset/leakage gate (exit 1 on failure)
python -m models.train                    # refresh artifacts/ after any feature/model change
SIMULATOR_ENABLED=false DEBUG=false python main.py   # real server check (needs artifacts/)
```

- The suite needs no network: Ollama is mocked with `httpx.MockTransport`; the case store is tested with the real
  offline tfidf encoder and a fake encoder (`tests/test_case_store.py::FakeEncoder`). Never download models or pull
  Ollama models in this repo's default flows; `minilm` / `ollama` backends are opt-in only and unverified in the sandbox.
- `artifacts/` is gitignored. `main.py` refuses to start without `artifacts/model/*` (run `python -m models.train`).
- Historical reports (`working.md`, `FINAL_DELIVERY_REPORT.md`, `DASHBOARD_FIX_SUMMARY.md`) describe the removed v1
  (FinBERT, OpenRouter, port 7861). Do not cite them.

## Autonomy rules

**Do without asking:**
- Read anything; run the commands above and the servers locally.
- Fix bugs in small focused commits, with a test that fails before the fix.
- Update this file and `CLAUDE.md` when you learn something that would have saved you time.
- Commit and push to the working branch you were given.

**Stop and ask (or leave a note in your final report) before you:**
- Change decision thresholds or ACTIVE rules in `rules/rules.yaml`, or `LEAKAGE_EXCLUDED` / split boundaries in
  `schema.py`. These are product and risk decisions. Adding SHADOW rules is fine.
- Add or upgrade a dependency, swap models or providers, or introduce any cloud LLM or API key.
- Put anything that can block (network, LLM, embeddings) on the sync scoring path.
- Modify or replace `synthetic_fraud_dataset.csv`, delete files, or rewrite git history.
- Push to `main`, open PRs, or post on GitHub unless the task says so.

**Never:**
- Commit `.env`, keys, `artifacts/`, `*.faiss` or logs.
- Send transaction data to a non-local host. `OLLAMA_BASE_URL` stays local by default; Gradio analytics stays off.
- Add a fallback that fabricates a score, verdict, embedding or demo row. Return an explicit error state.
- Make a test pass by weakening it, or report a skipped check as passing.

## Working loop

1. Read the files you will touch and grep every caller before changing a function.
2. Make the smallest change that fully solves the task; keep training and serving on the same feature path
   (`features/pipeline.py`).
3. Verify with the cheapest check that exercises the change, then the full suite.
4. Commit with a conventional message (`fix:`, `feat:`, `refactor:`, `docs:`).
5. Report what changed, what you verified, what you skipped, and any decision left for a human.

### Delegating to subagents
- Cheap models (e.g. Haiku) are good for read-only exploration. Split by area: schema+rules / features+models /
  copilot+rag / API+UI+simulator. Ask for file:line facts and a word limit.
- Spot-check load-bearing claims before acting on them. Keep edits in one agent, or give each its own worktree.
