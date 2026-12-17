# Contributing to FraudShield

Follow [local setup](README.md) with Python 3.12. Work in a fresh branch and keep changes small enough to review separately. Use a clean checkout for experiments: feedback writes to local storage and approved drafts can edit the rules file.

## Match checks to the change

Run these commands from the activated environment at the repository root:

```bash
python -m pytest -q -ra
python scripts/audit_and_prepare.py
python -m models.train
git diff --check
```

- **Scoring or policy:** add a regression test showing the old failure. Check equal timestamps, late events, missing identifiers, delayed outcomes and corrections. Verify retries across restart. Compare the [evaluation report](docs/evaluation.md) against the same baseline, seed and review budget. Report misses and false alarms, not just AP.
- **Rules:** review changes to thresholds or ACTIVE rules separately. Give drafts an owner and expiry, start in SHADOW, and verify that hits cannot override the decision. Shared tokens must never trigger an automatic block.
- **API or UI:** use the [review walkthrough](docs/dashboard.md). Check the selected ID after refresh, the empty queue, an unavailable API and a pending report. Review both desktop and phone-width layouts.
- **Optional integrations:** report which checks ran and why any skipped. Install `requirements-redis.txt` for Redis checks and use only a disposable local service. If the HTTP client needs a configured SOCKS proxy, install `socksio`.

### Browser smoke test

The optional [smoke script](scripts/browser_smoke.py) starts isolated local services. Use synthetic data, not an existing analyst journal. For uv environments without pip, replace the first command with `uv pip install playwright==1.62.0`.

```bash
python -m pip install playwright==1.62.0
python -m playwright install chromium
python scripts/browser_smoke.py
```

Supply `--chromium /path/to/chromium` for an existing executable. If reusing a model, use `--model-dir artifacts/model` only with trusted, locally generated synthetic artifacts.

## Before submitting

1. State the observed problem, the change and how to reproduce it. Include the exact commands, results, skipped checks and any behavior or storage changes.
2. Keep the bundled CSV unchanged. Do not commit raw events, identity tokens, analyst notes, model files, indexes, journals, secrets or logs. Use fabricated examples in tests and screenshots.
3. Inspect `git diff --cached` and `git status --short`. Remove accidental generated files from staging. Update the corresponding guide when behavior changes.
4. Keep the default local and observe-only. Scoring must not require a remote service, a language-model response or a fabricated fallback decision.
