# FraudShield engineering checks

- See [README.md](README.md) for setup, [CONTRIBUTING.md](CONTRIBUTING.md) for release checks and the [evaluation guide](docs/evaluation.md) for benchmark scope. Use `python -m pytest -q`, `python scripts/audit_and_prepare.py` and `python -m models.train` before shipping scoring changes. Exercise the API and the dashboard locally.
- Keep time-ordered training and inference on the same feature path. Earlier rows may contribute history while their outcomes remain unavailable. Never use target columns in model inputs.
- Keep the bundled synthetic control unchanged. Do not commit data extracts, credentials, model binaries, journals or logs.
- Network model downloads, remote services and automatic payment actions are not part of the default workflow. There is no fallback verdict when scoring fails.
- Review changes to decision thresholds, ACTIVE rules, providers, data access or deployment separately. Drafts must enter SHADOW first. Do not weaken test assertions or hide skipped checks.
