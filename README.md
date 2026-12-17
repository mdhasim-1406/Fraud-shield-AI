# FraudShield AI

FraudShield is a local workbench for transaction risk. Score a synthetic event, see which earlier activity mattered and inspect connections to other accounts. **Observe only:** even `BLOCK` is a recommendation. There is no merchant feed and the application cannot move funds.

[Desktop & mobile guide](docs/dashboard.md) · [How scoring changed](docs/architecture.md) · [Benchmarks](docs/evaluation.md) · [Contributing](CONTRIBUTING.md)

## Dashboard preview

![Gradio desktop review queue with synthetic events and a selected graph investigation](docs/images/gradio-desktop.jpg)

[Mobile screenshot and walkthrough](docs/dashboard.md#screenshots). The shown data is synthetic; the dashboard is observe-only.

## First decision

Use Python 3.12 and a fresh checkout. Commands below run from the repository root on Linux, WSL or macOS. The default path needs no credentials, external inference service or downloaded model.

**Terminal 1: choose one environment setup.** If [uv](https://docs.astral.sh/uv/pip/environments/) is installed:

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
```

Or use Python and pip:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Then train on generated sessions and start one API worker:

```bash
python -m models.train
python main.py
```

Open [health](http://127.0.0.1:8000/health) and check `scoring_engine: ready` and model source `synthetic_sessions`. Training writes local artifacts; the API starts with no scored events on a fresh run.

**Terminal 2: start the Gradio console.**

```bash
source .venv/bin/activate
python dashboard.py
```

Open [the console](http://127.0.0.1:7860). Choose **Test event → Score event**, then **Review queue** and select the new row. Compare the model tier with the decision. With the supplied, unexpired R001 rule, four failed attempts trigger at least `REVIEW`, even for a low model score.

For continuous *synthetic* traffic, run `python simulation_manager.py` from a third activated terminal. Stop each process with Ctrl+C. The journal survives restarts. Keep the app on loopback and use only test data; it has no authentication.

## Use different ports

The defaults are 8000 (API) and 7860 (dashboard). If those collide with another local tool, choose two unused loopback ports. For example, in separate activated terminals:

```bash
# Terminal 1
PORT=18761 python main.py

# Terminal 2
API_BASE_URL=http://127.0.0.1:18761 DASHBOARD_PORT=18762 python dashboard.py
```

Open the dashboard at `http://127.0.0.1:18762` and the API at `http://127.0.0.1:18761/docs`. If using the simulator, set the same `API_BASE_URL`. A different port prevents conflicts; it does not add access control.

## What the evidence supports

At the same 7,889 retrospective reviews on an **external synthetic drift benchmark**, recent account activity helped find 564 of 2,001 frauds, versus 212 with transaction fields alone. Adding graph features found 507. The default score therefore uses prior activity; shared identifiers can open an investigation without changing the decision. The [evaluation guide](docs/evaluation.md) explains the false alarms, the separate historical card-data comparison and why neither validates live fraud prevention.

## Try a retry

Open the [API schema](http://127.0.0.1:8000/docs) or run this twice with the default model. The second request should return the original decision without incrementing the history or the scored total.

```bash
curl -s http://127.0.0.1:8000/api/v1/analyze \
  -H 'Content-Type: application/json' -H 'Idempotency-Key: order-42' -d '{
  "transaction_id":"T42","user_id":"U7","transaction_amount":147.5,"transaction_type":"Online",
  "timestamp":"2024-02-01T10:00:00Z","account_balance":3000,"device_type":"Mobile","location":"Mumbai",
  "merchant_category":"Travel","ip_address_flag":0,"previous_fraudulent_activity":0,
  "daily_transaction_count":1,"avg_transaction_amount_7d":92,"failed_transaction_count_7d":0,
  "card_type":"Visa","card_age":200,"transaction_distance":10,"authentication_method":"OTP",
  "device_id":"device-token-9","terminal_id":"terminal-token-3"}'
```

Use stable, tokenized identifiers with a letter prefix and at most 128 letters, digits, underscores or hyphens. Never provide a raw card number, IP address or other personal identifier. The schema in [schema.py](schema.py) accepts snake_case, camelCase and CSV column spelling. Times normalize to UTC, including naive times. Omit `fraud_label` and `risk_score` at inference. A changed payload under the same key, or reusing a transaction ID without its key, returns 409. Invalid inputs and events predating the model freeze return 422. Batch requests to `/api/v1/analyze/batch` take `{"transactions":[...]}` and process up to 500 rows in order; duplicates return per-row conflicts. Use single requests with an idempotency key for retry-safe writes.
