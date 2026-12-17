# FraudShield AI

A local payment-risk workbench. Score an event against the customer's **prior** activity, inspect the evidence and compare review queues on future time windows. The API is observe-only: even a `BLOCK` response does not touch a payment. No merchant feed, credentials or model downloads are required.

## Run locally

Python 3.12, one API worker. Use separate terminals for the API and dashboard.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m models.train
python main.py                 # http://127.0.0.1:8000/docs
# In another terminal, activate the same environment:
python dashboard.py            # http://127.0.0.1:7860
```

The dashboard starts empty. Score a synthetic example in the console or run `python simulation_manager.py` against the running API. To test retries, run this example twice; both calls return the same original decision:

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

## How a decision is made

1. The [feature path](features/pipeline.py) is shared by training and serving. For an event at `t`, only observations already received with time strictly before `t` count. Rolling counts and totals cover 10 minutes, 1 hour, 24 hours, 7 days and 30 days. Late arrivals cannot rewrite earlier decisions. The model sees amount relative to prior spending, not a caller-supplied seven-day average.
2. Isolation Forest contributes one feature. LightGBM computes the raw margin and native TreeSHAP contributions, then a separately fitted sigmoid calibrates the score. Contributions explain the margin, not a causal verdict. A language model never scores transactions.
3. [Rules](rules/rules.yaml) use a restricted expression parser, expiry dates, priorities and hot reload. The most severe model tier or ACTIVE action wins: ALLOW, STEP_UP, REVIEW or BLOCK. SHADOW rules only record hits. A separately sized `shadow_review` signal does not alter the decision.
4. The [graph](features/graph_features.py) links accounts through typed tokens: `device_id`, `ip_id`, `merchant_id`, `recipient_id`, `payment_token` (24 hours) and `terminal_id` (1 hour). Missing tokens yield unknown. Repeated transactions from one peer count once. The reported fraction is confirmed peers divided by **all** other observed accounts on that token, not an estimate of the customer's fraud probability. Outcomes and corrections count only after their server-recorded time. Shared IPs, terminals or merchants alone are not ring alerts.

   R006 looks for a new device seen with multiple other users. R007 requires multiple previously confirmed accounts sharing a device, recipient or payment token. Both open **advisory** investigations even for ALLOW; the dashboard's **Graph alerts** filter isolates them. Graph conditions cannot be ACTIVE. Unlabelled graph features are tested in a separate model; confirmation counts are never trained on invented label times. Association is evidence for review, not proof of a ring.
5. Flagged decisions trigger an asynchronous investigation with feature contributions, graph context and similar cases. The local template, TF-IDF and FAISS use only the generated training corpus and subsequent confirmed cases by default. A corrected positive is removed from retrieval. Analyst-approved drafts can enter SHADOW only; feedback does not retrain a live model.

## Evaluation

`python -m models.train` generates seeded **synthetic** sessions with overlapping benign and compromised behavior. It orders events by time, holds equal timestamps together, and uses separate fit, early-stop, calibration, queue-sizing and final test windows. A configurable seven-day outcome lag leaves recent rows as history, not labelled examples. Test outcomes must be mature. Threats and review costs vary by deployment; these are demonstrations, not operating guarantees.

`artifacts/eval_report.json` compares a transaction-only model, the default behavioral score, a graph challenger and a simple rule. `pr_auc` means average precision (AP). `shadow_queue` freezes a cutoff using the sizing window; the test queue size can change. `retrospective_top_k` is an equal-count ranking diagnostic, not a live cap. For an approved canonical labelled CSV, use `python -m models.train --csv /private/events.csv --out /private/run --delay-days 14`; imported records are not automatically indexed as cases.

The bundled 50,000-row CSV is a **negative control**. Its target equals `failed_transaction_count_7d == 4 OR risk_score > 0.85` on every row. Only the control model retains the failed-count shortcut; the upstream score is never a model input. To audit or reproduce it separately:

```bash
python scripts/audit_and_prepare.py
python -m models.train --csv synthetic_fraud_dataset.csv --out artifacts/control
```

### Independent synthetic drift replay

The [external benchmark](https://huggingface.co/datasets/thanatchon36/fraud-synth-bench/tree/ac1723e0661fbf380d6e7aa2998b9d8ad5654827/data/small_long_drift) exercises the shared history and fitting code with a different schema, not the HTTP service. Its graph comparison uses available device and category links, not the additional confirmed-account alerts. For each of seeds 0–4, supply `transactions.parquet` and `labels.parquet` locally:

```bash
python -m pip install pyarrow==26.0.1
python -m scripts.benchmark_drift /path/to/seed0
```

A day-54 freeze restricts training to outcomes visible before a simulated shift. The last 36 days hold 398,918 of 989,249 events, including 2,001 frauds. At a fixed daily review budget of 2% rounded down (7,889 reviews per model), the five runs gave:

| Inputs | Mean AP | Fraud found | False alarms |
|---|---:|---:|---:|
| Transaction only | 0.018400 | 212 | 7,677 |
| + prior velocity | 0.110794 | 564 | 7,325 |
| + velocity and graph | 0.103824 | 507 | 7,382 |

AP is averaged over runs; counts are pooled. Velocity caught more fraud than the static baseline in all five runs. Graph additions lost three, tied once and won once, so they stay advisory. The live-style frozen velocity cutoff, unlike retrospective ranking, flagged 6,916 events and found 543 frauds. These runs informed model selection: a new untouched cohort is needed before promotion.

### Historical anonymized card data

Run `python scripts/benchmark_worldline.py /private/creditcard.csv` with the ULB/Worldline data described by the [TensorFlow imbalanced-data tutorial](https://www.tensorflow.org/tutorials/structured_data/imbalanced_data). Out of 284,807 transactions, the final 56,962 had 75 frauds. A cutoff sized earlier for about 0.5% review yielded 61/75 in 258 flags for LightGBM (AP 0.7672), and 63/75 in 290 flags for logistic regression (AP 0.6121). There are no stable customer IDs or outcome timestamps here. This is a separate tabular comparison, **not** validation of behavioral scoring or live payments.

## Operating limits

- The built-in launchers require loopback. There is no authentication or analyst RBAC; an analyst name is not a verified identity. The SQLite journal stores local events and decisions; protect the directory, use one writer, and do not mix tenants or simulations with merchant data. Restart reconstructs history and preserves keyed responses, not in-flight investigation jobs. An interrupted projection pauses scoring until recovery. Only load trusted local artifacts; checksums detect accidental mixing, not malicious replacements.
- Memory is the default. For a local Redis sorted-set projection, install `requirements-redis.txt` and set `REDIS_PORT=6379` with Redis listening on loopback. It replays the journal into a per-run namespace and checks row counts. Clean shutdown removes that namespace; crashes can leave orphaned keys. This is not distributed coordination. Both projections retain full histories; benchmark and limit retention before scaling.
- Optional: `LLM_BACKEND=ollama` (local `gemma2:2b`), or install `requirements-minilm.txt` and run `EMBEDDING_BACKEND=minilm python -m rag.case_store` before starting the API with that setting. Scoring remains independent of those services.
- Before any merchant pilot, obtain approval, add an authenticated gateway and analyst permissions, mint trusted tokens upstream instead of relying on client assertions, verify signed [Stripe](https://docs.stripe.com/webhooks) or [Razorpay](https://razorpay.com/docs/webhooks/) events, define retention, and measure mature outcomes, review cost, subgroup errors, latency and drift in shadow mode. No webhook is connected. Sequence models need a representative history and a measured gain; no behavioral biometrics are collected or inferred.

See [delayed-label evaluation](https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_3_GettingStarted/BaselineModeling.html) and [point-in-time joins](https://github.com/feast-dev/feast/blob/master/docs/getting-started/concepts/point-in-time-joins.md) for background. Run `python -m pytest -q` for the suite; if a SOCKS proxy is configured, install `socksio` for the HTTP client. The optional Redis parity fixture needs `requirements-redis.txt`.
