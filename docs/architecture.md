# How a decision is made

[Run locally](../README.md) · [Inspect a decision](dashboard.md) · [Evaluation](evaluation.md)

## What changed

| Stage | Design | Reason for the change |
|---|---|---|
| Early prototype | Sentiment, retrieval and a language-model verdict contributed to the score. | A hash-derived query was not a semantic representation. Explanations should not determine the payment decision. |
| [Pre-v3](https://github.com/mdhasim-1406/Fraud-shield-AI/tree/3febb68) | LightGBM, SHAP, rules, graph context and asynchronous investigations were already present. | Computing features before writing the current row was not enough: history could still include rows from the same or a later event time. The bundled labels also rewarded a simple shortcut. |
| Current | Use only earlier activity, evaluate on later windows, compare challengers and journal decisions before updating history. | A delayed event cannot see future activity, a retry cannot inflate velocity and a graph link is evidence rather than a verdict. |

## Four responsibilities

**1. Policy.** [Rules](../rules/rules.yaml) use a restricted expression parser, priorities, expiry and hot reload. The final decision takes the more severe of the model tier and unexpired ACTIVE actions: `ALLOW < STEP_UP < REVIEW < BLOCK`. A SHADOW match records what would have happened. The separate `shadow_review` cutoff sizes a potential review queue; it is not an enforcement action.

**2. Behavioral score.** The [shared feature builder](../features/pipeline.py) uses only previously received observations with timestamps strictly before the event. It computes counts and totals over 10 minutes, 1 hour, 24 hours, 7 days and 30 days. Amount relative to prior spending uses observed history. Isolation Forest supplies one input to LightGBM. A separate sigmoid maps the margin to risk. Native TreeSHAP explains the raw margin, not a causal reason or a percentage-point change in probability.

**3. Link evidence.** The [graph](../features/graph_features.py) counts distinct other accounts via a typed token. A terminal links for 1 hour; device, IP, merchant, recipient and payment tokens link for 24 hours. A missing token means unknown. A common category or device type is not an identity. A peer counts as confirmed only after a positive outcome becomes known. Corrections affect subsequent observations, never the stored decision.

For example, if five peers shared a device and three had confirmed fraud, the reported density is 3/5. It is **not** a 60% fraud probability for the current customer. R006 checks a new device shared by multiple peers. R007 looks for at least two confirmed peers sharing a device, recipient or payment token. Both are shadow alerts. An IP or popular merchant alone is not enough. Graph conditions cannot be ACTIVE; the experimental graph model is evaluated offline.

**4. Investigation.** A non-ALLOW decision or graph alert queues a [background report](../copilot/agent.py). It can cite feature contributions, graph evidence and similar cases. The default uses a deterministic template and a local TF-IDF/FAISS index. Generated training cases and later confirmations supply examples; imported training CSV rows are not automatically indexed. Retrieval only considers positive cases known strictly before the event. Feedback can correct labels and move an approved draft into SHADOW, never activate a rule or retrain the running model.

For label-only `POST /api/v1/feedback` calls, supply an optional `Idempotency-Key`. An identical retry acknowledges the original label without applying it twice, even after a later correction. A changed body under that key returns 409. Use a new key to correct a label. Rule promotions, including combined submissions, must be unkeyed.

## Storage and recovery

The [API](../main.py) serializes scoring. A matching keyed retry replays a journalled decision. If a history update fails, new scoring pauses rather than inventing a verdict. Resolve the error and restart one process against the same artifacts and journal to rebuild history. In-flight investigations are not durable. Label writes in SQLite, the case index and the feedback log do not share an atomic transaction. After a partial failure, reconcile all three before resuming reviews.

Concurrent retries of the same keyed score are serialized. Model files are checked against their manifest before decoding. The current graph implementation no longer computes a fraud rate from shared categories, and offline replay no longer accepts a label mask.

### Operating limits

- The built-in launchers require loopback. There is no authentication or analyst RBAC; an analyst name is not a verified identity. The SQLite journal stores local events and decisions; protect the directory, use one writer, and do not mix tenants or simulations with merchant data. Restart reconstructs history and preserves keyed responses, not in-flight investigation jobs. An interrupted projection pauses scoring until recovery. Only load trusted local artifacts; checksums detect accidental mixing, not malicious replacements.
- Memory is the default. For a local Redis sorted-set projection, install `requirements-redis.txt` and set `REDIS_PORT=6379` with Redis listening on loopback. It replays the journal into a per-run namespace and checks row counts. Clean shutdown removes that namespace; crashes can leave orphaned keys. This is not distributed coordination. Both projections retain full histories; benchmark and limit retention before scaling.
- Optional: `LLM_BACKEND=ollama` (local `gemma2:2b`), or install `requirements-minilm.txt` and run `EMBEDDING_BACKEND=minilm python -m rag.case_store` before starting the API with that setting. Scoring remains independent of those services.
- Before any merchant pilot, obtain approval, add an authenticated gateway and analyst permissions, mint trusted tokens upstream instead of relying on client assertions, verify signed [Stripe](https://docs.stripe.com/webhooks) or [Razorpay](https://razorpay.com/docs/webhooks/) events, define retention, and measure mature outcomes, review cost, subgroup errors, latency and drift in shadow mode. No webhook is connected. Sequence models need a representative history and a measured gain; no behavioral biometrics are collected or inferred.
