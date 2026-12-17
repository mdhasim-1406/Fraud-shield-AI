# Review a transaction in Gradio

[Start the API and dashboard](../README.md) · [Decision logic](architecture.md) · [Benchmarks](evaluation.md)

Open [127.0.0.1:7860](http://127.0.0.1:7860) on the host running the dashboard. If a default port is in use, see [custom ports](../README.md#use-different-ports). **OBSERVE ONLY** means there are no payment actions. Scoring, feedback and draft promotion still write local state. Use synthetic inputs and a disposable copy of the rules for practice.

## Screenshots

Both are actual Gradio browser captures with synthetic transactions. The selected transaction stayed **ALLOW**, while a shared-device match opened a shadow investigation.

### Desktop (1440 px)

![Desktop review queue, transaction evidence, and advisory investigation](images/gradio-desktop.jpg)

### Mobile (390 px)

<img src="images/gradio-mobile.jpg" width="390" alt="Phone-width Gradio review queue and selected synthetic transaction evidence">

## Desktop and mobile

| Task | Desktop browser (1280 px) | Mobile browser layout (320–390 px) |
|---|---|---|
| Check health | Read the engine, training source, history backend and case store above four decision cards. | At widths up to 600 px, cards form a 2 × 2 grid. Scroll past the status line to reach the tabs. |
| Score a sample | The JSON editor and API result appear side by side when space permits. | The result follows the editor. Scroll down after tapping **Score event**. |
| Inspect a case | Select a row, then compare evidence and investigation in adjacent panels. | Tap the transaction ID. Swipe inside a wide table for more columns. Scroll below the queue for the selected ID, contributions and report. |

This is a responsive web page, not a native app. To try the narrow layout, use the browser's responsive device mode on the host. A phone's `127.0.0.1` points to the phone, not the laptop. Do not expose the unauthenticated demo to a network.

## Follow one event

1. **Test event → New example → Score event.** Copy the `transaction_id` from the API result. The form sends one event without an idempotency key. Generate a fresh example before submitting another.
2. **Review queue → All.** Use **Refresh queue** or wait for the default five-second refresh. The filter applies to the latest 100 decisions, not to the totals above. The p50/p95 figures cover up to 500 recent scoring times, not end-to-end investigation latency.
3. **Select the matching row.** Check **Selected transaction** before acting. Compare risk, model tier and final decision. Expand **Event, rules & model details** to see ACTIVE and SHADOW matches. Positive SHAP contributions raise the raw margin; negative ones lower it.
4. **Read the investigation.** Use **Refresh report** for pending work. Ordinary ALLOW events have no report. **Graph alerts** can include ALLOW events: a network match opens an advisory investigation without changing the decision. Unknown means no usable identifier, not zero peers.
5. **Analyst actions** are optional. Enter a test analyst name, then **Confirm fraud** or **Mark false positive** only for a known test outcome. A correction changes later evidence, not the original decision. If a draft ID exists, **Add draft to shadow only** writes to the rule registry. It cannot enable enforcement.
6. **Rules & drafts → Refresh rules.** Inspect thresholds, mode, owner, expiry and proposal status. A draft, SHADOW hit or expired rule cannot override a model tier.

## Inspect a cutoff recommendation

Run the [offline cutoff analysis](evaluation.md#reduce-false-alarms-without-hiding-missed-fraud). In **Offline evaluation**, paste the contents of the resulting `eval_report.json` and choose **Show cutoff result**. The view shows the policy-window and holdout metrics separately, or explains that a cutoff is unavailable. It does not change the live score, rules or stored events.

## When something looks wrong

| Symptom | Check |
|---|---|
| API OFFLINE | Check [health](http://127.0.0.1:8000/health). For a non-default API port, start the dashboard with the matching loopback `API_BASE_URL`. |
| Empty queue or missing selection | Switch to **All**, refresh and reselect by ID. A fresh journal is empty. |
| HTTP 409 / 422 | Use a new transaction ID for a new event. For 422, inspect field names, unsupported labels and the model's earliest serving timestamp. |
| Scoring paused | Stop submissions, resolve the logged cause and restart the API using the same journal. Do not erase the journal to hide the error. |

For repeatable browser checks see [Contributing](../CONTRIBUTING.md).
