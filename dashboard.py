"""FraudShield AI SOC dashboard (Gradio). Talks to the API over HTTP only.

When the API is unreachable it says so in a red banner and shows nothing else: there are no demo rows.
Run: python dashboard.py   (API_BASE_URL, DASHBOARD_PORT, REFRESH_INTERVAL)
"""
import json
import os
from typing import Any, List, Optional, Tuple

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # offline promise: no telemetry
import gradio as gr  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")
DASHBOARD_PORT = int(os.getenv("DASHBOARD_PORT", "7860"))
REFRESH_INTERVAL = float(os.getenv("REFRESH_INTERVAL", "5"))
TIMEOUT = 10
DECISION_ICON = {"ALLOW": "🟢 ALLOW", "STEP_UP": "🟡 STEP_UP", "REVIEW": "🟠 REVIEW", "BLOCK": "🔴 BLOCK"}
LIVE_COLUMNS = ["Time", "Transaction", "User", "Amount", "Decision", "Model p", "Latency ms", "Active rules",
                "Shadow hits", "Investigation"]
EXAMPLE_EVENT = {
    "transaction_id": "MANUAL-0001", "user_id": "USER_1834", "transaction_amount": 250.0, "transaction_type": "Online",
    "timestamp": "2024-01-15T14:30:00", "account_balance": 5000.0, "device_type": "Mobile", "location": "Tokyo",
    "merchant_category": "Electronics", "ip_address_flag": 1, "previous_fraudulent_activity": 0,
    "daily_transaction_count": 4, "avg_transaction_amount_7d": 120.0, "failed_transaction_count_7d": 4,
    "card_type": "Visa", "card_age": 12, "transaction_distance": 850.0, "authentication_method": "Password",
}


# ---------------------------------------------------------------- API client (errors are returned, never hidden)

def _call(method: str, path: str, payload: Optional[dict] = None) -> Tuple[Any, Optional[str]]:
    try:
        resp = requests.request(method, f"{API_BASE_URL}{path}", json=payload, timeout=TIMEOUT)
    except requests.RequestException as e:
        return None, f"API unreachable at {API_BASE_URL}: {type(e).__name__}"
    if resp.status_code >= 400:
        try:
            detail = resp.json().get("detail")
        except ValueError:
            detail = resp.text[:200]
        return None, f"HTTP {resp.status_code}: {json.dumps(detail) if not isinstance(detail, str) else detail}"
    return resp.json(), None


def api_get(path: str):
    return _call("GET", path)


def api_post(path: str, payload: dict):
    return _call("POST", path, payload)


# ---------------------------------------------------------------- pure formatting (unit-tested)

def copilot_status(cp: dict) -> str:
    ol = cp["ollama"]
    if cp["backend"] == "deterministic":
        return "**Copilot** deterministic template reports (LLM_BACKEND=ollama for a local LLM)"
    ok = ol.get("reachable") and ol.get("model_pulled")
    return "**Copilot** " + (f"{ol['model']} ready" if ok else f"⚠️ {ol['model']} not available — investigations will fail explicitly")


def banner(health: Optional[dict], error: Optional[str]) -> str:
    if error:
        return f"### 🔴 API OFFLINE — {error}\nNo data is shown while the API is down."
    cs, rules = health["case_store"], health["rules"]
    parts = [f"🟢 **Scoring engine** ready ({health['model']['features']} features)",
             f"**Rules** {rules['count']}" + (f" ⚠️ reload error: {rules['last_reload_error']}" if rules["last_reload_error"] else ""),
             "**Case store** " + (f"{cs['cases']} cases" if cs["available"] else f"⚠️ unavailable ({cs['reason']})"),
             copilot_status(health["copilot"])]
    return " · ".join(parts)


def stats_markdown(stats: Optional[dict]) -> str:
    if not stats:
        return ""
    d, lat = stats["decisions"], stats["latency_ms"]
    return (f"**Scored** {stats['total_scored']} · ALLOW {d['ALLOW']} · STEP_UP {d['STEP_UP']} · REVIEW {d['REVIEW']} · "
            f"BLOCK {d['BLOCK']} · **Shadow hits** {stats['shadow_rule_hits']} · **Sync latency** p50 {lat['p50']} ms, "
            f"p95 {lat['p95']} ms · **Investigations** {stats['investigations'] or '—'}")


def live_table(items: List[dict]) -> pd.DataFrame:
    rows = [[r["scored_at"][11:19], r["transaction_id"], r["user_id"], f"${r['event']['transaction_amount']:,.2f}",
             DECISION_ICON.get(r["decision"], r["decision"]), round(r["probability"], 4), r["latency_ms"],
             ", ".join(h["id"] for h in r["active_rules"]) or "—", ", ".join(h["id"] for h in r["shadow_rules"]) or "—",
             r.get("investigation_status") or "—"] for r in items]
    return pd.DataFrame(rows, columns=LIVE_COLUMNS)


def shap_table(result: dict) -> pd.DataFrame:
    return pd.DataFrame([{"feature": s["feature"], "value": s["value"], "shap (log-odds)": s["shap"],
                          "pushes": "toward fraud" if s["shap"] > 0 else "toward legit"} for s in result["shap_top"]])


def investigation_markdown(inv: Optional[dict], error: Optional[str]) -> str:
    if inv is None:
        return f"_{error}_" if error else "_No investigation._"
    head = f"**Copilot status:** `{inv['status']}`"
    if inv["status"] != "COMPLETED":
        return head + (f"\n\n{inv['error']}" if inv.get("error") else "\n\n_Running — refresh to update._")
    rep = inv["report"]
    lines = [head, f"**Pattern:** {rep['fraud_pattern']} · **Recommended:** {rep['recommended_action']} "
                   f"(advisory; the live decision is not changed)", "", rep["summary"], "", "**Evidence**"]
    lines += [f"- {e}" for e in rep["evidence"]]
    if rep.get("proposed_shadow_rule"):
        r = rep["proposed_shadow_rule"]
        lines += ["", f"**Drafted shadow rule** `{inv.get('proposal_id') or 'rejected'}`: `{r['condition']}` → {r['action']}",
                  f"_{r['rationale']}_"]
        if inv.get("proposal_error"):
            lines.append(f"⚠️ draft rejected by rule validator: {inv['proposal_error']}")
    return "\n".join(lines)


# ---------------------------------------------------------------- callbacks

def refresh():
    health, err = api_get("/health")
    if err:
        return banner(None, err), "", pd.DataFrame(columns=LIVE_COLUMNS), []
    items, err_items = api_get("/api/v1/recent-transactions?limit=100")
    stats, _ = api_get("/api/v1/stats")
    if err_items:
        return banner(health, None) + f"\n\n⚠️ {err_items}", "", pd.DataFrame(columns=LIVE_COLUMNS), []
    return banner(health, None), stats_markdown(stats), live_table(items), items


def select_transaction(items: List[dict], evt: gr.SelectData):
    row = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
    if not items or row is None or row >= len(items):
        return "", pd.DataFrame(), {}, "_Select a transaction._", ""
    r = items[row]
    inv, err = api_get(f"/api/v1/investigations/{r['transaction_id']}")
    context = {"decision": r["decision"], "model_tier": r["model_tier"], "probability": r["probability"],
               "anomaly_score": r["anomaly_score"], "active_rules": r["active_rules"], "shadow_rules": r["shadow_rules"],
               "velocity": r["velocity"], "graph": r["graph"], "event": r["event"]}
    return (r["transaction_id"], shap_table(r), context, investigation_markdown(inv, err),
            (inv or {}).get("proposal_id") or "")


def send_feedback(tx_id: str, analyst: str, label: Optional[str], proposal_id: Optional[str]) -> str:
    if not tx_id:
        return "⚠️ Select a transaction first."
    if not analyst.strip():
        return "⚠️ Enter your analyst name."
    payload = {"transaction_id": tx_id, "analyst": analyst.strip()}
    if label:
        payload["label"] = label
    if proposal_id:
        payload["promote_proposal_id"] = proposal_id
    out, err = api_post("/api/v1/feedback", payload)
    if err:
        return f"❌ {err}"
    msg = f"✅ Recorded for {tx_id}"
    if out.get("label"):
        msg += f": {out['label']}"
    if out.get("promoted_rule_id"):
        msg += f" · rule `{out['promoted_rule_id']}` promoted to SHADOW"
    return msg


def analyze_manual(text: str):
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as e:
        return {"error": f"invalid JSON: {e}"}
    out, err = api_post("/api/v1/analyze", payload)
    return {"error": err} if err else out


def load_rules():
    data, err = api_get("/api/v1/rules")
    if err:
        return f"### 🔴 {err}", pd.DataFrame(), pd.DataFrame()
    th = data["thresholds"]
    md = (f"**Thresholds** STEP_UP ≥ {th['step_up']} · REVIEW ≥ {th['review']} · BLOCK ≥ {th['block']}"
          + (f"\n\n⚠️ **rules.yaml reload error:** {data['last_reload_error']}" if data["last_reload_error"] else ""))
    rules = pd.DataFrame([{k: r[k] for k in ("id", "name", "mode", "action", "condition", "owner", "expires_at",
                                             "priority", "expired")} for r in data["rules"]])
    props = pd.DataFrame([{"id": p["id"], "status": p["status"], "condition": p["rule"]["condition"],
                           "action": p["rule"]["action"], "from tx": p["source_transaction_id"]} for p in data["proposals"]])
    return md, rules, props


# ---------------------------------------------------------------- layout

def create_ui() -> gr.Blocks:
    with gr.Blocks(title="FraudShield AI — SOC") as ui:
        gr.Markdown("# FraudShield AI — SOC console\nSync scoring: rules + LightGBM + SHAP (no LLM). "
                    "Async copilot investigates STEP_UP / REVIEW / BLOCK only.")
        status = gr.Markdown()
        stats = gr.Markdown()
        items = gr.State([])
        with gr.Tabs():
            with gr.Tab("Live"):
                table = gr.Dataframe(headers=LIVE_COLUMNS, interactive=False, wrap=True)
                with gr.Row():
                    with gr.Column(scale=1):
                        selected = gr.Textbox(label="Selected transaction", interactive=False)
                        shap_df = gr.Dataframe(label="Top risk drivers (SHAP)", interactive=False)
                        context = gr.JSON(label="Rules, velocity, graph and event")
                    with gr.Column(scale=1):
                        report = gr.Markdown("_Select a transaction._")
                        proposal = gr.Textbox(label="Drafted rule proposal id", interactive=False)
                        analyst = gr.Textbox(label="Analyst", placeholder="your name")
                        with gr.Row():
                            confirm = gr.Button("Confirm Fraud", variant="stop")
                            false_pos = gr.Button("False Positive")
                            promote = gr.Button("Promote Draft Rule to Shadow", variant="primary")
                        feedback_out = gr.Markdown()
            with gr.Tab("Manual analyze"):
                payload = gr.Code(json.dumps(EXAMPLE_EVENT, indent=2), language="json", label="TransactionEvent")
                run = gr.Button("Analyze", variant="primary")
                result = gr.JSON(label="Result")
            with gr.Tab("Rules"):
                rules_md = gr.Markdown()
                rules_df = gr.Dataframe(label="rules.yaml", interactive=False, wrap=True)
                props_df = gr.Dataframe(label="Copilot rule proposals", interactive=False, wrap=True)
                reload_rules = gr.Button("Refresh rules")

        outputs = [status, stats, table, items]
        ui.load(refresh, outputs=outputs)
        gr.Timer(REFRESH_INTERVAL).tick(refresh, outputs=outputs)
        table.select(select_transaction, inputs=items, outputs=[selected, shap_df, context, report, proposal])
        confirm.click(lambda t, a: send_feedback(t, a, "CONFIRMED_FRAUD", None), [selected, analyst], feedback_out)
        false_pos.click(lambda t, a: send_feedback(t, a, "FALSE_POSITIVE", None), [selected, analyst], feedback_out)
        promote.click(lambda t, a, p: send_feedback(t, a, None, p) if p else "⚠️ No drafted rule for this transaction.",
                      [selected, analyst, proposal], feedback_out)
        run.click(analyze_manual, payload, result)
        ui.load(load_rules, outputs=[rules_md, rules_df, props_df])
        reload_rules.click(load_rules, outputs=[rules_md, rules_df, props_df])
    return ui


if __name__ == "__main__":
    create_ui().launch(server_name=os.getenv("DASHBOARD_HOST", "127.0.0.1"), server_port=DASHBOARD_PORT)  # no auth: keep local
