"""Local, observe-only risk console. All decisions and investigations come from the HTTP API."""
import json
import os
from datetime import datetime, timezone
from html import escape
from urllib.parse import quote
from uuid import uuid4

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import gradio as gr
import pandas as pd
import requests

from config import local_host, settings

API_BASE_URL = settings.API_BASE_URL.rstrip("/")
DASHBOARD_PORT = int(os.getenv("DASHBOARD_PORT", "7860"))
REFRESH_INTERVAL = float(os.getenv("REFRESH_INTERVAL", "5"))
TIERS = {"ALLOW": "#0d9488", "STEP_UP": "#ca8a04", "REVIEW": "#ea580c", "BLOCK": "#e11d48"}
LIVE_COLUMNS = ["Decision", "Transaction", "Risk", "Amount", "User", "Scored UTC", "Rules", "Shadow review", "Investigation"]
SOURCE = {"synthetic_sessions": "Synthetic sessions", "local_csv": "Local CSV", "legacy_control": "Legacy synthetic control"}
EXAMPLE_EVENT = {
    "transaction_id": "DEMO-0001", "user_id": "DEMO-USER", "transaction_amount": 250.0, "transaction_type": "Online",
    "timestamp": "2024-01-15T14:30:00", "account_balance": 5000.0, "device_type": "Mobile", "location": "Tokyo",
    "merchant_category": "Electronics", "ip_address_flag": 1, "previous_fraudulent_activity": 0,
    "daily_transaction_count": 4, "avg_transaction_amount_7d": 120.0, "failed_transaction_count_7d": 4,
    "card_type": "Visa", "card_age": 12, "transaction_distance": 850.0, "authentication_method": "Password",
}


def _call(method, path, payload=None):
    try:
        resp = requests.request(method, f"{API_BASE_URL}{path}", json=payload, timeout=10)
        data = resp.json()
    except ValueError:
        return None, "Invalid JSON returned by the API"
    except requests.RequestException as exc:
        return None, f"API unreachable: {type(exc).__name__}"
    if resp.status_code >= 400:
        return None, f"HTTP {resp.status_code}: {data.get('detail', 'Request failed')}"
    return data, None


def api_get(path):
    return _call("GET", path)


def api_post(path, payload):
    return _call("POST", path, payload)


def plain(value):
    """Render untrusted report text as text, not Markdown links or external images."""
    return escape(str(value)).replace("[", "&#91;").replace("!", "&#33;").replace(chr(96), "&#96;")


def banner(health, error):
    if error:
        return f"**API OFFLINE** · {plain(error)}. The queue is unavailable."
    model, rules, store, cp = (health[k] for k in ("model", "rules", "case_store", "copilot"))
    ol = cp.get("ollama") or {}
    copilot = ("deterministic template" if cp["backend"] == "deterministic" else
               plain(ol.get("model")) if ol.get("reachable") and ol.get("model_pulled") else "local model not available")
    parts = ["**Scoring engine** " + ("paused" if health.get("scoring_engine") == "unavailable" else "ready"),
             "**Training data** " + SOURCE.get(model.get("source"), "Unspecified"),
             f"**History** {plain(health.get('velocity', 'unknown'))}", f"**Rules** {rules['count']}",
             f"**Cases** {store['cases'] if store['available'] else 'unavailable'}", f"**Copilot** {copilot}"]
    if rules.get("last_reload_error"):
        parts.append("**Reload failed:** " + plain(rules["last_reload_error"]))
    return " · ".join(parts)


def stats_markdown(stats):
    if not stats:
        return ""
    lat = stats["latency_ms"]
    timing = "No timings yet" if lat["p50"] is None else f"p50 {lat['p50']} ms · p95 {lat['p95']} ms"
    cards = "".join(f'<div class="tier" style="border-top-color:{color}">{key.replace("_", " ")}'
                    f'<strong>{int(stats["decisions"][key]):,}</strong></div>' for key, color in TIERS.items())
    return (f'<div class="tiers">{cards}</div>\n\n**Scored** {stats["total_scored"]:,} · '
            f'**Shadow reviews** {stats.get("shadow_reviews", 0):,} · **Shadow rule hits** {stats["shadow_rule_hits"]:,}'
            f' · **Scoring** {timing}')


def live_table(items):
    rows = [[r["decision"], r["transaction_id"], f"{r['probability']:.2%}", f"{r['event']['transaction_amount']:,.2f}",
             r["user_id"], r["scored_at"][11:19], ", ".join(h["id"] for h in r["active_rules"]) or "—",
             "Graph" if r.get("graph_alert") else "Yes" if r.get("shadow_review") else "No", r.get("investigation_status") or "—"] for r in items]
    return pd.DataFrame(rows, columns=LIVE_COLUMNS)


def refresh(tier="All"):
    health, error = api_get("/health")
    status = banner(health, error)
    if error:
        return status, "", live_table([]), []
    items, err = api_get("/api/v1/recent-transactions?limit=100")
    if err:
        return status + " · " + plain(err), "", live_table([]), []
    stats, err = api_get("/api/v1/stats")
    if tier == "Graph alerts":
        items = [r for r in items if r.get("graph_alert")]
    elif tier != "All":
        items = [r for r in items if r["decision"] == tier]
    if not items:
        status += (" · No events yet. Use **Test event** to score a sample." if tier == "All"
                   else " · No matching decisions in the latest 100.")
    return status, plain(err) if err else stats_markdown(stats), live_table(items), items


def shap_table(result):
    return pd.DataFrame([{"Feature": s["feature"], "Value": s["value"], "Log-odds": s["shap"],
                          "Risk": "Higher" if s["shap"] > 0 else "Lower" if s["shap"] < 0 else "Neutral"}
                         for s in result["shap_top"]])


def investigation_markdown(inv, error):
    if not inv:
        return plain(error) if error else "No investigation."
    head = f"**Status** {plain(inv['status'])}"
    if inv["status"] != "COMPLETED":
        return head + " · " + plain(inv.get("error") or "Refresh the report to check progress.")
    rep = inv["report"]
    lines = [head, "", plain(rep["summary"]), "",
             f"**Pattern** {plain(rep['fraud_pattern'])} · **Suggested action** {plain(rep['recommended_action'])} (advisory)", ""]
    lines += [f"- {plain(e)}" for e in rep["evidence"]]
    rule = rep.get("proposed_shadow_rule")
    if rule:
        lines += ["", f"**Draft** {plain(rule['condition'])} → {plain(rule['action'])}", plain(rule["rationale"])]
        if inv.get("proposal_error"):
            lines += ["", "Rejected: " + plain(inv["proposal_error"])]
    return "\n".join(lines)


def investigation(tx):
    if not tx:
        return "Select a transaction first.", ""
    inv, err = api_get("/api/v1/investigations/" + quote(tx, safe=""))
    return investigation_markdown(inv, err), (inv or {}).get("proposal_id") or ""


def select_transaction(items, evt: gr.SelectData):
    # A sorted/refreshing table can move a row between click and callback. Prefer the displayed ID.
    row = getattr(evt, "row_value", None)
    index = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
    if row:
        r = next((r for r in items if r["transaction_id"] == row[1]), None)
    else:
        r = items[index] if isinstance(index, int) and 0 <= index < len(items) else None
    if not r:
        return "", pd.DataFrame(), {}, "Selection expired. Choose a row again.", ""
    tx = r["transaction_id"]
    report = ("No investigation for an allowed event.", "") if r["decision"] == "ALLOW" and not (r.get("graph_alert") or r.get("investigation_status")) else investigation(tx)
    return tx, shap_table(r), r, *report


def evidence(r):
    if not r:
        return "Select a transaction to inspect it."
    v, linked = r["velocity"], r.get("entities", {})
    def count(obj, key):
        n = obj.get(key)
        return "unknown" if n is None else f"{n:g}"
    return (f"**{r['decision']}** · Risk {r['probability']:.2%} · Model tier {r['model_tier']} · {r['latency_ms']:.1f} ms\n\n"
            f"**Prior transactions** · 10 min: {count(v, 'vel_count_10m')} · 24 h: {count(v, 'vel_count_24h')}\n\n"
            f"**Graph context (advisory)** · Other accounts on this device in 24 h: {count(linked, 'entity_device_other_users_24h')}"
            f" · At this terminal in 1 h: {count(linked, 'entity_terminal_other_users_1h')}. A shared ID is not proof of fraud."
            + "".join(f"\n\n{plain(line)}" for line in r.get("graph_evidence", [])))


def send_feedback(tx_id, analyst, label=None, proposal_id=None):
    if not tx_id:
        return "Select a transaction first."
    if not analyst.strip():
        return "Enter your analyst name."
    if not label and not proposal_id:
        return "No draft available for this transaction."
    payload = {"transaction_id": tx_id, "analyst": analyst.strip()}
    if label:
        payload["label"] = label
    if proposal_id:
        payload["promote_proposal_id"] = proposal_id
    out, err = api_post("/api/v1/feedback", payload)
    if err:
        return plain(err)
    note = f"✅ Recorded for {plain(tx_id)}"
    if out.get("label"):
        note += ": " + plain(out["label"])
    if out.get("promoted_rule_id"):
        note += f" · rule {plain(out['promoted_rule_id'])} promoted to SHADOW"
    return note


def example():
    return json.dumps({**EXAMPLE_EVENT, "transaction_id": "DEMO-" + uuid4().hex[:12],
                       "timestamp": datetime.now(timezone.utc).isoformat()}, indent=2)


def analyze_manual(text):
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        return {"error": f"invalid JSON: {exc}"}
    if not isinstance(payload, dict):
        return {"error": "Expected a transaction object."}
    out, err = api_post("/api/v1/analyze", payload)
    return {"error": err} if err else out



def read_policy_report(text):
    """Display an explicitly pasted offline result; there are no server file reads or writes."""
    try:
        if not text or len(text) > 1_000_000:
            raise ValueError("Paste a report smaller than 1 MB.")
        report = json.loads(text)
        result = report["test"]["constrained_review"]
        if not isinstance(result, dict) or result.get("status") not in {"selected", "unavailable"}:
            raise ValueError("Expected a constrained cutoff result.")
        return {key: result[key] for key in ("status", "reason", "constraints", "cutoff", "operator", "policy", "holdout")}
    except (ValueError, KeyError, TypeError):
        return {"error": "Paste a valid eval_report.json from a run with cutoff constraints."}


def load_rules():
    data, err = api_get("/api/v1/rules")
    if err:
        return plain(err), pd.DataFrame(), pd.DataFrame()
    th = data["thresholds"]
    md = (f"**Thresholds** STEP_UP ≥ {th['step_up']} · REVIEW ≥ {th['review']} · BLOCK ≥ {th['block']}"
          + (f"\n\n**Reload error:** {plain(data['last_reload_error'])}" if data["last_reload_error"] else ""))
    rules = pd.DataFrame([{k: r[k] for k in ("id", "name", "mode", "action", "condition", "owner", "expires_at",
                                             "priority", "expired")} for r in data["rules"]])
    props = pd.DataFrame([{"id": p["id"], "status": p["status"], "condition": p["rule"]["condition"],
                           "action": p["rule"]["action"], "from tx": p["source_transaction_id"]} for p in data["proposals"]])
    return md, rules, props


CSS = """
.gradio-container {width:min(1280px,100vw);min-width:0 !important;box-sizing:border-box;max-width:min(1280px,100vw) !important;margin:auto}
#mast {background:#102736;border-radius:14px;padding:20px 24px;color:#e0f2fe;display:flex;align-items:center;
       justify-content:space-between;gap:12px;flex-wrap:wrap}
#mast h1 {font-size:25px;font-weight:700;margin:0;color:white;letter-spacing:-.6px}
#mast span {font-size:12px;letter-spacing:1.6px;color:#99f6e4;font-weight:700}
#mast > div {color:#e0f2fe}
.tiers {display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin-bottom:12px}
.tiers .tier {border:1px solid var(--border-color-primary);border-top-width:3px;border-radius:10px;
              padding:12px 18px;font:600 12px system-ui;letter-spacing:1.2px}
.tier strong {display:block;font:650 26px system-ui;letter-spacing:0;font-variant-numeric:tabular-nums}
@media(max-width:600px) {
  .tiers {grid-template-columns:1fr 1fr;gap:6px}
  .tiers .tier {padding:8px 12px}
  .gradio-container .main, .gradio-container .contain, .gradio-container .wrap,
  .gradio-container .tabs, .gradio-container .block, .gradio-container .gap, .gradio-container .form,
  .gradio-container .tabitem, .gradio-container .row, .gradio-container .column {min-width:0 !important;max-width:100%}
  .gradio-container [data-testid="dataframe"] {max-width:100%;overflow-x:auto}
}
"""


def create_ui():
    with gr.Blocks(title="FraudShield • Risk operations") as ui:
        gr.HTML('<header id="mast"><h1>FraudShield</h1><span>OBSERVE ONLY</span>'
                '<div>No live payment feed. Decisions do not move or block funds.</div></header>')
        status, stats = gr.Markdown(), gr.Markdown()
        items = gr.State([])
        with gr.Tabs():
            with gr.Tab("Review queue"):
                with gr.Row():
                    tier = gr.Radio(["All", *TIERS, "Graph alerts"], value="All", label="Filter the latest 100 decisions", scale=4)
                    update = gr.Button("Refresh queue", scale=1)
                table = gr.Dataframe(headers=LIVE_COLUMNS, label="Select a row for its evidence", interactive=False,
                                     max_height=285, row_count=0)
                with gr.Row():
                    with gr.Column(min_width=275):
                        selected = gr.Textbox(label="Selected transaction", interactive=False)
                        summary = gr.Markdown("Select a transaction to inspect it.")
                        drivers = gr.Dataframe(label="Top SHAP contributions to the raw model score", interactive=False,
                                               wrap=True, row_count=0)
                        with gr.Accordion("Event, rules & model details", open=False):
                            context = gr.JSON(show_label=False)
                    with gr.Column(min_width=275):
                        with gr.Row():
                            gr.Markdown("### Investigation", scale=3)
                            reload_case = gr.Button("Refresh report", size="sm")
                        report = gr.Markdown("Reports are separate from the original decision.")
                        with gr.Accordion("Analyst actions", open=False):
                            analyst = gr.Textbox(label="Analyst name")
                            with gr.Row():
                                confirm = gr.Button("Confirm fraud", variant="stop")
                                false_pos = gr.Button("Mark false positive")
                            proposal = gr.Textbox(label="Draft rule ID", interactive=False)
                            promote = gr.Button("Add draft to shadow only")
                            feedback = gr.Markdown()
            with gr.Tab("Test event"):
                gr.Markdown("**Synthetic example** · Scoring adds an event to the local journal. No merchant data is required.")
                with gr.Row():
                    with gr.Column(min_width=275):
                        payload = gr.Textbox(value=example, lines=11, max_lines=22, label="Event JSON")
                        with gr.Row():
                            reset = gr.Button("New example")
                            run = gr.Button("Score event", variant="primary")
                    result = gr.JSON(label="API result")
            with gr.Tab("Rules & drafts"):
                gr.Markdown("Only unexpired active rules can change a decision. Shadow matches are logged for evaluation.")
                with gr.Row():
                    rules_md = gr.Markdown(scale=4)
                    reload_rules = gr.Button("Refresh rules")
                rules_df = gr.Dataframe(label="Rule registry", interactive=False, wrap=True, row_count=0)
                props_df = gr.Dataframe(label="Proposals", interactive=False, wrap=True, row_count=0)
            with gr.Tab("Offline evaluation"):
                gr.Markdown("Paste the local evaluation report from a constrained cutoff run. This view cannot change decisions or rules.")
                report_json = gr.Textbox(label="eval_report.json", lines=5, max_lines=10)
                cutoff_view = gr.JSON(label="Review cutoff and holdout metrics")
                gr.Button("Show cutoff result").click(read_policy_report, report_json, cutoff_view)

        outputs = [status, stats, table, items]
        rules_out = [rules_md, rules_df, props_df]
        ui.load(refresh, tier, outputs)
        gr.Timer(REFRESH_INTERVAL).tick(refresh, tier, outputs, show_progress="hidden")
        tier.input(refresh, tier, outputs)
        update.click(refresh, tier, outputs)
        table.select(select_transaction, items, [selected, drivers, context, report, proposal]).then(
            evidence, context, summary).then(lambda: "", outputs=feedback)
        reload_case.click(investigation, selected, [report, proposal])
        confirm.click(lambda t, a: send_feedback(t, a, "CONFIRMED_FRAUD"), [selected, analyst], feedback)
        false_pos.click(lambda t, a: send_feedback(t, a, "FALSE_POSITIVE"), [selected, analyst], feedback)
        promote.click(lambda t, a, p: send_feedback(t, a, proposal_id=p), [selected, analyst, proposal], feedback).then(
            load_rules, outputs=rules_out)
        reset.click(example, outputs=payload)
        run.click(analyze_manual, payload, result).then(refresh, tier, outputs)
        ui.load(load_rules, outputs=rules_out)
        reload_rules.click(load_rules, outputs=rules_out)
    return ui


if __name__ == "__main__":
    theme = gr.themes.Soft(primary_hue="teal", neutral_hue="slate", font=["system-ui"], font_mono=["monospace"])
    create_ui().launch(server_name=local_host(os.getenv("DASHBOARD_HOST", "127.0.0.1")), share=False, server_port=DASHBOARD_PORT,
                       css=CSS, theme=theme, footer_links=[])
