"""Dashboard logic against the real API (TestClient) and with the API down. No browser needed."""
import pytest
import requests

import dashboard


@pytest.fixture()
def live_api(make_client, monkeypatch):
    with make_client() as c:
        def fake_request(method, url, json=None, timeout=None):
            r = c.request(method, url.replace(dashboard.API_BASE_URL, ""), json=json)
            r.status_code = r.status_code
            return r
        monkeypatch.setattr(dashboard.requests, "request", fake_request)
        yield c


def test_api_down_shows_banner_and_no_rows(monkeypatch):
    def boom(*a, **k):
        raise requests.ConnectionError("refused")
    monkeypatch.setattr(dashboard.requests, "request", boom)
    status, stats, table, items = dashboard.refresh()
    assert "API OFFLINE" in status and table.empty and items == []
    md, rules, props = dashboard.load_rules()
    assert "unreachable" in md and rules.empty


def test_live_flow_select_and_feedback(live_api):
    from conftest import event
    live_api.post("/api/v1/analyze", json=event(transaction_id="D1"))
    live_api.post("/api/v1/analyze", json=event(transaction_id="D2", failed_transaction_count_7d=4,
                                                 timestamp="2024-02-01 10:05:00"))
    status, stats, table, items = dashboard.refresh()
    assert "Scoring engine" in status and "Scored** 2" in stats
    assert list(table["Transaction"]) == ["D2", "D1"] and table.loc[0, "Decision"].endswith(("REVIEW", "BLOCK"))

    class Evt:
        index = [0, 1]
    tx, shap_df, ctx, report, proposal = dashboard.select_transaction(items, Evt())
    assert tx == "D2" and len(shap_df) == 5 and "velocity" in ctx and "graph" in ctx
    assert "COMPLETED" in report and proposal
    assert "Enter your analyst" in dashboard.send_feedback(tx, " ", "CONFIRMED_FRAUD", None)
    assert dashboard.send_feedback(tx, "ana", "CONFIRMED_FRAUD", None).startswith("✅")
    assert "promoted to SHADOW" in dashboard.send_feedback(tx, "ana", None, proposal)
    md, rules, props = dashboard.load_rules()
    assert proposal in set(rules["id"]) and props.loc[0, "status"] == "PROMOTED"


def test_manual_analyze_surfaces_validation_errors(live_api):
    assert dashboard.analyze_manual("{not json")["error"].startswith("invalid JSON")
    assert dashboard.analyze_manual('{"user_id": "u"}')["error"].startswith("HTTP 422")
    out = dashboard.analyze_manual(__import__("json").dumps(dashboard.EXAMPLE_EVENT))
    assert out["decision"] in ("REVIEW", "BLOCK")


def test_ui_builds():
    assert dashboard.create_ui() is not None


def test_banner_describes_each_copilot_backend():
    base = {"model": {"features": 32}, "rules": {"count": 4, "last_reload_error": None},
            "case_store": {"available": True, "cases": 9, "reason": None}}
    det = dashboard.banner({**base, "copilot": {"backend": "deterministic", "ollama": None}}, None)
    assert "deterministic template" in det
    down = dashboard.banner({**base, "copilot": {"backend": "ollama", "ollama": {"model": "m", "reachable": False}}}, None)
    assert "not available" in down


def test_review_filter_and_stable_selection(live_api):
    from conftest import event
    live_api.post("/api/v1/analyze", json=event(transaction_id="A"))
    live_api.post("/api/v1/analyze", json=event(transaction_id="B", failed_transaction_count_7d=4))
    status, _, table, rows = dashboard.refresh()
    assert "Training data" in status and "Legacy synthetic control" in status
    # The visible row can differ from its original index after a sort or refresh.
    class Sorted:
        index = [0, 0]
        row_value = table.iloc[1].tolist()
    assert dashboard.select_transaction(rows, Sorted())[0] == "A"
    assert dashboard.select_transaction(rows[:1], Sorted())[0] == ""
    _, _, filtered, items = dashboard.refresh(rows[0]["decision"])
    assert list(filtered["Transaction"]) == [r["transaction_id"] for r in items]
    assert items and all(r["decision"] == rows[0]["decision"] for r in items)


def test_examples_are_unique_and_evidence_is_advisory():
    import json
    a, b = map(json.loads, [dashboard.example(), dashboard.example()])
    assert a["transaction_id"] != b["transaction_id"]
    r = dict(velocity={"vel_count_24h": 0}, entities={}, probability=.1,
             decision="ALLOW", model_tier="ALLOW", latency_ms=2)
    text = dashboard.evidence(r)
    assert "advisory" in text and "24 h: 0" in text and "unknown" in text
    assert "![x]" not in dashboard.plain("![x](https://invalid.test)")


def test_allowed_event_with_three_confirmed_peers_has_shadow_investigation(make_client, monkeypatch):
    from datetime import datetime, timedelta, timezone
    from conftest import event

    tokens = dict(device_id="dev123", ip_id="ip123", merchant_id="mer123", recipient_id="payee12",
                  payment_token="card789", terminal_id="term789")
    before = datetime.now(timezone.utc) - timedelta(minutes=10)
    with make_client(llm_backend="deterministic") as client:
        for i in range(3):
            body = event(transaction_id=f"prior{i}", user_id=f"user{i}", timestamp=before.isoformat(), **tokens)
            assert client.post("/api/v1/analyze", json=body).json()["decision"] == "ALLOW"
            assert client.post("/api/v1/feedback", json={"transaction_id": f"prior{i}", "analyst": "QA",
                                                         "label": "CONFIRMED_FRAUD"}).status_code == 200
    with make_client(llm_backend="deterministic") as client:
        def request(method, url, json=None, timeout=None):
            return client.request(method, url.replace(dashboard.API_BASE_URL, ""), json=json)
        monkeypatch.setattr(dashboard.requests, "request", request)
        body = event(transaction_id="normal", user_id="new", timestamp=datetime.now(timezone.utc).isoformat(), **tokens)
        row = client.post("/api/v1/analyze", json=body).json()
        assert row["decision"] == "ALLOW" and row["graph_alert"]
        assert {h["id"] for h in row["shadow_rules"]} >= {"R006", "R007"}
        for kind in ("device", "ip", "merchant", "recipient", "payment", "terminal"):
            assert row["entities"][f"entity_{kind}_confirmed_users"] == 3
            assert row["entities"][f"entity_{kind}_confirmed_density"] == 1
        assert "3 of 3" in dashboard.evidence(row) and "dev123" not in dashboard.evidence(row)
        _, _, _, rows = dashboard.refresh("Graph alerts")
        assert rows[0]["transaction_id"] == "normal"
        class Selected:
            index = [0, 0]
        report = dashboard.select_transaction(rows, Selected())[3]
        assert "COMPLETED" in report and "3 of 3" in report
        assert client.post("/api/v1/feedback", json={"transaction_id": "prior0", "analyst": "QA",
                                                     "label": "FALSE_POSITIVE"}).status_code == 200
        after = event(transaction_id="next", user_id="new", timestamp=datetime.now(timezone.utc).isoformat(), **tokens)
        assert client.post("/api/v1/analyze", json=after).json()["entities"]["entity_device_confirmed_users"] == 2


def test_offline_report_viewer_accepts_only_report_content():
    import json
    from dashboard import read_policy_report

    for status in ("selected", "unavailable"):
        outcome = dict(status=status, reason=None, constraints={"budget": .02},
                       cutoff=.8 if status == "selected" else None, operator=">=",
                       policy={"precision": .5} if status == "selected" else None, holdout=None)
        assert read_policy_report(json.dumps({"test": {"constrained_review": outcome}})) == outcome
    assert "error" in read_policy_report("/tmp/eval_report.json")
    assert "error" in read_policy_report('{"test": []}')
