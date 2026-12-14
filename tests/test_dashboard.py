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
