import asyncio
import json

import httpx
import pytest

from conftest import event
from simulation_manager import TransactionSimulator

CAMEL = {k.split("_")[0] + "".join(p.capitalize() for p in k.split("_")[1:]): v for k, v in event().items()}


def test_health_reports_components(make_client):
    with make_client() as c:
        h = c.get("/health").json()
        assert h["scoring_engine"] == "ready" and h["rules"]["count"] >= 4
        assert h["case_store"]["available"] and h["copilot"]["ollama"]["reachable"] and h["copilot"]["ollama"]["model_pulled"]
    with make_client(up=False, with_store=False) as c:
        h = c.get("/health").json()
        assert not h["copilot"]["ollama"]["reachable"] and h["case_store"] == {"available": False, "cases": 0, "reason": "not built"}


def test_analyze_allow_has_no_investigation(make_client):
    with make_client() as c:
        r = c.post("/api/v1/analyze", json=event(transaction_id="A1"))
        assert r.status_code == 200
        body = r.json()
        assert body["decision"] == "ALLOW" and body["investigation_status"] is None
        assert body["latency_ms"] < 100 and len(body["shap_top"]) == 5
        assert c.get("/api/v1/investigations/A1").json()["detail"] == "no investigation: decision was ALLOW"


def test_flagged_transaction_runs_async_investigation(make_client):
    with make_client() as c:
        body = c.post("/api/v1/analyze", json=event(transaction_id="F1", failed_transaction_count_7d=4)).json()
        assert body["decision"] in ("REVIEW", "BLOCK") and body["investigation_status"] == "PENDING"
        inv = c.get("/api/v1/investigations/F1").json()  # TestClient runs background tasks before returning
        assert inv["status"] == "COMPLETED" and inv["report"]["fraud_pattern"] == "repeated failed attempts"
        assert inv["proposal_id"] and c.get("/api/v1/rules").json()["proposals"][0]["status"] == "DRAFT"


def test_ollama_down_does_not_affect_scoring(make_client):
    with make_client(up=False) as c:
        body = c.post("/api/v1/analyze", json=event(transaction_id="F2", failed_transaction_count_7d=4)).json()
        assert body["decision"] in ("REVIEW", "BLOCK")
        inv = c.get("/api/v1/investigations/F2").json()
        assert inv["status"] == "FAILED_LLM_UNAVAILABLE" and inv["report"] is None


def test_camel_case_payload_and_malformed_rejected(make_client):
    with make_client() as c:
        r = c.post("/api/v1/analyze", json={**CAMEL, "transactionId": "C1"})
        assert r.status_code == 200 and r.json()["event"]["user_id"] == "USER_NEW_1"
        assert r.json()["event"]["transaction_amount"] == 120.0
        bad = dict(event(transaction_id="C2"))
        bad.pop("transaction_amount")
        assert c.post("/api/v1/analyze", json=bad).status_code == 422
        assert c.post("/api/v1/analyze", json={**event(transaction_id="C3"), "location": "Mars"}).status_code == 422
        assert c.post("/api/v1/analyze", json=event(transaction_id="C1")).status_code == 409


def test_batch(make_client):
    with make_client() as c:
        txs = [event(transaction_id=f"B{i}", timestamp=f"2024-05-01 10:{i:02d}:00") for i in range(3)]
        r = c.post("/api/v1/analyze/batch", json={"transactions": txs + [txs[0]]}).json()
        assert r["count"] == 4 and r["results"][-1]["status_code"] == 409
        assert r["results"][2]["velocity"]["vel_count_10m"] == 2
        assert c.post("/api/v1/analyze/batch", json={"transactions": []}).status_code == 422


def test_feedback_promote_and_rules_endpoint(make_client):
    with make_client() as c:
        c.post("/api/v1/analyze", json=event(transaction_id="P1", failed_transaction_count_7d=4))
        pid = c.get("/api/v1/investigations/P1").json()["proposal_id"]
        r = c.post("/api/v1/feedback", json={"transaction_id": "P1", "label": "CONFIRMED_FRAUD", "analyst": "ana",
                                             "promote_proposal_id": pid})
        assert r.status_code == 200 and r.json()["promoted_rule_id"] == pid and r.json()["case_store_updated"]
        rules = c.get("/api/v1/rules").json()
        promoted = next(x for x in rules["rules"] if x["id"] == pid)
        assert promoted["mode"] == "SHADOW" and rules["proposals"][0]["status"] == "PROMOTED"
        assert c.post("/api/v1/feedback", json={"transaction_id": "ZZ", "label": "FALSE_POSITIVE",
                                                "analyst": "a"}).status_code == 404
        assert c.post("/api/v1/feedback", json={"transaction_id": "P1", "label": "MAYBE", "analyst": "a"}).status_code == 422


def test_recent_and_stats(make_client):
    with make_client() as c:
        for i in range(3):
            c.post("/api/v1/analyze", json=event(transaction_id=f"S{i}", failed_transaction_count_7d=4 * (i == 2)))
        recent = c.get("/api/v1/recent-transactions?limit=2").json()
        assert [r["transaction_id"] for r in recent] == ["S2", "S1"]
        s = c.get("/api/v1/stats").json()
        assert s["total_scored"] == 3 and s["latency_ms"]["p50"] is not None
        assert s["investigations"] == {"COMPLETED": 1}
        json.dumps(recent)


def test_simulator_posts_schema_valid_events_through_real_api(make_client, dataset, tmp_path):
    hist = tmp_path / "sim.csv"
    dataset.head(3000).to_csv(hist, index=False)
    with make_client() as c:
        def handler(request: httpx.Request) -> httpx.Response:
            r = c.post(request.url.path, content=request.content, headers={"content-type": "application/json"})
            return httpx.Response(r.status_code, content=r.content, headers={"content-type": "application/json"})
        sim = TransactionSimulator("http://api", hist, interval=0, seed=7, transport=httpx.MockTransport(handler))
        for _ in range(40):
            sim.next_events()  # every scenario validates against TransactionEvent
        asyncio.run(sim.run(max_cycles=10))
        assert sim.sent >= 10
        assert c.get("/api/v1/stats").json()["total_scored"] == sim.sent


def test_deterministic_backend_is_default_offline_path(make_client):
    with make_client(up=False, llm_backend="deterministic") as c:
        h = c.get("/health").json()
        assert h["copilot"] == {"backend": "deterministic", "ollama": None}
        c.post("/api/v1/analyze", json=event(transaction_id="DET1", failed_transaction_count_7d=4))
        inv = c.get("/api/v1/investigations/DET1").json()
        assert inv["status"] == "COMPLETED" and inv["model"] == "deterministic-template"
        assert inv["report"]["recommended_action"] == inv["decision"]


def test_transaction_endpoint(make_client):
    with make_client() as c:
        c.post("/api/v1/analyze", json=event(transaction_id="TR1", failed_transaction_count_7d=4))
        r = c.get("/api/v1/transaction/TR1").json()
        assert r["transaction_id"] == "TR1" and r["investigation_status"] == "COMPLETED" and len(r["shap_top"]) == 5
        assert c.get("/api/v1/transaction/NOPE").status_code == 404
