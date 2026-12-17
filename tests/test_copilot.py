import asyncio
import json
import shutil
from datetime import date, datetime, timezone

import httpx
import pytest
import yaml

from config import settings
from conftest import event
from copilot.agent import BoundedStore, CopilotAgent, CopilotTools, ProposalStore
from copilot.feedback import FeedbackError, FeedbackRequest, FeedbackService
from features.pipeline import RULE_CONTEXT_FIELDS
from rag.case_store import CaseStore
from schema import TransactionEvent
from test_case_store import FakeEncoder, cases

GOOD = {"summary": "Four failed attempts in 7 days drove the BLOCK; amount 120.00 is normal for the user.",
        "fraud_pattern": "repeated failed attempts", "evidence": ["failed_transaction_count_7d = 4 (top SHAP factor)"],
        "recommended_action": "REVIEW",
        "proposed_shadow_rule": {"name": "Failed attempts plus flagged IP", "action": "STEP_UP",
                                 "condition": "failed_transaction_count_7d >= 3 and ip_address_flag == 1",
                                 "rationale": "Catch the precursor of the R001 pattern"}}


def ollama(responses, calls):
    """MockTransport replaying a list of /api/chat outputs (str content, or an Exception to raise)."""
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content))
        item = responses[min(len(calls) - 1, len(responses) - 1)]
        if isinstance(item, Exception):
            raise item
        return httpx.Response(200, json={"message": {"role": "assistant", "content": item}})
    return httpx.MockTransport(handler)


@pytest.fixture()
def env(tmp_path, scorer):
    rules_path = tmp_path / "rules.yaml"
    shutil.copy(settings.RULES_PATH, rules_path)
    scored = BoundedStore()
    res = scorer.score(TransactionEvent.model_validate(event(transaction_id="TX_F", failed_transaction_count_7d=4)))
    scored.put(res.transaction_id, res.to_dict())
    store = CaseStore.create(tmp_path / "cases", FakeEncoder(), cases(5))
    proposals = ProposalStore(tmp_path / "proposals.json")
    tools = CopilotTools(scored, proposals, RULE_CONTEXT_FIELDS, lambda: store, today=lambda: date(2026, 12, 14))
    return dict(tools=tools, scored=scored, store=store, proposals=proposals, rules_path=rules_path, result=res,
                scorer=scorer)


def run(agent, tx="TX_F"):
    agent.enqueue(tx, "BLOCK")
    return asyncio.run(agent.investigate(tx))


def test_only_flagged_decisions_are_enqueued(env):
    agent = CopilotAgent(env["tools"], "http://ollama", "m")
    assert agent.enqueue("A", "ALLOW") is None and agent.get("A") is None
    for d in ("STEP_UP", "REVIEW", "BLOCK"):
        assert agent.enqueue(f"X{d}", d).status == "PENDING"


def test_tools_return_real_context(env):
    t = env["tools"]
    shap = t.get_shap_explanation("TX_F")
    assert len(shap["top_factors"]) == 5 and shap["decision"] == env["result"].decision
    assert set(t.get_velocity_and_graph_context("TX_F")["graph"]) == set(env["result"].graph)
    sim = t.search_similar_fraud_cases("TX_F", top_k=3)
    assert sim["available"] and len(sim["cases"]) == 3
    with pytest.raises(KeyError):
        t.get_shap_explanation("never-scored")


def test_completed_report_validates_and_drafts_shadow_rule(env):
    calls = []
    agent = CopilotAgent(env["tools"], "http://ollama", "gemma2:2b", transport=ollama([json.dumps(GOOD)], calls))
    inv = run(agent)
    assert inv.status == "COMPLETED" and inv.report.recommended_action == "REVIEW"
    assert set(inv.tool_outputs) == {"get_shap_explanation", "get_velocity_and_graph_context", "search_similar_fraud_cases"}
    assert calls[0]["format"] == "json" and calls[0]["options"]["temperature"] == 0
    assert "failed_transaction_count_7d" in calls[0]["messages"][1]["content"]
    prop = env["proposals"].get(inv.proposal_id)
    assert prop["status"] == "DRAFT" and prop["rule"]["mode"] == "SHADOW" and prop["rule"]["owner"] == "soc-copilot"
    assert agent.get("TX_F").status == "COMPLETED"


def test_ollama_offline_is_explicit_failure(env):
    agent = CopilotAgent(env["tools"], "http://ollama", "m",
                         transport=ollama([httpx.ConnectError("connection refused")], []))
    inv = run(agent)
    assert inv.status == "FAILED_LLM_UNAVAILABLE" and inv.report is None and "ConnectError" in inv.error


def test_invalid_output_retries_then_fails_explicitly(env):
    calls = []
    agent = CopilotAgent(env["tools"], "http://ollama", "m",
                         transport=ollama(['{"summary": "too short"}', "not json at all"], calls))
    inv = run(agent)
    assert inv.status == "FAILED_INVALID_OUTPUT" and inv.report is None and len(calls) == 2
    assert "Invalid output" in calls[1]["messages"][-1]["content"]


def test_invalid_output_then_valid_retry_completes(env):
    agent = CopilotAgent(env["tools"], "http://ollama", "m",
                         transport=ollama(['{"verdict": "fraud"}', json.dumps({**GOOD, "proposed_shadow_rule": None})], []))
    inv = run(agent)
    assert inv.status == "COMPLETED" and inv.proposal_id is None


def test_unsafe_drafted_rule_is_rejected_but_report_kept(env):
    bad = {**GOOD, "proposed_shadow_rule": {**GOOD["proposed_shadow_rule"], "condition": "__import__('os')"}}
    agent = CopilotAgent(env["tools"], "http://ollama", "m", transport=ollama([json.dumps(bad)], []))
    inv = run(agent)
    assert inv.status == "COMPLETED" and inv.proposal_id is None and "RuleSyntaxError" in inv.proposal_error
    assert env["proposals"].all() == []


def test_unscored_transaction_is_tool_error(env):
    agent = CopilotAgent(env["tools"], "http://ollama", "m", transport=ollama([json.dumps(GOOD)], []))
    assert run(agent, tx="GHOST").status == "FAILED_TOOL_ERROR"


def feedback_service(env, labels):
    def label(ev, lab, *_):
        labels.append((ev.transaction_id, lab))
        return datetime.now(timezone.utc)

    return FeedbackService(env["rules_path"].parent / "feedback.jsonl", env["scored"], env["proposals"], env["rules_path"],
                           RULE_CONTEXT_FIELDS, label, lambda: env["store"])


def test_feedback_logs_label_updates_graph_and_case_store(env):
    labels = []
    svc = feedback_service(env, labels)
    out = svc.submit(FeedbackRequest(transaction_id="TX_F", label="CONFIRMED_FRAUD", analyst="ana"))
    assert labels == [("TX_F", 1)] and out["case_store_updated"]
    assert any(c["case_id"] == "feedback:TX_F" for c in env["store"].cases)
    line = json.loads((env["rules_path"].parent / "feedback.jsonl").read_text().splitlines()[-1])
    assert line["label"] == "CONFIRMED_FRAUD" and line["analyst"] == "ana" and line["decision"] == env["result"].decision
    svc.submit(FeedbackRequest(transaction_id="TX_F", label="FALSE_POSITIVE", analyst="bo"))
    assert labels[-1] == ("TX_F", 0)
    restored = CaseStore.load(env["store"].dir, FakeEncoder())
    assert not any(c["case_id"] == "feedback:TX_F" for c in restored.cases)
    assert restored.index.ntotal == len(restored) == 5


def test_feedback_promotes_draft_into_rules_yaml_as_shadow(env):
    agent = CopilotAgent(env["tools"], "http://ollama", "m", transport=ollama([json.dumps(GOOD)], []))
    pid = run(agent).proposal_id
    svc = feedback_service(env, [])
    out = svc.submit(FeedbackRequest(transaction_id="TX_F", analyst="ana", promote_proposal_id=pid))
    rules = yaml.safe_load(env["rules_path"].read_text())["rules"]
    promoted = next(r for r in rules if r["id"] == pid)
    assert out["promoted_rule_id"] == pid and promoted["mode"] == "SHADOW" and promoted["owner"] == "analyst:ana"
    assert env["proposals"].get(pid)["status"] == "PROMOTED"
    with pytest.raises(FeedbackError) as e:
        svc.submit(FeedbackRequest(transaction_id="TX_F", analyst="ana", promote_proposal_id=pid))
    assert e.value.status == 409


@pytest.mark.parametrize("req,status", [
    (dict(transaction_id="NOPE", label="CONFIRMED_FRAUD", analyst="a"), 404),
    (dict(transaction_id="TX_F", analyst="a"), 422),
    (dict(transaction_id="TX_F", analyst="a", promote_proposal_id="missing"), 404),
])
def test_feedback_errors_are_explicit(env, req, status):
    with pytest.raises(FeedbackError) as e:
        feedback_service(env, []).submit(FeedbackRequest(**req))
    assert e.value.status == status


# ---- deterministic backend (offline default) and concurrency cap

def test_deterministic_backend_completes_without_any_llm(env):
    def never(request):
        raise AssertionError("deterministic backend must not call Ollama")
    agent = CopilotAgent(env["tools"], "http://ollama", "m", transport=httpx.MockTransport(never), backend="deterministic")
    inv = run(agent)
    assert inv.status == "COMPLETED" and inv.model == "deterministic-template"
    rep = inv.report
    assert rep.recommended_action == inv.decision == "BLOCK" and "failed_transaction_count_7d" in rep.summary
    assert any("SHAP" in e for e in rep.evidence)
    assert rep.proposed_shadow_rule is None  # R001 (ACTIVE) already covers this case: no redundant draft


def test_deterministic_backend_drafts_valid_shadow_rule_when_no_active_rule_fired(env):
    res = env["scored"].get("TX_F")
    env["scored"].put("TX_N", {**res, "transaction_id": "TX_N", "active_rules": [],
                               "shap_top": [{"feature": "transaction_distance", "value": 4200.5, "shap": 0.4},
                                            {"feature": "location", "value": "Tokyo", "shap": -0.1}]})
    agent = CopilotAgent(env["tools"], "http://ollama", "m", backend="deterministic")
    agent.enqueue("TX_N", "REVIEW")
    inv = asyncio.run(agent.investigate("TX_N"))
    draft = inv.report.proposed_shadow_rule
    assert draft.condition == "transaction_distance >= 4200.5" and draft.action == "REVIEW"
    prop = env["proposals"].get(inv.proposal_id)
    assert prop["status"] == "DRAFT" and prop["rule"]["mode"] == "SHADOW"


def test_unknown_backend_rejected(env):
    with pytest.raises(ValueError):
        CopilotAgent(env["tools"], "http://ollama", "m", backend="unsupported")


def test_max_concurrent_bounds_parallel_ollama_calls(env):
    import asyncio as aio
    state = {"now": 0, "peak": 0}

    async def handler(request):
        state["now"] += 1
        state["peak"] = max(state["peak"], state["now"])
        await aio.sleep(0.05)
        state["now"] -= 1
        return httpx.Response(200, json={"message": {"content": json.dumps({**GOOD, "proposed_shadow_rule": None})}})

    res = env["scored"].get("TX_F")
    for i in range(6):
        env["scored"].put(f"C{i}", {**res, "transaction_id": f"C{i}"})
    agent = CopilotAgent(env["tools"], "http://ollama", "m", transport=httpx.MockTransport(handler), max_concurrent=2)

    async def go():
        for i in range(6):
            agent.enqueue(f"C{i}", "BLOCK")
        return await aio.gather(*(agent.investigate(f"C{i}") for i in range(6)))

    out = aio.run(go())
    assert all(i.status == "COMPLETED" for i in out) and state["peak"] == 2


def test_template_failure_is_explicit_not_stuck_running(env):
    env["scored"].put("TX_E", {**env["scored"].get("TX_F"), "transaction_id": "TX_E", "shap_top": []})
    agent = CopilotAgent(env["tools"], "http://ollama", "m", backend="deterministic")
    agent.enqueue("TX_E", "REVIEW")
    inv = asyncio.run(agent.investigate("TX_E"))
    assert inv.status == "FAILED_TOOL_ERROR" and "template_report" in inv.error


def test_concurrent_promotion_adds_rule_once(env):
    import threading
    agent = CopilotAgent(env["tools"], "http://ollama", "m", transport=ollama([json.dumps(GOOD)], []))
    pid = run(agent).proposal_id
    svc = feedback_service(env, [])
    outcomes = []

    def go():
        try:
            svc.submit(FeedbackRequest(transaction_id="TX_F", analyst="a", promote_proposal_id=pid))
            outcomes.append("ok")
        except FeedbackError as e:
            outcomes.append(e.status)
    threads = [threading.Thread(target=go) for _ in range(4)]
    [t.start() for t in threads]; [t.join() for t in threads]
    ids = [r["id"] for r in yaml.safe_load(env["rules_path"].read_text())["rules"]]
    assert ids.count(pid) == 1 and outcomes.count("ok") == 1 and outcomes.count(409) == 3


def test_case_search_ranks_only_prior_eligible_evidence(env):
    ev = TransactionEvent.model_validate(env["scored"].get("TX_F")["event"])
    future_and_self = [
        {"case_id": "future", "label": 1, "text": ev.to_context_text(), "known_at": "2025-01-01"},
        {"case_id": "tie", "label": 1, "text": ev.to_context_text(), "known_at": "2024-02-01T15:30:00+05:30"},
        {"case_id": "self", "label": 1, "text": ev.to_context_text(), "known_at": "2023-01-01",
         "transaction_id": "TX_F"},
        {"case_id": "unknown", "label": 1, "text": ev.to_context_text()},
    ]
    env["store"].add(future_and_self)
    assert env["store"].search(ev.to_context_text(), 1)[0]["case_id"] in {c["case_id"] for c in future_and_self}
    cases_found = env["tools"].search_similar_fraud_cases("TX_F", top_k=3)["cases"]
    assert len(cases_found) == 3 and all(c["case_id"].startswith("c") for c in cases_found)
