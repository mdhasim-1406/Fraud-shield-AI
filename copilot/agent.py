"""Layer 4: async SOC copilot. A deterministic harness runs read-only tools in a fixed order, asks the local
Ollama model for a JSON report, and validates it with Pydantic. It never changes the live decision.

Statuses are explicit: PENDING, RUNNING, COMPLETED, FAILED_LLM_UNAVAILABLE, FAILED_INVALID_OUTPUT, FAILED_TOOL_ERROR.
"""
import asyncio
import json
import logging
import os
import re
import tempfile
import threading
import uuid
from collections import OrderedDict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from rules.engine import Action, RuleSpec
from schema import CATEGORICAL_FIELDS

logger = logging.getLogger("fraudshield.copilot")
FLAGGED = ("STEP_UP", "REVIEW", "BLOCK")
BACKENDS = ("deterministic", "ollama")
Status = Literal["PENDING", "RUNNING", "COMPLETED", "FAILED_LLM_UNAVAILABLE", "FAILED_INVALID_OUTPUT", "FAILED_TOOL_ERROR"]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class RuleDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=3)
    condition: str = Field(min_length=3)
    action: Action
    rationale: str = Field(min_length=3)


class InvestigationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    summary: str = Field(min_length=10)
    fraud_pattern: str = Field(min_length=3)
    evidence: List[str] = Field(min_length=1)
    recommended_action: Action
    proposed_shadow_rule: Optional[RuleDraft] = None


class Investigation(BaseModel):
    transaction_id: str
    decision: str
    status: Status = "PENDING"
    created_at: str = Field(default_factory=_now)
    updated_at: str = Field(default_factory=_now)
    tool_outputs: Dict[str, Any] = {}
    report: Optional[InvestigationReport] = None
    proposal_id: Optional[str] = None
    proposal_error: Optional[str] = None
    error: Optional[str] = None
    model: Optional[str] = None


# ---------------------------------------------------------------- stores

class BoundedStore:
    """Thread-safe insertion-ordered dict that evicts the oldest entries."""

    def __init__(self, maxlen: int = 10_000):
        self._d: "OrderedDict[str, Any]" = OrderedDict()
        self._lock = threading.Lock()
        self.maxlen = maxlen

    def put(self, key: str, value: Any) -> None:
        with self._lock:
            self._d[key] = value
            self._d.move_to_end(key)
            while len(self._d) > self.maxlen:
                self._d.popitem(last=False)

    def get(self, key: str) -> Any:
        with self._lock:
            return self._d.get(key)

    def values(self) -> List[Any]:
        with self._lock:
            return list(self._d.values())


class ProposalStore:
    """Copilot-drafted SHADOW rules awaiting analyst approval, persisted as JSON."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._items: Dict[str, Dict[str, Any]] = json.loads(self.path.read_text()) if self.path.exists() else {}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".json.tmp")
        with os.fdopen(fd, "w") as f:
            json.dump(self._items, f, indent=2)
        os.replace(tmp, self.path)

    def add(self, rule: RuleSpec, tx_id: str, pattern_summary: str) -> Dict[str, Any]:
        with self._lock:
            item = {"id": rule.id, "status": "DRAFT", "source_transaction_id": tx_id, "pattern_summary": pattern_summary,
                    "created_at": _now(), "rule": rule.model_dump(mode="json", exclude_none=True)}
            self._items[rule.id] = item
            self._save()
            return item

    def get(self, proposal_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._items.get(proposal_id)

    def mark(self, proposal_id: str, status: str) -> None:
        with self._lock:
            self._items[proposal_id]["status"] = status
            self._items[proposal_id]["updated_at"] = _now()
            self._save()

    def all(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._items.values())


# ---------------------------------------------------------------- tools

class CopilotTools:
    """Read-only access to scoring context. draft_shadow_rule only writes a DRAFT proposal, never live rules."""

    def __init__(self, scored: BoundedStore, proposals: ProposalStore, allowed_fields: set,
                 case_store_getter: Callable[[], Any], today: Callable[[], date] = date.today):
        self.scored, self.proposals, self.allowed = scored, proposals, allowed_fields
        self.case_store_getter, self.today = case_store_getter, today

    def _result(self, tx_id: str) -> Dict[str, Any]:
        res = self.scored.get(tx_id)
        if res is None:
            raise KeyError(f"transaction {tx_id} has not been scored")
        return res

    def get_shap_explanation(self, tx_id: str) -> Dict[str, Any]:
        r = self._result(tx_id)
        return {"decision": r["decision"], "model_tier": r["model_tier"], "probability": r["probability"],
                "top_factors": r["shap_top"], "active_rules": r["active_rules"], "shadow_rules": r["shadow_rules"]}

    def get_velocity_and_graph_context(self, tx_id: str) -> Dict[str, Any]:
        r = self._result(tx_id)
        return {"velocity": r["velocity"], "graph": r["graph"], "anomaly_score": r["anomaly_score"],
                "entities": r["entities"], "graph_evidence": r["graph_evidence"],
                "note": "Category novelty is not identity. Null token metrics mean ID unavailable."}

    def search_similar_fraud_cases(self, tx_id: str, top_k: int = 3) -> Dict[str, Any]:
        store = self.case_store_getter()
        if store is None:
            return {"available": False, "cases": [], "reason": "case store not loaded (python -m rag.case_store)"}
        from schema import TransactionEvent
        event = TransactionEvent.model_validate(self._result(tx_id)["event"])
        def eligible(hit):
            if hit.get("transaction_id") == tx_id or hit.get("label") != 1:
                return False
            try:
                at = datetime.fromisoformat(hit["known_at"])
            except (KeyError, TypeError, ValueError):
                return False
            if at.tzinfo is not None:
                at = at.astimezone(timezone.utc).replace(tzinfo=None)
            return at < event.timestamp

        hits = store.search(event.to_context_text(), top_k, eligible=eligible)
        return {"available": True, "cases": [{k: h[k] for k in ("case_id", "label", "similarity", "text")} for h in hits]}

    def draft_shadow_rule(self, tx_id: str, pattern_summary: str, draft: RuleDraft) -> Dict[str, Any]:
        rule_id = re.sub(r"[^A-Za-z0-9_\-]", "_", f"DRAFT-{tx_id[:40]}-{uuid.uuid4().hex[:6]}")
        spec = RuleSpec(id=rule_id, name=draft.name,
                        condition=draft.condition, action=draft.action, mode="SHADOW", owner="soc-copilot",
                        expires_at=self.today() + timedelta(days=30), priority=10,
                        description=f"{draft.rationale} (drafted from {tx_id})")
        spec.compiled(self.allowed)  # raises RuleSyntaxError on unsafe/unknown fields
        return self.proposals.add(spec, tx_id, pattern_summary)


# ---------------------------------------------------------------- deterministic backend

def template_report(decision: str, outputs: Dict[str, Any]) -> InvestigationReport:
    """Offline report built only from tool outputs. It restates the engine's decision; it never re-scores."""
    shap, ctx, sim = (outputs["get_shap_explanation"], outputs["get_velocity_and_graph_context"],
                      outputs["search_similar_fraud_cases"])
    factors, vel = shap["top_factors"], ctx["velocity"]
    fired = [r["id"] for r in shap["active_rules"]]
    drivers = ", ".join(f"{f['feature']}={f['value']} ({f['shap']:+.2f})" for f in factors[:3])
    summary = (f"Decision {decision} at model probability {shap['probability']:.3f}. Top drivers: {drivers}. "
               + (f"Active rules fired: {', '.join(fired)}. " if fired else "No active rule fired. ")
               + f"Anomaly score {ctx['anomaly_score']:.2f}.")
    evidence = [f"SHAP {f['feature']}={f['value']} contributes {f['shap']:+.3f} log-odds" for f in factors]
    evidence.append(f"velocity: {vel.get('vel_count_1h')} prior tx in 1h, {vel.get('vel_count_24h')} in 24h, "
                    f"{vel.get('vel_count_7d')} in 7d")
    evidence.extend(ctx["graph_evidence"])
    if not sim["available"]:
        evidence.append(f"similar-case search unavailable: {sim['reason']}")
    elif sim["cases"]:
        evidence.append(f"nearest fraud case {sim['cases'][0]['case_id']} similarity {sim['cases'][0]['similarity']}")

    # Draft a SHADOW rule from the strongest fraud-ward driver only when no ACTIVE rule already covers the case.
    draft = None
    top = next((f for f in factors if f["shap"] > 0 and f["value"] is not None and f["feature"] != "anomaly_score"), None)
    if decision != "ALLOW" and not fired and top is not None:
        cond = (f"{top['feature']} == {top['value']!r}" if top["feature"] in CATEGORICAL_FIELDS
                else f"{top['feature']} >= {top['value']!r}")
        draft = RuleDraft(name=f"Draft: elevated {top['feature']}", condition=cond, action=decision,
                          rationale=f"{top['feature']} was the strongest fraud-ward driver ({top['shap']:+.2f} log-odds)")
    return InvestigationReport(summary=summary, fraud_pattern=f"driven by {top['feature'] if top else factors[0]['feature']}",
                               evidence=evidence, recommended_action=decision, proposed_shadow_rule=draft)


# ---------------------------------------------------------------- agent

SYSTEM_PROMPT = """You are a fraud investigation assistant for a SOC analyst. You receive tool outputs about one
transaction that the deterministic scoring engine already flagged. Do not change or re-score the decision.
Respond with ONE JSON object only, with exactly these keys:
  "summary": string, 2-4 sentences, cite concrete numbers from the tool outputs,
  "fraud_pattern": short label such as "repeated failed attempts", "account drain" or "no clear pattern",
  "evidence": list of strings, each pointing to a specific tool output value,
  "recommended_action": one of "ALLOW", "STEP_UP", "REVIEW", "BLOCK",
  "proposed_shadow_rule": null or {"name": str, "condition": str, "action": one of the four actions, "rationale": str}
A rule condition uses only these field names, comparison operators (== != < <= > >= in, not in), and/or/not,
+ - * / and numeric/string constants: {fields}.
Never invent fields or facts that are not in the tool outputs."""


class CopilotAgent:
    def __init__(self, tools: CopilotTools, base_url: str, model: str, timeout: float = 120.0,
                 transport: Optional[httpx.AsyncBaseTransport] = None, max_attempts: int = 2,
                 backend: str = "ollama", max_concurrent: int = 2):
        if backend not in BACKENDS:
            raise ValueError(f"LLM_BACKEND must be one of {BACKENDS}, got {backend!r}")
        self.tools, self.base_url, self.model, self.timeout = tools, base_url.rstrip("/"), model, timeout
        self.transport, self.max_attempts, self.backend = transport, max_attempts, backend
        self._sem = asyncio.Semaphore(max(1, max_concurrent))  # bounds simultaneous Ollama calls after a big batch
        self.jobs = BoundedStore()

    def enqueue(self, tx_id: str, decision: str, *, shadow=False) -> Optional[Investigation]:
        if decision not in FLAGGED and not shadow:
            return None
        inv = Investigation(transaction_id=tx_id, decision=decision)
        self.jobs.put(tx_id, inv)
        return inv

    def get(self, tx_id: str) -> Optional[Investigation]:
        return self.jobs.get(tx_id)

    def _update(self, inv: Investigation, **changes) -> Investigation:
        inv = inv.model_copy(update={**changes, "updated_at": _now()})
        self.jobs.put(inv.transaction_id, inv)
        return inv

    async def _chat(self, messages: List[Dict[str, str]]) -> str:
        async with httpx.AsyncClient(base_url=self.base_url, timeout=self.timeout, transport=self.transport, trust_env=False) as client:
            resp = await client.post("/api/chat", json={"model": self.model, "messages": messages, "stream": False,
                                                       "format": "json", "options": {"temperature": 0, "seed": 42}})
            resp.raise_for_status()
            return resp.json()["message"]["content"]

    async def investigate(self, tx_id: str) -> Investigation:
        inv = self.jobs.get(tx_id)
        if inv is None:
            raise KeyError(f"no investigation queued for {tx_id}")
        inv = self._update(inv, status="RUNNING",
                           model=self.model if self.backend == "ollama" else "deterministic-template")
        try:
            outputs = {
                "get_shap_explanation": self.tools.get_shap_explanation(tx_id),
                "get_velocity_and_graph_context": self.tools.get_velocity_and_graph_context(tx_id),
                "search_similar_fraud_cases": self.tools.search_similar_fraud_cases(tx_id, top_k=3),
            }
        except Exception as e:  # noqa: BLE001 - recorded as an explicit failed status
            return self._update(inv, status="FAILED_TOOL_ERROR", error=f"{type(e).__name__}: {e}")
        inv = self._update(inv, tool_outputs=outputs)
        if self.backend == "deterministic":
            try:
                report = template_report(inv.decision, outputs)
            except Exception as e:  # noqa: BLE001 - explicit failed status instead of a job stuck in RUNNING
                return self._update(inv, status="FAILED_TOOL_ERROR", error=f"template_report: {type(e).__name__}: {e}")
            return self._finish(inv, tx_id, report)
        async with self._sem:
            return await self._ask_ollama(inv, tx_id, outputs)

    async def _ask_ollama(self, inv: Investigation, tx_id: str, outputs: Dict[str, Any]) -> Investigation:
        fields = ", ".join(sorted(self.tools.allowed))
        messages = [{"role": "system", "content": SYSTEM_PROMPT.replace("{fields}", fields)},
                    {"role": "user", "content": json.dumps({"transaction_id": tx_id, "tool_outputs": outputs}, default=str)}]
        report, last_error = None, None
        for _ in range(self.max_attempts):
            try:
                content = await self._chat(messages)
            except (httpx.TransportError, httpx.HTTPStatusError, KeyError, ValueError) as e:
                logger.warning("ollama unavailable for %s: %s", tx_id, e)
                return self._update(inv, status="FAILED_LLM_UNAVAILABLE", error=f"{type(e).__name__}: {e}")
            try:
                report = InvestigationReport.model_validate_json(content)
                break
            except ValidationError as e:
                last_error = f"{e.error_count()} validation errors: {str(e)[:500]}"
                messages += [{"role": "assistant", "content": content},
                             {"role": "user", "content": f"Invalid output: {last_error}. Return only the corrected JSON object."}]
        if report is None:
            return self._update(inv, status="FAILED_INVALID_OUTPUT", error=last_error)

        return self._finish(inv, tx_id, report)

    def _finish(self, inv: Investigation, tx_id: str, report: InvestigationReport) -> Investigation:
        proposal_id, proposal_error = None, None
        if report.proposed_shadow_rule is not None:
            try:
                proposal_id = self.tools.draft_shadow_rule(tx_id, report.fraud_pattern, report.proposed_shadow_rule)["id"]
            except Exception as e:  # noqa: BLE001 - invalid draft is reported, the report itself still stands
                proposal_error = f"{type(e).__name__}: {e}"
        return self._update(inv, status="COMPLETED", report=report, proposal_id=proposal_id, proposal_error=proposal_error)
