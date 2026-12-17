"""Analyst feedback loop: label flagged transactions and promote copilot-drafted rules into rules.yaml as SHADOW."""
import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from copilot.agent import BoundedStore, ProposalStore
from rules.engine import RuleSpec, append_rule
from schema import TransactionEvent


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    transaction_id: str = Field(min_length=1)
    label: Optional[Literal["CONFIRMED_FRAUD", "FALSE_POSITIVE"]] = None
    analyst: str = Field(min_length=1)
    notes: Optional[str] = None
    promote_proposal_id: Optional[str] = None


class FeedbackError(ValueError):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class FeedbackService:
    def __init__(self, log_path: Path, scored: BoundedStore, proposals: ProposalStore, rules_path: Path,
                 allowed_fields: set, on_label: Callable[[TransactionEvent, int], None],
                 case_store_getter: Callable[[], Any]):
        self.log_path, self.scored, self.proposals, self.rules_path = Path(log_path), scored, proposals, Path(rules_path)
        self.allowed, self.on_label, self.case_store_getter = allowed_fields, on_label, case_store_getter
        self._lock = threading.Lock()
        self._promote_lock = threading.Lock()  # one promotion at a time: no duplicate rule ids from double clicks

    def submit(self, req: FeedbackRequest) -> Dict[str, Any]:
        if req.label is None and req.promote_proposal_id is None:
            raise FeedbackError(422, "provide a label, a promote_proposal_id, or both")
        result = self.scored.get(req.transaction_id)
        if result is None:
            raise FeedbackError(404, f"transaction {req.transaction_id} was not scored by this server")
        out: Dict[str, Any] = {"transaction_id": req.transaction_id, "label": req.label, "promoted_rule_id": None,
                               "case_store_updated": False}

        if req.promote_proposal_id is not None:
            with self._promote_lock:
                proposal = self.proposals.get(req.promote_proposal_id)
                if proposal is None:
                    raise FeedbackError(404, f"proposal {req.promote_proposal_id} not found")
                if proposal["source_transaction_id"] != req.transaction_id:
                    raise FeedbackError(409, "proposal belongs to another transaction")
                if proposal["status"] != "DRAFT":
                    raise FeedbackError(409, f"proposal {req.promote_proposal_id} is already {proposal['status']}")
                spec = RuleSpec.model_validate({**proposal["rule"], "mode": "SHADOW", "owner": f"analyst:{req.analyst}"})
                append_rule(self.rules_path, spec, self.allowed)  # validates the whole file before an atomic replace
                self.proposals.mark(spec.id, "PROMOTED")
                out["promoted_rule_id"] = spec.id

        with self._lock:
            return self._record(req, result, out)

    def _record(self, req, result, out):
        if req.label is not None:
            event = TransactionEvent.model_validate(result["event"])
            label = int(req.label == "CONFIRMED_FRAUD")
            self.on_label(event, label)
            store = self.case_store_getter()
            if store is not None and not label:
                out["case_store_updated"] = store.retract(f"feedback:{event.transaction_id}")
            if store is not None and label == 1:
                from rag.case_store import case_from_event
                out["case_store_updated"] = store.add([case_from_event(event, 1, "feedback")]) > 0

        entry = {"at": datetime.now(timezone.utc).isoformat(), **req.model_dump(), "decision": result["decision"],
                 "probability": result["probability"], **{k: out[k] for k in ("promoted_rule_id", "case_store_updated")}}
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a") as f:
            f.write(json.dumps(entry) + "\n")
        return out
