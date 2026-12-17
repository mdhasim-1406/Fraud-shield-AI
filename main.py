"""FraudShield AI v3 API.

Sync path (POST /analyze, /analyze/batch): schema -> features -> LightGBM + SHAP -> rules -> decision. No language model or remote service.
Async path: flagged decisions (STEP_UP / REVIEW / BLOCK) queue a copilot investigation as a background task.
"""
import asyncio
import json
import logging
import statistics
import threading
from collections import Counter, deque
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import httpx
import uvicorn
from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from config import settings
from copilot.agent import BoundedStore, CopilotAgent, CopilotTools, ProposalStore
from copilot.feedback import FeedbackError, FeedbackRequest, FeedbackService
from features.pipeline import RULE_CONTEXT_FIELDS, FeatureBuilder
from models.journal import Journal
from models.scorer import DuplicateTransaction, InvalidEvent, Scorer, build_rule_engine
from schema import TransactionEvent, load_dataset

logging.basicConfig(level=settings.LOG_LEVEL, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger("fraudshield.api")
MAX_BATCH = 500


class BatchRequest(BaseModel):
    transactions: List[TransactionEvent] = Field(min_length=1, max_length=MAX_BATCH)


def load_case_store(directory: Path, artifacts: Path):
    """Return (store, reason). The offline tfidf store is built on first start; minilm must be built explicitly.
    A missing or broken store is reported, never replaced by fake embeddings."""
    directory = Path(directory)
    try:
        from rag.case_store import CaseStore, build_default_store
        if not (directory / "manifest.json").exists():
            if settings.EMBEDDING_BACKEND != "tfidf":
                return None, f"no case store at {directory}; build it with: python -m rag.case_store"
            return build_default_store(directory, "tfidf", artifacts=artifacts), None
        stored = json.loads((directory / "manifest.json").read_text())["encoder"]
        expected = "tfidf-svd" if settings.EMBEDDING_BACKEND == "tfidf" else settings.EMBEDDING_MODEL
        if stored != expected:
            return None, (f"case store was built with {stored} but EMBEDDING_BACKEND={settings.EMBEDDING_BACKEND}; "
                          f"delete {directory} or rebuild with: python -m rag.case_store")
        return CaseStore.load(directory), None
    except Exception as e:  # noqa: BLE001 - surfaced in /health and every similar-case tool call
        logger.error("case store unavailable: %s", e)
        return None, f"{type(e).__name__}: {e}"


class AppState:
    def __init__(self, artifacts_dir: Path, rules_path: Path, proposals_path: Path, history,
                 case_store_loader: Optional[Callable[[], tuple]], ollama_transport: Optional[httpx.AsyncBaseTransport],
                 llm_backend: str):
        self.rules = build_rule_engine(rules_path)
        self.lock = threading.Lock()
        self.healthy = True
        velocity = None
        if settings.REDIS_PORT:
            from redis import Redis
            from features.velocity_store import RedisVelocityStore
            velocity = RedisVelocityStore(Redis(host="127.0.0.1", port=settings.REDIS_PORT, socket_timeout=1))
            velocity.redis.ping()
        self.scorer = Scorer.load(artifacts_dir, self.rules, history=history, builder=FeatureBuilder(velocity))
        self.journal = Journal(proposals_path.parent / "decisions.sqlite3")
        self.scored = BoundedStore(10_000)
        self.recent: deque = deque(maxlen=500)
        self.counts: Counter = Counter()
        for item in self.journal.records():
            self.scorer.observe(TransactionEvent.model_validate(item["event"]))
            self._remember(item)
        for payload, label, at in self.journal.outcomes():
            self.scorer.add_label(TransactionEvent.model_validate(payload), label, at)
        self.case_store, self.case_store_error = (case_store_loader() if case_store_loader else
            load_case_store(settings.CASE_STORE_DIR / self.scorer.meta["dataset_sha256"], artifacts_dir))
        self.proposals = ProposalStore(proposals_path)
        tools = CopilotTools(self.scored, self.proposals, RULE_CONTEXT_FIELDS, lambda: self.case_store)
        self.copilot = CopilotAgent(tools, settings.OLLAMA_BASE_URL, settings.OLLAMA_MODEL, settings.OLLAMA_TIMEOUT,
                                    transport=ollama_transport, backend=llm_backend, max_concurrent=settings.MAX_CONCURRENT)
        self.feedback = FeedbackService(Path(artifacts_dir) / "feedback.jsonl", self.scored, self.proposals, rules_path,
                                        RULE_CONTEXT_FIELDS, self._label, lambda: self.case_store)

    def _label(self, event, label, key, payload):
        with self.lock:
            if not self.healthy:
                raise FeedbackError(503, "restart to replay the decision journal")
            known_at = self.journal.confirm(event.transaction_id, label, key, payload)
            if known_at is not None:
                try:
                    self.scorer.add_label(event, label, known_at)
                except Exception as exc:
                    self.healthy = False
                    logger.exception("outcome projection unavailable")
                    raise FeedbackError(503, "restart to replay the outcome journal") from exc
            return known_at

    def _remember(self, result):
        self.scored.put(result["transaction_id"], result)
        self.recent.append(result["transaction_id"])
        self.counts[result["decision"]] += 1
        self.counts["shadow_hits"] += len(result["shadow_rules"])
        self.counts["shadow_reviews"] += result["shadow_review"]

    def score(self, event: TransactionEvent, tasks: BackgroundTasks, key=None) -> Dict[str, Any]:
        with self.lock:
            replay = self.journal.replay(key, event)
            if replay is not None:
                return replay
            if not self.healthy:
                raise HTTPException(503, "restart to replay the decision journal")
            try:
                result = self.scorer.score(event, lambda r: self.journal.append(key, r)).to_dict()
            except (InvalidEvent, DuplicateTransaction):
                raise
            except Exception as exc:
                # After an interrupted projection we cannot safely continue from partial history.
                self.healthy = False
                logger.exception("scoring unavailable")
                raise HTTPException(503, "scoring unavailable; recover from the decision journal") from exc
            inv = self.copilot.enqueue(event.transaction_id, result["decision"], shadow=result["graph_alert"])
            if inv is not None:
                tasks.add_task(self.copilot.investigate, event.transaction_id)
            result["investigation_status"] = inv.status if inv else None
            self._remember(result)
            return result


def create_app(artifacts_dir: Path = settings.ARTIFACTS_DIR, rules_path: Path = settings.RULES_PATH,
               proposals_path: Path = settings.PROPOSALS_PATH, history_path: Optional[Path] = None,
               case_store_loader: Optional[Callable[[], tuple]] = None,
               ollama_transport: Optional[httpx.AsyncBaseTransport] = None,
               simulator_enabled: bool = settings.SIMULATOR_ENABLED,
               llm_backend: str = settings.LLM_BACKEND) -> FastAPI:

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        history = load_dataset(history_path) if history_path else None
        app.state.fs = AppState(Path(artifacts_dir), Path(rules_path), Path(proposals_path), history,
                                case_store_loader, ollama_transport,
                                llm_backend)
        logger.info("FraudShield ready: %d rules, history=%d rows, case_store=%s", len(app.state.fs.rules.specs),
                    0 if history is None else len(history), "ok" if app.state.fs.case_store else "unavailable")
        sim_task = None
        if simulator_enabled:
            from simulation_manager import TransactionSimulator
            sim_task = asyncio.create_task(TransactionSimulator(settings.API_BASE_URL, settings.DATASET_PATH,
                                                                settings.SIMULATOR_INTERVAL).run())
        try:
            yield
        finally:
            if sim_task:
                sim_task.cancel()
            app.state.fs.journal.db.close()
            if settings.REDIS_PORT:
                app.state.fs.scorer.builder.velocity.close()

    app = FastAPI(title="FraudShield AI", version="3.0.0", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=settings.CORS_ORIGINS, allow_credentials=False,
                       allow_methods=["GET", "POST"], allow_headers=["Content-Type", "Idempotency-Key"])

    def fs() -> AppState:
        return app.state.fs

    @app.get("/")
    def root():
        return {"service": "FraudShield AI", "version": "3.0.0", "docs": "/docs", "health": "/health"}

    @app.get("/health")
    async def health():
        s = fs()
        ollama = None  # only probed when the copilot actually uses Ollama
        if s.copilot.backend == "ollama":
            ollama = {"base_url": settings.OLLAMA_BASE_URL, "model": settings.OLLAMA_MODEL}
            try:
                async with httpx.AsyncClient(base_url=settings.OLLAMA_BASE_URL, timeout=1.0, trust_env=False,
                                             transport=ollama_transport) as c:
                    tags = (await c.get("/api/tags")).json().get("models", [])
                    ollama["reachable"] = True
                    ollama["model_pulled"] = any(m.get("name", "").startswith(settings.OLLAMA_MODEL) for m in tags)
            except Exception as e:  # noqa: BLE001 - reported, scoring does not depend on Ollama
                ollama.update(reachable=False, error=f"{type(e).__name__}: {e}")
        return {
            "status": "ok" if s.healthy else "unavailable",
            "scoring_engine": "ready" if s.healthy else "unavailable",
            "mode": "observe_only", "velocity": "redis" if settings.REDIS_PORT else "memory",
            "model": {"source": s.scorer.meta["source"], "id": s.scorer.model_id,
                      "review_above": s.scorer.meta["review_above"], "features": len(s.scorer.meta["features"]), "dataset_sha256": s.scorer.meta["dataset_sha256"][:12]},
            "rules": {"count": len(s.rules.specs), "last_reload_error": s.rules.last_reload_error},
            "case_store": {"available": s.case_store is not None, "cases": len(s.case_store) if s.case_store else 0,
                           "reason": s.case_store_error},
            "copilot": {"backend": s.copilot.backend, "ollama": ollama},
        }

    @app.post("/api/v1/analyze")
    def analyze(event: TransactionEvent, tasks: BackgroundTasks,
                idempotency_key: Optional[str] = Header(None, min_length=1, max_length=128)):
        try:
            return fs().score(event, tasks, idempotency_key)
        except InvalidEvent as e:
            raise HTTPException(status_code=422, detail=str(e))
        except DuplicateTransaction as e:
            raise HTTPException(status_code=409, detail=str(e))

    @app.post("/api/v1/analyze/batch")
    def analyze_batch(req: BatchRequest, tasks: BackgroundTasks):
        results = []
        for event in req.transactions:
            try:
                results.append(fs().score(event, tasks))
            except (InvalidEvent, DuplicateTransaction) as e:
                results.append({"transaction_id": event.transaction_id, "error": str(e),
                                "status_code": 422 if isinstance(e, InvalidEvent) else 409})
        return {"count": len(results), "results": results}

    @app.get("/api/v1/transaction/{tx_id}")
    def transaction(tx_id: str):
        result = fs().scored.get(tx_id)
        if result is None:
            raise HTTPException(status_code=404, detail=f"transaction {tx_id} was not scored by this server")
        inv = fs().copilot.get(tx_id)
        return {**result, "investigation_status": inv.status if inv else None}

    @app.get("/api/v1/investigations/{tx_id}")
    def investigation(tx_id: str):
        inv = fs().copilot.get(tx_id)
        if inv is not None:
            return inv.model_dump()
        scored = fs().scored.get(tx_id)
        detail = (f"no investigation: decision was {scored['decision']}" if scored
                  else f"transaction {tx_id} was not scored by this server")
        raise HTTPException(status_code=404, detail=detail)

    @app.get("/api/v1/rules")
    def rules():
        s = fs()
        s.rules.maybe_reload()
        today = date.today()
        return {
            "thresholds": s.rules.thresholds.model_dump(),
            "rules": [{**r.model_dump(mode="json"), "expired": r.expires_at < today} for r in s.rules.specs],
            "proposals": s.proposals.all(),
            "last_reload_error": s.rules.last_reload_error,
            "recent_shadow_hits": list(s.rules.shadow_log)[-50:],
        }

    @app.post("/api/v1/feedback")
    def feedback(req: FeedbackRequest, idempotency_key: Optional[str] = Header(None, min_length=1, max_length=128)):
        try:
            return fs().feedback.submit(req, idempotency_key)
        except DuplicateTransaction as e:
            raise HTTPException(status_code=409, detail=str(e))
        except FeedbackError as e:
            raise HTTPException(status_code=e.status, detail=str(e))

    @app.get("/api/v1/recent-transactions")
    def recent(limit: int = Query(50, ge=1, le=500)):
        s = fs()
        out = []
        for tx_id in list(s.recent)[::-1][:limit]:
            r = s.scored.get(tx_id)
            if r is None:
                continue
            inv = s.copilot.get(tx_id)
            out.append({**r, "investigation_status": inv.status if inv else None})
        return out

    @app.get("/api/v1/stats")
    def stats():
        s = fs()
        lat = [r["latency_ms"] for r in (s.scored.get(t) for t in list(s.recent)) if r]
        inv = Counter(i.status for i in s.copilot.jobs.values())
        return {
            "total_scored": sum(s.counts[d] for d in ("ALLOW", "STEP_UP", "REVIEW", "BLOCK")),
            "decisions": {d: s.counts[d] for d in ("ALLOW", "STEP_UP", "REVIEW", "BLOCK")},
            "shadow_rule_hits": s.counts["shadow_hits"], "shadow_reviews": s.counts["shadow_reviews"],
            "latency_ms": {"p50": round(statistics.median(lat), 3) if lat else None,
                           "p95": round(sorted(lat)[int(0.95 * (len(lat) - 1))], 3) if lat else None,
                           "window": len(lat)},
            "investigations": dict(inv),
        }

    return app


app = create_app()

if __name__ == "__main__":
    uvicorn.run("main:app", host=settings.HOST, port=settings.PORT, reload=settings.DEBUG)
