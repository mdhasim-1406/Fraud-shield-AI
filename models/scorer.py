"""Process-local, outcome-blind serving. No language model in the decision path."""
import hashlib
import json
import math
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.utils.validation import check_is_fitted
from scipy.special import expit

from features.graph_features import evidence
from features.pipeline import DYNAMIC_FEATURES, MODEL_FEATURES, RULE_CONTEXT_FIELDS, FeatureBuilder, to_model_frame
from models.anomaly import AnomalyModel
from rules.engine import RuleEngine, decide, model_tier
from schema import CATEGORICAL_FIELDS, TransactionEvent


class DuplicateTransaction(ValueError):
    pass


class InvalidEvent(ValueError):
    pass


class ArtifactsMissing(FileNotFoundError):
    pass


def _clean(value: Any):
    if isinstance(value, (np.floating, float)):
        return round(float(value), 6) if math.isfinite(value) else None
    return int(value) if isinstance(value, np.integer) else value


@dataclass
class ScoreResult:
    transaction_id: str
    user_id: str
    decision: str
    model_tier: str
    probability: float
    uncalibrated_probability: float
    anomaly_score: float
    active_rules: list
    shadow_rules: list
    shap_top: list
    velocity: dict
    graph: dict
    entities: dict
    graph_alert: bool
    graph_evidence: list[str]
    model_id: str
    source: str
    shadow_review: bool
    latency_ms: float
    scored_at: str
    event: dict = field(repr=False)

    def to_dict(self):
        return asdict(self)


class Scorer:
    def __init__(self, booster, anomaly, calibrator, meta, rules, builder=None):
        self.booster, self.anomaly, self.calibrator, self.meta, self.rules = booster, anomaly, calibrator, meta, rules
        self.model_id = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()[:16]
        self.serving_from = datetime.fromisoformat(meta["serving_from"])
        self.builder = builder or FeatureBuilder()
        self.seen = set()
        self._lock = threading.Lock()

    @classmethod
    def load(cls, artifacts_dir, rules, history=None, builder=None):
        root = Path(artifacts_dir) / "model"
        needed = ("lgbm.txt", "anomaly.joblib", "calibrator.joblib")
        if not all((root / name).is_file() for name in (*needed, "feature_meta.json")):
            raise ArtifactsMissing(f"incomplete model at {root}; run: python -m models.train")
        try:
            meta = json.loads((root / "feature_meta.json").read_text())
            expected = MODEL_FEATURES if meta["source"] == "legacy_control" else DYNAMIC_FEATURES
            digest = lambda value: isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)
            if (meta["version"] != 3 or meta["features"] != expected
                    or meta["source"] not in {"synthetic_sessions", "local_csv", "legacy_control"}
                    or not digest(meta["dataset_sha256"])
                    or datetime.fromisoformat(meta["serving_from"]).tzinfo is not None
                    or type(meta["review_above"]) not in (float, int)
                    or not 0 <= meta["review_above"] <= 1
                    or not all(digest(meta["model_sha256"][name]) for name in needed)):
                raise ValueError("unsupported or invalid model metadata")
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError("invalid model manifest; retrain with python -m models.train") from exc

        # Integrity checks detect accidental mixing, not maliciously replaced manifests.
        # Load only trusted, locally trained files.
        for name in needed:
            if hashlib.sha256((root / name).read_bytes()).hexdigest() != meta["model_sha256"][name]:
                raise ValueError(f"artifact checksum mismatch: {name}")
        booster = lgb.Booster(model_file=str(root / "lgbm.txt"))
        anomaly = AnomalyModel.load(root / "anomaly.joblib")
        calibrator = joblib.load(root / "calibrator.joblib")
        if (booster.feature_name() != expected or booster.num_model_per_iteration() != 1
                or not isinstance(anomaly, AnomalyModel) or not isinstance(calibrator, LogisticRegression)):
            raise ValueError("incompatible model components; retrain with python -m models.train")
        check_is_fitted(anomaly.forest)
        check_is_fitted(calibrator)
        if (calibrator.n_features_in_ != 1 or list(calibrator.classes_) != [0, 1]
                or not np.isfinite(calibrator.coef_).all() or not np.isfinite(calibrator.intercept_).all()
                or not math.isfinite(anomaly.lo) or not math.isfinite(anomaly.hi) or anomaly.lo > anomaly.hi):
            raise ValueError("invalid model components; retrain with python -m models.train")
        scorer = cls(booster, anomaly, calibrator, meta, rules, builder)
        if history is not None:
            for rec in history.to_dict("records"):
                scorer.observe(TransactionEvent.model_validate(rec))
        return scorer

    def observe(self, event):
        if event.transaction_id in self.seen:
            raise DuplicateTransaction(f"transaction {event.transaction_id} was already scored")
        self.builder.commit(event)
        self.seen.add(event.transaction_id)

    def score(self, event: TransactionEvent, persist=None) -> ScoreResult:
        if event.fraud_label is not None or event.risk_score is not None:
            raise InvalidEvent("labels and upstream risk scores are offline-only")
        if event.timestamp < self.serving_from:
            raise InvalidEvent(f"event predates model freeze: {self.serving_from.isoformat()} UTC")
        with self._lock:
            if event.transaction_id in self.seen:
                raise DuplicateTransaction(f"transaction {event.transaction_id} was already scored")
            result = self._evaluate(event)
            if persist:
                persist(result)  # durable before feature updates; recover projections by replaying the journal
            self.observe(event)
            return result

    def _evaluate(self, event):
        start = time.perf_counter()
        features = self.builder.online(event)
        frame = to_model_frame([features])
        features["anomaly_score"] = float(self.anomaly.transform(frame)[0])
        frame["anomaly_score"] = features["anomaly_score"]
        frame = frame[self.meta["features"]]
        # LightGBM's native TreeSHAP returns per-feature log-odds and an intercept in a single pass.
        contributions = self.booster.predict(frame, pred_contrib=True, num_threads=1)[0]
        margin = float(contributions.sum())
        probability = float(self.calibrator.predict_proba([[margin]])[0, 1])
        ctx = {**event.model_dump(), **features, "model_probability": probability}
        evaluation = self.rules.evaluate(ctx, tx_id=event.transaction_id)
        thresholds = self.rules.thresholds
        top = []
        for i in np.argsort(-np.abs(contributions[:-1]))[:5]:
            name = frame.columns[i]
            value = str(features[name]) if name in CATEGORICAL_FIELDS else _clean(features[name])
            top.append(dict(feature=name, value=value, shap=round(float(contributions[i]), 6)))
        links = {k: _clean(v) for k, v in features.items() if k.startswith("entity_")}
        return ScoreResult(
            transaction_id=event.transaction_id, user_id=event.user_id,
            decision=decide(probability, thresholds, evaluation), model_tier=model_tier(probability, thresholds),
            probability=probability, uncalibrated_probability=float(expit(margin)),
            anomaly_score=_clean(features["anomaly_score"]), active_rules=[asdict(h) for h in evaluation.active_hits],
            shadow_rules=[asdict(h) for h in evaluation.shadow_hits], shap_top=top,
            velocity={k: _clean(v) for k, v in features.items() if k.startswith(("vel_", "secs_", "user_prior", "amount_to"))},
            graph={k: _clean(v) for k, v in features.items() if k.startswith("graph_")},
            entities=links, graph_evidence=evidence(links),
            graph_alert=any(hit.id in {"R006", "R007"} for hit in evaluation.shadow_hits),
            model_id=self.model_id, source=self.meta["source"], shadow_review=probability > self.meta["review_above"],
            latency_ms=round((time.perf_counter() - start) * 1000, 3),
            scored_at=datetime.now(timezone.utc).isoformat(), event=event.model_dump(mode="json"))

    def add_label(self, event: TransactionEvent, label: int, known_at):
        with self._lock:
            self.builder.graph.add_label(event.model_dump(), label, known_at)


def build_rule_engine(path: Path) -> RuleEngine:
    return RuleEngine(path, allowed_fields=RULE_CONTEXT_FIELDS)
