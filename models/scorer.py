"""Layer 2 online scorer: features -> anomaly -> LightGBM -> calibration -> SHAP -> rules -> 4-tier decision.

Deterministic, in-process and network-free. Target p50 well under 100 ms per transaction.
"""
import json
import math
import threading
import time
import warnings
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap

from features.pipeline import MODEL_FEATURES, RULE_CONTEXT_FIELDS, FeatureBuilder, to_model_frame
from models.anomaly import AnomalyModel
from rules.engine import RuleEngine, decide, model_tier
from schema import CATEGORICAL_FIELDS, TransactionEvent

TOP_K_SHAP = 5
# shap >= 0.45 warns on every call that binary LightGBM output is a [neg, pos] list; we index pos explicitly.
warnings.filterwarnings("ignore", message="LightGBM binary classifier with TreeExplainer")


class DuplicateTransaction(ValueError):
    pass


class ArtifactsMissing(FileNotFoundError):
    pass


def _clean(value: Any) -> Any:
    """numpy / NaN -> JSON-safe Python."""
    if isinstance(value, (np.floating, float)):
        return None if math.isnan(float(value)) else round(float(value), 6)
    if isinstance(value, np.integer):
        return int(value)
    return value


@dataclass
class ScoreResult:
    transaction_id: str
    user_id: str
    decision: str
    model_tier: str
    probability: float
    uncalibrated_probability: float
    anomaly_score: float
    active_rules: List[Dict[str, Any]]
    shadow_rules: List[Dict[str, Any]]
    shap_top: List[Dict[str, Any]]
    velocity: Dict[str, Any]
    graph: Dict[str, Any]
    latency_ms: float
    scored_at: str
    event: Dict[str, Any] = field(repr=False)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class Scorer:
    def __init__(self, booster: lgb.Booster, anomaly: AnomalyModel, calibrator, meta: Dict[str, Any],
                 rules: RuleEngine, builder: Optional[FeatureBuilder] = None):
        if meta["features"] != MODEL_FEATURES:
            raise ValueError("artifact feature list does not match code; retrain with python -m models.train")
        self.booster, self.anomaly, self.calibrator, self.meta, self.rules = booster, anomaly, calibrator, meta, rules
        self.builder = builder or FeatureBuilder()
        self.explainer = shap.TreeExplainer(booster)
        self.seen: set = set()
        self._lock = threading.Lock()

    @classmethod
    def load(cls, artifacts_dir: Path, rules: RuleEngine, history: Optional[pd.DataFrame] = None) -> "Scorer":
        model_dir = Path(artifacts_dir) / "model"
        needed = ["lgbm.txt", "anomaly.joblib", "calibrator.joblib", "feature_meta.json"]
        missing = [n for n in needed if not (model_dir / n).exists()]
        if missing:
            raise ArtifactsMissing(f"missing {missing} in {model_dir}; run: python -m models.train")
        scorer = cls(lgb.Booster(model_file=str(model_dir / "lgbm.txt")), AnomalyModel.load(model_dir / "anomaly.joblib"),
                     joblib.load(model_dir / "calibrator.joblib"),
                     json.loads((model_dir / "feature_meta.json").read_text()), rules)
        if history is not None:
            scorer.warm_up(history)
        return scorer

    def warm_up(self, history: pd.DataFrame) -> None:
        """Replay labelled history (canonical, time-sorted) into the velocity store and graph."""
        for rec in history.to_dict("records"):
            event = TransactionEvent.model_validate(rec)
            self.builder.commit(event, rec.get("fraud_label"))
            self.seen.add(event.transaction_id)

    def score(self, event: TransactionEvent) -> ScoreResult:
        start = time.perf_counter()
        with self._lock:
            if event.transaction_id in self.seen:
                raise DuplicateTransaction(f"transaction {event.transaction_id} was already scored")
            feats = self.builder.online(event)
            X = to_model_frame([feats])
            feats["anomaly_score"] = float(self.anomaly.transform(X)[0])
            X["anomaly_score"] = feats["anomaly_score"]
            X = X[MODEL_FEATURES]
            raw = float(self.booster.predict(X)[0])  # uncalibrated probability; calibrator was fit on the same scale
            probability = float(self.calibrator.predict([raw])[0])
            contrib = self.explainer.shap_values(X)
            contrib = np.asarray(contrib[1] if isinstance(contrib, list) else contrib)[0]  # log-odds space

            ctx = {**event.model_dump(), **feats, "model_probability": probability}
            evaluation = self.rules.evaluate(ctx, tx_id=event.transaction_id)
            thresholds = self.rules.thresholds
            decision = decide(probability, thresholds, evaluation)

            self.builder.commit(event)
            self.seen.add(event.transaction_id)

        order = np.argsort(-np.abs(contrib))[:TOP_K_SHAP]
        shap_top = [{"feature": MODEL_FEATURES[i],
                     "value": str(X.iloc[0, i]) if MODEL_FEATURES[i] in CATEGORICAL_FIELDS else _clean(X.iloc[0, i]),
                     "shap": round(float(contrib[i]), 6)} for i in order]
        return ScoreResult(
            transaction_id=event.transaction_id, user_id=event.user_id, decision=decision,
            model_tier=model_tier(probability, thresholds), probability=round(probability, 6), uncalibrated_probability=round(raw, 6),
            anomaly_score=round(feats["anomaly_score"], 6),
            active_rules=[asdict(h) for h in evaluation.active_hits],
            shadow_rules=[asdict(h) for h in evaluation.shadow_hits],
            shap_top=shap_top,
            velocity={k: _clean(v) for k, v in feats.items() if k.startswith(("vel_", "secs_", "user_prior", "amount_to"))},
            graph={k: _clean(v) for k, v in feats.items() if k.startswith("graph_")},
            latency_ms=round((time.perf_counter() - start) * 1000, 3),
            scored_at=datetime.now(timezone.utc).isoformat(),
            event=event.model_dump(mode="json"),
        )

    def add_label(self, event: TransactionEvent, label: int) -> None:
        """Analyst feedback: attach the confirmed outcome to the graph's attribute nodes."""
        with self._lock:
            self.builder.graph.add_label(event.model_dump(), label)


def build_rule_engine(path: Path) -> RuleEngine:
    return RuleEngine(path, allowed_fields=RULE_CONTEXT_FIELDS)
