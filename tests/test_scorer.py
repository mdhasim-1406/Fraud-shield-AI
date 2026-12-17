import json
import statistics

import numpy as np
import pytest

from config import settings
from conftest import event
from models.anomaly import AnomalyModel
from models.scorer import ArtifactsMissing, DuplicateTransaction, Scorer, build_rule_engine
from rules.engine import SEVERITY, decide
from schema import LEAKAGE_EXCLUDED, TransactionEvent


def test_training_report_and_artifacts(artifacts):
    report = json.loads((artifacts / "eval_report.json").read_text())
    meta = json.loads((artifacts / "model" / "feature_meta.json").read_text())
    assert not set(LEAKAGE_EXCLUDED) & set(meta["features"])
    assert {"pr_auc", "roc_auc"} <= set(report["test"])
    for tier in ("step_up", "review", "block"):
        assert {"precision", "recall", "fpr"} <= set(report["thresholds"][tier])
    assert report["test"]["pr_auc"] > report["test_fraud_rate"]  # beats the random baseline


def test_missing_artifacts_fail_loudly(tmp_path):
    with pytest.raises(ArtifactsMissing):
        Scorer.load(tmp_path, build_rule_engine(settings.RULES_PATH))


def test_score_structure_and_shap_additivity(scorer):
    res = scorer.score(TransactionEvent.model_validate(event()))
    d = res.to_dict()
    json.dumps(d)  # JSON-safe: no numpy / NaN
    assert d["decision"] in SEVERITY and 0 <= d["probability"] <= 1 and 0 <= d["anomaly_score"] <= 1
    assert len(d["shap_top"]) == 5 and all(set(s) == {"feature", "value", "shap"} for s in d["shap_top"])
    assert abs(d["shap_top"][0]["shap"]) >= abs(d["shap_top"][-1]["shap"])
    assert set(d["velocity"]) and set(d["graph"]) == {"graph_user_degree", "graph_new_attr_count", "graph_attr_fraud_density"}


def test_shap_values_sum_to_model_margin(scorer):
    from features.pipeline import MODEL_FEATURES, to_model_frame
    ev = TransactionEvent.model_validate(event(transaction_id="T_ADD"))
    feats = scorer.builder.online(ev)
    X = to_model_frame([feats])
    X["anomaly_score"] = scorer.anomaly.transform(X)
    X = X[MODEL_FEATURES]
    values = scorer.booster.predict(X, pred_contrib=True)[0]
    margin = scorer.booster.predict(X, raw_score=True)[0]
    assert abs(values.sum() - margin) < 1e-8
    result = scorer.score(ev)
    for factor in result.shap_top:
        assert factor["shap"] == pytest.approx(values[MODEL_FEATURES.index(factor["feature"])], abs=1e-6)


def test_decision_is_deterministic_across_fresh_scorers(artifacts, dataset):
    hist = dataset.head(2000)
    outs = []
    for _ in range(2):
        s = Scorer.load(artifacts, build_rule_engine(settings.RULES_PATH), history=hist)
        r = s.score(TransactionEvent.model_validate(event(failed_transaction_count_7d=4))).to_dict()
        outs.append({k: v for k, v in r.items() if k not in ("latency_ms", "scored_at")})
    assert outs[0] == outs[1]


def test_four_tier_decision_matches_decide(scorer):
    for i, failed in enumerate([0, 4]):
        r = scorer.score(TransactionEvent.model_validate(event(transaction_id=f"T_D{i}", failed_transaction_count_7d=failed)))
        from rules.engine import RuleEvaluation, RuleHit
        ev = RuleEvaluation(active_hits=[RuleHit(**h) for h in r.active_rules])
        assert r.decision == decide(r.probability, scorer.rules.thresholds, ev)
    assert r.decision in ("REVIEW", "BLOCK") and any(h["id"] == "R001" for h in r.active_rules)


def test_duplicate_transaction_rejected(scorer):
    scorer.score(TransactionEvent.model_validate(event(transaction_id="T_DUP")))
    with pytest.raises(DuplicateTransaction):
        scorer.score(TransactionEvent.model_validate(event(transaction_id="T_DUP")))


def test_velocity_updates_between_calls(scorer):
    a = scorer.score(TransactionEvent.model_validate(event(transaction_id="V1", timestamp="2024-03-01 10:00:00")))
    b = scorer.score(TransactionEvent.model_validate(event(transaction_id="V2", timestamp="2024-03-01 10:05:00")))
    assert b.velocity["vel_count_10m"] == a.velocity["vel_count_10m"] + 1


def test_sync_latency_under_100ms(scorer):
    lat = [scorer.score(TransactionEvent.model_validate(event(transaction_id=f"L{i}", timestamp=f"2024-04-01 10:{i:02d}:00")))
           .latency_ms for i in range(40)]
    assert statistics.median(lat[5:]) < 100, lat


def test_anomaly_score_bounded(dataset):
    from features.pipeline import build_offline
    import pandas as pd
    X, _, _ = build_offline(dataset.head(500), pd.Series(False, index=dataset.head(500).index))
    scores = AnomalyModel(n_estimators=20).fit(X).transform(X)
    assert scores.min() >= 0 and scores.max() <= 1
