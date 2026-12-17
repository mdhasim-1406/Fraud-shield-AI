"""Checks that isolate timing, identity, supervision and replay guarantees."""
import json
import math
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from config import settings
from conftest import event
from features.pipeline import DYNAMIC_FEATURES, FeatureBuilder, build_offline
from features.velocity_store import InMemoryVelocityStore, RedisVelocityStore
from models.scorer import Scorer, build_rule_engine
from models.train import PHASES, partitions
from schema import TransactionEvent

T = datetime(2024, 2, 1, 10)
URL = "/api/v1/analyze"
KEY = {"Idempotency-Key": "payment-42"}


def check_windows(store):
    store.record("u", T + timedelta(days=50), 999.)
    store.record("u", T, 50.)
    assert store.features("u", T, 10.)["user_prior_tx_count"] == 0
    store.record("u", T - timedelta(minutes=10), 2.)
    store.record("u", T - timedelta(minutes=10), 2.)
    store.record("u", T - timedelta(days=31), 8.)
    values = store.features("u", T, 12.)
    assert values["amount_to_user_mean"] == 3. and values["amount_to_mean_30d"] == 6.
    assert values["vel_count_10m"] == 2 and values["vel_sum_7d"] == 4.
    assert values["secs_since_last_tx"] == 600.
    return values


def test_velocity_handles_late_events_and_ties():
    check_windows(InMemoryVelocityStore())


def test_redis_projection_parity_and_missing_state():
    redis = pytest.importorskip("fakeredis", reason="install requirements-redis.txt for Redis parity tests")
    store = RedisVelocityStore(redis.FakeRedis())
    assert check_windows(store) == check_windows(InMemoryVelocityStore())
    store.redis.delete(store.prefix + "u")
    with pytest.raises(RuntimeError, match="incomplete"):
        store.features("u", T, 1.)
    store.close()


def test_distinct_pseudonyms_not_shared_categories():
    builder = FeatureBuilder()

    def pay(user, minute, device="shared", terminal="shop"):
        return TransactionEvent.model_validate(event(user_id=user, device_id=device, terminal_id=terminal,
                                                      timestamp=T + timedelta(minutes=minute)))

    builder.commit(pay("A", 0))
    builder.commit(pay("A", 1))
    builder.commit(pay("B", 3))
    before = builder.online(pay("B", 0))
    assert before["graph_user_degree"] == before["entity_device_other_users_24h"] == 0
    assert before["entity_new_device"] == 1
    late = builder.online(pay("B", 2))
    assert late["entity_device_other_users_24h"] == late["entity_terminal_other_users_1h"] == 1
    assert late["entity_new_device"] == 1
    assert builder.online(pay("C", 4, device="different"))["entity_device_other_users_24h"] == 0
    assert math.isnan(builder.online(pay("D", 4, device=None))["entity_device_other_users_24h"])
    assert builder.online(pay("C", 1500))["entity_device_other_users_24h"] == 0


def test_temporal_windows_purge_unsettled_labels_and_never_split_ties():
    t = pd.Series(pd.date_range("2023-01-01", periods=200, freq="D").repeat(2))
    y = np.tile([0, 1], 200)
    masks, _ = partitions(t, y, 7)
    for prev, following in zip(PHASES, PHASES[1:]):
        assert t[masks[prev]].max() + timedelta(days=7) < t[masks[following]].min()
    for m in masks.values():
        assert np.array_equal(m[::2], m[1::2])
    with pytest.raises(ValueError, match="both mature classes"):
        partitions(t, np.zeros(len(t)), 7)


def test_upstream_counters_and_labels_cannot_change_behavioral_features(dataset):
    sample = dataset.head(200)
    changed = sample.assign(fraud_label=1 - sample.fraud_label, failed_transaction_count_7d=4, risk_score=1.,
                            previous_fraudulent_activity=20, avg_transaction_amount_7d=1000000.)
    cols = [c for c in DYNAMIC_FEATURES if c != "anomaly_score"]
    a, _, _ = build_offline(sample)
    b, _, _ = build_offline(changed)
    pd.testing.assert_frame_equal(a[cols], b[cols])
    assert not {"risk_score", "fraud_label", "device_id", "terminal_id", "graph_attr_fraud_density"} & set(cols)


def test_idempotency_concurrent_replay_conflict_and_restart(make_client):
    body = event(transaction_id="J1", device_id="A")
    with make_client() as c:
        with ThreadPoolExecutor(max_workers=4) as pool:
            replies = list(pool.map(lambda _: c.post(URL, headers=KEY, json=body), range(4)))
        assert all(r.status_code == 200 and r.json() == replies[0].json() for r in replies)
        assert c.post(URL, headers=KEY, json={**body, "transaction_amount": 2}).status_code == 409
        assert c.get("/api/v1/stats").json()["total_scored"] == 1
    with make_client() as c:
        assert c.post(URL, headers=KEY, json=body).json() == replies[0].json()
        second = c.post(URL, json=event(transaction_id="J2", timestamp="2024-02-01T15:31:00+05:30")).json()
        assert second["velocity"]["vel_count_10m"] == 1
        assert c.get("/api/v1/stats").json()["total_scored"] == 2


def test_interrupted_projection_stops_new_scores_until_replay(make_client, monkeypatch):
    body = event(transaction_id="DURABLE")
    with make_client() as c:
        def interrupted(*_):
            raise RuntimeError("projection interrupted")
        monkeypatch.setattr(c.app.state.fs.scorer.builder, "commit", interrupted)
        assert c.post(URL, headers=KEY, json=body).status_code == 503
        assert c.get("/health").json()["scoring_engine"] == "unavailable"
        assert c.post(URL, json=event(transaction_id="NEW")).status_code == 503
        assert c.post(URL, headers=KEY, json=body).status_code == 200
    with make_client() as c:
        assert c.get("/api/v1/stats").json()["total_scored"] == 1
        assert c.post(URL, json=event(transaction_id="NEW", timestamp="2024-02-01T10:01:00")).json()["velocity"]["vel_count_10m"] == 1


def test_inference_rejects_labels_upstream_score_and_prefreeze(make_client):
    with make_client() as c:
        for payload in (event(fraud_label=0), event(risk_score=.6), event(timestamp="2023-01-01")):
            assert c.post(URL, json=payload).status_code == 422
        assert c.get("/api/v1/stats").json()["total_scored"] == 0


def test_cross_transaction_promotion_is_rejected(make_client):
    with make_client() as c:
        c.post(URL, json=event(transaction_id="T1", failed_transaction_count_7d=4))
        c.post(URL, json=event(transaction_id="T2"))
        pid = c.get("/api/v1/investigations/T1").json()["proposal_id"]
        res = c.post("/api/v1/feedback", json={"transaction_id": "T2", "analyst": "ana", "promote_proposal_id": pid})
        assert res.status_code == 409


def test_model_metadata_and_files_fail_closed(artifacts, tmp_path):
    import shutil
    shutil.copytree(artifacts / "model", tmp_path / "model")
    (tmp_path / "model/calibrator.joblib").write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="checksum mismatch"):
        Scorer.load(tmp_path, build_rule_engine(settings.RULES_PATH))


def test_v3_end_to_end_no_model_downloads(tmp_path, monkeypatch):
    import models.train as trainer
    from models.stream import simulate
    from rag.case_store import build_default_store
    monkeypatch.setattr(trainer, "simulate", lambda seed: simulate(seed, sessions=45))
    report = trainer.train(None, tmp_path)
    scorer = Scorer.load(tmp_path, build_rule_engine(settings.RULES_PATH))
    assert scorer.meta["features"] == DYNAMIC_FEATURES and report["history_only_rows"] > 0
    assert not any(k.startswith(("graph_", "entity_")) for k in DYNAMIC_FEATURES)
    assert report["graph_challenger"]["retrospective_top_k"]
    sample = TransactionEvent.model_validate(event(device_id="stable"))
    result = scorer.score(sample)
    assert result.source == "synthetic_sessions" and result.model_id
    assert result.shadow_review == (result.probability > report["test"]["shadow_queue"]["cutoff"])
    assert report["test"]["shadow_queue"]["sized_rate"] <= .02
    assert report["test"]["retrospective_top_k"]["flag_rate"] == report["static_model"]["retrospective_top_k"]["flag_rate"]
    store = build_default_store(tmp_path / "cases", "tfidf", artifacts=tmp_path)
    end = datetime.fromisoformat(report["windows"]["train"]["last_event"])
    assert all(datetime.fromisoformat(s["known_at"]) <= end + timedelta(days=7)
               and datetime.fromisoformat(s["known_at"]) < scorer.serving_from for s in store.cases)
    json.dumps(result.to_dict(), allow_nan=False)


def test_dynamic_rules_replay_prior_context_in_shadow():
    from rules.engine import RuleEngine, backtest_rule
    from schema import canonical_frame
    df = canonical_frame(pd.DataFrame([event(transaction_id=f"S{i}", user_id=user, device_id="token",
                                             timestamp=T + timedelta(minutes=i), fraud_label=int(i == 2))
                                       for i, user in enumerate(("u", "v", "w"))]))
    features, _, _ = build_offline(df)
    rule = next(r for r in RuleEngine(settings.RULES_PATH).specs if r.id == "R006")
    assert rule.mode == "SHADOW"
    assert backtest_rule(rule, features.assign(fraud_label=df.fraud_label))["tp"] == 1
    assert backtest_rule(rule, features.assign(fraud_label=df.fraud_label))["fp"] == 0


def test_token_types_and_outcome_times_are_not_interchangeable():
    from features.graph_features import EntityGraph
    from schema import TOKEN_FIELDS
    g = EntityGraph()
    peer = dict(user_id="A", transaction_id="Z", device_id="tok", timestamp=T)
    g.observe(peer)
    g.add_label(peer, 1, T + timedelta(minutes=2))
    g.add_label(peer, 0, T + timedelta(minutes=5))

    def links(minute, **tokens):
        return g.features(dict(user_id="B", timestamp=T + timedelta(minutes=minute), **tokens),
                          advisory=False, extended=True)

    assert links(2, device_id="tok")["entity_device_confirmed_users"] == 0
    assert links(3, device_id="tok")["entity_device_confirmed_density"] == 1
    assert links(6, device_id="tok")["entity_device_confirmed_users"] == 0
    assert links(3, recipient_id="tok")["entity_recipient_other_users_24h"] == 0
    for name in TOKEN_FIELDS:
        with pytest.raises(ValueError):
            TransactionEvent.model_validate(event(**{name: "192.0.2.1"}))
        with pytest.raises(ValueError):
            TransactionEvent.model_validate(event(**{name: "0000000000000000"}))


def test_graph_rule_cannot_become_active():
    from features.pipeline import RULE_CONTEXT_FIELDS
    from rules.engine import RuleSyntaxError
    eng = build_rule_engine(settings.RULES_PATH)
    spec = next(rule for rule in eng.specs if rule.id == "R007")
    spec.compiled(RULE_CONTEXT_FIELDS)
    for action in ("BLOCK", "STEP_UP", "REVIEW"):
        with pytest.raises(RuleSyntaxError, match="SHADOW"):
            spec.model_copy(update={"mode": "ACTIVE", "action": action}).compiled(RULE_CONTEXT_FIELDS)


def test_loopback_only():
    from config import local_host, local_url
    assert local_url("http://localhost:8000") == "http://localhost:8000"
    with pytest.raises(ValueError):
        local_host("0.0.0.0")
    with pytest.raises(ValueError):
        local_url("https://localhost.example.com")


def test_concurrent_same_transaction_different_keys_commit_once(make_client):
    body = event(transaction_id="RACE")
    with make_client() as c, ThreadPoolExecutor(max_workers=2) as pool:
        keys = [{"Idempotency-Key": f"race-{i}"} for i in range(2)]
        replies = list(pool.map(lambda key: c.post(URL, headers=key, json=body), keys))
        assert sorted(r.status_code for r in replies) == [200, 409]
        i = next(i for i, r in enumerate(replies) if r.status_code == 200)
        assert c.post(URL, headers=keys[i], json=body).json() == replies[i].json()
        assert c.get("/api/v1/stats").json()["total_scored"] == 1


def test_feedback_key_replay_cannot_restore_corrected_outcome(make_client):
    tx = "LABEL-RACE"
    body = {"transaction_id": tx, "analyst": "ana", "label": "CONFIRMED_FRAUD"}
    url = "/api/v1/feedback"
    with make_client() as c, ThreadPoolExecutor(max_workers=3) as pool:
        assert c.post(URL, json=event(transaction_id=tx, device_id="stable")).status_code == 200
        results = list(pool.map(lambda _: c.post(url, headers=KEY, json=body), range(3)))
        assert all(r.status_code == 200 for r in results)
        assert sum(r.json()["case_store_updated"] for r in results) == 1
        assert c.post(url, json={**body, "label": "FALSE_POSITIVE"}).status_code == 200
    with make_client() as c:
        assert not c.post(url, headers=KEY, json=body).json()["case_store_updated"]
        assert c.post(url, headers=KEY, json={**body, "notes": "changed"}).status_code == 409
        outcomes = list(c.app.state.fs.journal.outcomes())
        assert [(e["transaction_id"], label) for e, label, _ in outcomes] == [(tx, 1), (tx, 0)]
        assert c.post(url, headers={"Idempotency-Key": "fresh"}, json=body).json()["case_store_updated"]
        outcomes = list(c.app.state.fs.journal.outcomes())
        assert [label for _, label, _ in outcomes] == [1, 0, 1]


@pytest.mark.parametrize("patch", [
    {"review_above": float("nan")}, {"source": "unknown"}, {"serving_from": "yesterday"},
    {"dataset_sha256": "../outside"}, {"model_sha256": {}},
])
def test_bad_model_manifest_stops_before_binary_load(artifacts, tmp_path, monkeypatch, patch):
    import shutil
    from models import scorer
    shutil.copytree(artifacts / "model", tmp_path / "model")
    path = tmp_path / "model/feature_meta.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **patch}))

    def never(*_, **__):
        pytest.fail("invalid manifest must not reach a binary decoder")

    monkeypatch.setattr(scorer.lgb, "Booster", never)
    monkeypatch.setattr(scorer.joblib, "load", never)
    with pytest.raises(ValueError, match="invalid model manifest"):
        Scorer.load(tmp_path, build_rule_engine(settings.RULES_PATH))
