import math
from datetime import datetime, timedelta

from features.graph_features import EntityGraph
from features.pipeline import MODEL_FEATURES, build_offline
from features.velocity_store import InMemoryVelocityStore, VelocityStore
from schema import LEAKAGE_EXCLUDED

T0 = datetime(2024, 1, 1, 12, 0, 0)


def test_velocity_windows_count_only_strictly_past_events():
    store: VelocityStore = InMemoryVelocityStore()
    first = store.features("u1", T0, 50.0)
    assert first["vel_count_7d"] == 0 and math.isnan(first["secs_since_last_tx"]) and math.isnan(first["amount_to_user_mean"])
    for minutes, amount in [(-5, 10.0), (-30, 20.0), (-120, 30.0), (-60 * 30, 40.0), (-60 * 24 * 8, 1000.0)]:
        store.record("u1", T0 + timedelta(minutes=minutes), amount)
    store.record("u1", T0, 999.0)  # same timestamp: not "before", must be excluded
    f = store.features("u1", T0, 50.0)
    assert (f["vel_count_10m"], f["vel_count_1h"], f["vel_count_24h"], f["vel_count_7d"]) == (1, 2, 3, 4)
    assert f["vel_sum_1h"] == 30.0 and f["vel_sum_7d"] == 100.0
    assert f["secs_since_last_tx"] == 300.0
    assert store.features("other", T0, 1.0)["user_prior_tx_count"] == 0


def test_graph_category_novelty_is_not_peer_outcome_evidence():
    g = EntityGraph()
    e1 = {"user_id": "u1", "transaction_id": "t1", "timestamp": T0, "device_type": "Mobile",
          "location": "Tokyo", "merchant_category": "Travel", "card_type": "Visa"}
    assert g.features(e1)["graph_new_attr_count"] == 4
    g.observe(e1)
    g.add_label(e1, 1, T0)
    later = {**e1, "timestamp": T0 + timedelta(minutes=1), "location": "London"}
    f = g.features(later, extended=True)
    assert f["graph_user_degree"] == 4 and f["graph_new_attr_count"] == 1
    assert f["graph_attr_fraud_density"] is None  # compatibility placeholder, no category-based inference
    assert math.isnan(f["entity_device_confirmed_density"])


def test_graph_skips_missing_entity_columns():
    g = EntityGraph()
    g.observe({"user_id": "u1", "timestamp": T0, "location": "Tokyo"})
    assert g.features({"user_id": "u1", "timestamp": T0 + timedelta(seconds=1),
                       "location": "Tokyo", "device_type": None})["graph_user_degree"] == 1


def test_offline_build_is_past_only_and_leak_free(dataset):
    df = dataset.head(400)
    X, events, _ = build_offline(df)
    assert not set(LEAKAGE_EXCLUDED) & set(X.columns)
    assert set(MODEL_FEATURES) - set(X.columns) == {"anomaly_score"}
    first_seen = ~df["user_id"].duplicated()
    assert (X.loc[first_seen.values, "user_prior_tx_count"] == 0).all()
