import math
from datetime import datetime, timedelta

import pandas as pd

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


def test_graph_features_and_labels():
    g = EntityGraph()
    e1 = {"user_id": "u1", "device_type": "Mobile", "location": "Tokyo", "merchant_category": "Travel", "card_type": "Visa"}
    assert g.features(e1) == {"graph_user_degree": 0.0, "graph_new_attr_count": 4.0, "graph_attr_fraud_density": 0.0}
    g.observe(e1, label=1)
    g.observe({**e1, "user_id": "u2"}, label=0)
    f = g.features({**e1, "location": "London"})
    assert f["graph_user_degree"] == 4 and f["graph_new_attr_count"] == 1
    assert 0 < f["graph_attr_fraud_density"] < 1


def test_graph_skips_missing_entity_columns():
    g = EntityGraph()
    g.observe({"user_id": "u1", "location": "Tokyo"})
    assert g.features({"user_id": "u1", "location": "Tokyo", "device_type": None})["graph_user_degree"] == 1


def test_offline_build_is_past_only_and_leak_free(dataset):
    df = dataset.head(400)
    X, events, _ = build_offline(df, pd.Series(True, index=df.index))
    assert not set(LEAKAGE_EXCLUDED) & set(X.columns)
    assert set(MODEL_FEATURES) - set(X.columns) == {"anomaly_score"}
    first_seen = ~df["user_id"].duplicated()
    assert (X.loc[first_seen.values, "user_prior_tx_count"] == 0).all()
