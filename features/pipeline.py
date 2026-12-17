"""Shared event-time feature path. Labels and raw identity tokens are never predictive columns."""
from typing import get_args

import pandas as pd

from features.graph_features import CONFIRMED_FEATURES, ENTITY_FEATURES, GRAPH_FEATURES, EntityGraph
from features.velocity_store import VELOCITY_FEATURES, InMemoryVelocityStore
from schema import CATEGORICAL_FIELDS, LEAKAGE_EXCLUDED, TOKEN_FIELDS, TransactionEvent

CATEGORIES = {f: list(get_args(TransactionEvent.model_fields[f].annotation)) for f in CATEGORICAL_FIELDS}
# Upstream aggregate counters are audit fields, not behavioral evidence. Keep failed_7d only for the v2 control.
ANOMALY_INPUTS = ["transaction_amount", "account_balance", "ip_address_flag", "card_age",
                  "transaction_distance", "is_weekend", "hour"]
STATIC_FEATURES = ANOMALY_INPUTS + CATEGORICAL_FIELDS
DYNAMIC_FEATURES = STATIC_FEATURES + VELOCITY_FEATURES + ["anomaly_score"]
# Keep graph in evidence and shadow rules until it beats velocity on independent histories.
GRAPH_CHALLENGER = DYNAMIC_FEATURES + GRAPH_FEATURES + ENTITY_FEATURES
MODEL_FEATURES = DYNAMIC_FEATURES + ["failed_transaction_count_7d"]
RULE_CONTEXT_FIELDS = ((set(TransactionEvent.model_fields) - set(LEAKAGE_EXCLUDED) - set(TOKEN_FIELDS))
                       | set(MODEL_FEATURES) | set(GRAPH_CHALLENGER) | set(CONFIRMED_FEATURES) | {"model_probability"})


class FeatureBuilder:
    def __init__(self, velocity=None, graph=None):
        self.velocity = velocity or InMemoryVelocityStore()
        self.graph = graph or EntityGraph()

    def online(self, event: TransactionEvent):
        data = event.model_dump()
        features = {k: data[k] for k in STATIC_FEATURES if k != "hour"}
        features["hour"] = event.timestamp.hour
        features["failed_transaction_count_7d"] = event.failed_transaction_count_7d
        features.update(self.velocity.features(event.user_id, event.timestamp, event.transaction_amount))
        features.update(self.graph.features(data, advisory=False, extended=True))
        return features

    def commit(self, event: TransactionEvent):
        self.velocity.record(event.user_id, event.timestamp, event.transaction_amount)
        self.graph.observe(event.model_dump())


def to_model_frame(rows):
    df = pd.DataFrame(list(rows))
    for col, levels in CATEGORIES.items():
        df[col] = pd.Categorical(df[col], categories=levels)
    return df


def build_offline(df: pd.DataFrame, label_mask=None, builder=None):
    """Replay exactly the live path. Old label_mask accepted for compatibility but outcome-blind by design."""
    if not df["timestamp"].is_monotonic_increasing:
        raise ValueError("replay must be ordered by event time")
    builder = builder or FeatureBuilder()
    rows, events = [], []
    for record in df.to_dict("records"):
        event = TransactionEvent.model_validate(record)
        rows.append(builder.online(event))
        builder.commit(event)
        events.append(event)
    return to_model_frame(rows), events, builder
