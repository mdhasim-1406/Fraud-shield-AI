"""One feature path for training and serving: raw event fields + velocity + graph (+ anomaly_score added by the model)."""
from typing import Any, Dict, Optional, get_args

import pandas as pd

from features.graph_features import GRAPH_FEATURES, EntityGraph
from features.velocity_store import VELOCITY_FEATURES, InMemoryVelocityStore, VelocityStore
from schema import CATEGORICAL_FIELDS, RAW_NUMERIC_FEATURES, TransactionEvent

CATEGORIES = {f: list(get_args(TransactionEvent.model_fields[f].annotation)) for f in CATEGORICAL_FIELDS}
ANOMALY_INPUTS = RAW_NUMERIC_FEATURES + ["hour"]
MODEL_FEATURES = ANOMALY_INPUTS + CATEGORICAL_FIELDS + VELOCITY_FEATURES + GRAPH_FEATURES + ["anomaly_score"]
RULE_CONTEXT_FIELDS = set(TransactionEvent.model_fields) | set(MODEL_FEATURES) | {"model_probability"}


class FeatureBuilder:
    def __init__(self, velocity: Optional[VelocityStore] = None, graph: Optional[EntityGraph] = None):
        self.velocity = velocity or InMemoryVelocityStore()
        self.graph = graph or EntityGraph()

    def online(self, event: TransactionEvent) -> Dict[str, Any]:
        """Features for `event` from history strictly before it. Does not mutate state."""
        data = event.model_dump()
        feats: Dict[str, Any] = {f: data[f] for f in RAW_NUMERIC_FEATURES + CATEGORICAL_FIELDS}
        feats["hour"] = event.timestamp.hour
        feats.update(self.velocity.features(event.user_id, event.timestamp, event.transaction_amount))
        feats.update(self.graph.features(data))
        return feats

    def commit(self, event: TransactionEvent, label: Optional[int] = None) -> None:
        self.velocity.record(event.user_id, event.timestamp, event.transaction_amount)
        self.graph.observe(event.model_dump(), label)


def to_model_frame(rows) -> pd.DataFrame:
    """List of feature dicts -> DataFrame with fixed column order and fixed categorical levels."""
    df = pd.DataFrame(list(rows))
    for col, levels in CATEGORIES.items():
        df[col] = pd.Categorical(df[col], categories=levels)
    return df


def build_offline(df: pd.DataFrame, label_mask: pd.Series, builder: Optional[FeatureBuilder] = None):
    """Replay a canonical, time-sorted frame through the online path.

    Labels feed the graph only where label_mask is True (train rows), so val/test labels never leak.
    Returns (feature_frame, events, builder).
    """
    builder = builder or FeatureBuilder()
    rows, events = [], []
    for rec, use_label in zip(df.to_dict("records"), label_mask.tolist()):
        event = TransactionEvent.model_validate(rec)
        rows.append(builder.online(event))
        builder.commit(event, rec["fraud_label"] if use_label else None)
        events.append(event)
    return to_model_frame(rows), events, builder
